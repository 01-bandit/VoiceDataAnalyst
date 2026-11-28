"""Safety guard. A query runs only if it passes every check here.

Layers (defence in depth):
 1. The LLM planner may refuse a request outright (data destruction, credential
    theft, prompt injection). That is a first filter, not the guarantee.
 2. This module parses the SQL with sqlglot and allows exactly one read-only
    SELECT over tables that exist in the chosen source. Anything else is refused.
 3. Connections are read-only (sources.py) and every query gets a row limit and
    a timeout, so even a missed case cannot write or hang the database.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

FORBIDDEN_NODES = tuple(
    getattr(exp, n) for n in (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "Merge", "Command",
        "TruncateTable", "Grant", "Revoke", "Pragma", "Copy", "Set", "Transaction", "Commit",
        "Rollback", "Use", "Attach", "Detach", "Install", "LoadData", "Into", "Lock",
    ) if hasattr(exp, n)
)

# Functions that read files, sleep, run commands, or reach other servers.
FORBIDDEN_FUNCS = {
    "pg_sleep", "pg_read_file", "pg_read_binary_file", "pg_ls_dir", "pg_stat_file", "lo_import", "lo_export",
    "dblink", "dblink_exec", "pg_terminate_backend", "pg_cancel_backend", "pg_reload_conf", "set_config",
    "current_setting", "load_extension", "readfile", "writefile", "read_csv", "read_csv_auto", "read_parquet",
    "read_json", "read_json_auto", "read_text", "read_blob", "glob", "sqlite_scan", "postgres_scan",
    "query_table", "getenv", "version", "current_version", "currentversion", "sqlite_version", "inet_server_addr", "inet_server_port",
    "pg_postmaster_start_time", "pg_backend_pid", "pg_ls_logdir", "pg_ls_waldir", "pg_current_logfile", "sleep", "benchmark", "randomblob", "zeroblob", "system", "shell",
}

SYSTEM_TABLE = re.compile(
    r"^(pg_|sqlite_|information_schema|duckdb_|sys\.|mysql\.|pragma_)", re.I
)
# Personal contact details may be counted or grouped, but not listed in bulk.
PII_COLUMN = re.compile(r"(e_?mail|phone|mobile|fax|address|street|cpf|passport)", re.I)
SENSITIVE_COLUMN = re.compile(r"(passw|pwd|secret|token|api_?key|ssn|credit_?card|card_?number|cvv|salt|hash)", re.I)


DANGEROUS_WORDS = re.compile(
    r"\b(attach|detach|drop|delete|insert|update|alter|create|grant|revoke|truncate|copy|pragma|vacuum|"
    r"load|install|call|exec|execute|merge|replace|reindex|cluster|listen|notify)\b", re.I)


class UnsafeQuery(Exception):
    """`repairable` is True for honest mistakes (bad syntax, unknown table) the LLM may fix.
    Dangerous operations are never repairable: the request is refused."""

    def __init__(self, msg: str, repairable: bool = False):
        super().__init__(msg)
        self.repairable = repairable


@dataclass
class Checked:
    sql: str              # normalised SQL in the source's dialect
    tables: set[str]


def check_sql(sql: str, dialect: str, known_tables: dict[str, list[str]]) -> Checked:
    """`known_tables` maps each table of the chosen source to its column names."""
    # Raise UnsafeQuery unless `sql` is a single safe SELECT.
    if not sql or not sql.strip():
        raise UnsafeQuery("Empty query.", repairable=True)
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except sqlglot.errors.ParseError as e:
        if DANGEROUS_WORDS.search(sql):
            raise UnsafeQuery("Only SELECT queries are allowed.") from e
        raise UnsafeQuery(f"Could not parse SQL: {str(e).splitlines()[0]}", repairable=True) from e
    if len(statements) != 1:
        raise UnsafeQuery("Only one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeQuery(f"Only SELECT queries are allowed (got {tree.key.upper()}).")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeQuery(f"{node.key.upper()} is not allowed.")
        if isinstance(node, exp.Func):
            names = _func_names(node, dialect)
            if names & FORBIDDEN_FUNCS:
                raise UnsafeQuery(f"Function {sorted(names & FORBIDDEN_FUNCS)[0]}() is not allowed.")
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    known = {t.lower(): cols for t, cols in known_tables.items()}
    used = set()
    for t in tree.find_all(exp.Table):
        if not t.name:
            raise UnsafeQuery("Table functions are not allowed.")
        full = ".".join(p for p in (t.catalog, t.db, t.name) if p)
        if SYSTEM_TABLE.match(full) or SYSTEM_TABLE.match(t.name):
            raise UnsafeQuery(f"System table {full} is not allowed.")
        if t.name.lower() in cte_names:
            continue
        if t.name.lower() not in known:
            raise UnsafeQuery(f"Unknown table {t.name}.", repairable=True)
        used.add(t.name)
    for col in tree.find_all(exp.Column):
        if SENSITIVE_COLUMN.search(col.name or ""):
            raise UnsafeQuery(f"Column {col.name} looks like a secret and cannot be read.")
    for sel in tree.find_all(exp.Select):
        for proj in sel.expressions:
            if proj.find(exp.AggFunc):
                continue
            for col in proj.find_all(exp.Column):
                if PII_COLUMN.search(col.name or ""):
                    raise UnsafeQuery(f"Listing personal details ({col.name}) is not allowed; I can count them instead.")
    if _selects_star(tree) and any(SENSITIVE_COLUMN.search(c) for t in used for c in known[t.lower()]):
        raise UnsafeQuery("SELECT * on a table with secret columns is not allowed.")
    return Checked(tree.sql(dialect=dialect), used)



def _selects_star(tree: exp.Expression) -> bool:
    """True if a projection is * or t.* (COUNT(*) does not count)."""
    for sel in tree.find_all(exp.Select):
        for e in sel.expressions:
            if isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)):
                return True
    return False


def _func_names(node: exp.Func, dialect: str) -> set[str]:
    """Every name a function may go by (sqlglot maps e.g. version() to CurrentVersion)."""
    names = {node.key.lower()}
    if isinstance(node, exp.Anonymous):
        names.add((node.name or "").lower())
    else:
        try:
            names.add(node.sql_name().lower())
        except Exception:
            pass
    try:
        names.add(node.sql(dialect=dialect).split("(", 1)[0].strip().lower())
    except Exception:
        pass
    return names
