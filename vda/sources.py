"""Data sources: SQLite, PostgreSQL, DuckDB files, and uploaded CSVs.

Every source is opened read-only where the engine supports it, and every query
runs with a row limit and a timeout. Nothing here knows about a specific
database: tables and columns are discovered at connect time.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
import sqlalchemy as sa

from .config import settings


@dataclass
class Column:
    name: str
    type: str


@dataclass
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str
    inferred: bool = False


class DataSource:
    """Common interface. `dialect` is the sqlglot dialect name."""

    name: str
    dialect: str
    kind: str

    def tables(self) -> list[str]: ...
    def columns(self, table: str) -> list[Column]: ...
    def foreign_keys(self, table: str) -> list[ForeignKey]: return []
    def _execute(self, sql: str, timeout_s: float) -> pd.DataFrame: ...

    def run(self, sql: str, limit: int | None = None, timeout_s: float | None = None) -> pd.DataFrame:
        """Run a query that has already passed the safety guard."""
        limit = limit or settings.row_limit
        timeout_s = timeout_s or settings.query_timeout_s
        sql = sql.strip().rstrip(";")
        wrapped = f"SELECT * FROM ({sql}) AS _vda_q LIMIT {int(limit)}"
        return self._execute(wrapped, timeout_s)

    def internal(self, sql: str) -> pd.DataFrame:
        """Profiling queries built by our own code (identifiers are quoted)."""
        return self._execute(sql, 60)

    def quote(self, ident: str) -> str:
        return '"' + ident.replace('"', '""') + '"'

    def describe(self) -> str:
        return f"{self.name} ({self.kind})"


class SQLAlchemySource(DataSource):
    def __init__(self, name: str, url: str):
        self.name = name
        self.url = url
        u = sa.engine.make_url(url)
        backend = u.get_backend_name()
        if backend == "sqlite":
            self.kind, self.dialect = "sqlite", "sqlite"
            path = Path(u.database or "").resolve()
            if not path.exists():
                raise FileNotFoundError(f"SQLite file not found: {path}")
            # mode=ro makes the file read-only at the driver level.
            self.engine = sa.create_engine(f"sqlite:///file:{path}?mode=ro&uri=true")
        elif backend in ("postgresql", "postgres"):
            self.kind, self.dialect = "postgresql", "postgres"
            ms = settings.query_timeout_s * 1000
            self.engine = sa.create_engine(
                url,
                connect_args={"options": f"-c default_transaction_read_only=on -c statement_timeout={ms}"},
                pool_pre_ping=True,
            )
        else:
            raise ValueError(f"Unsupported engine '{backend}'. Use sqlite, postgresql, or upload CSV/DuckDB.")
        self._insp = sa.inspect(self.engine)

    def tables(self) -> list[str]:
        return sorted(self._insp.get_table_names() + self._insp.get_view_names())

    def columns(self, table: str) -> list[Column]:
        return [Column(c["name"], str(c["type"])) for c in self._insp.get_columns(table)]

    def foreign_keys(self, table: str) -> list[ForeignKey]:
        out = []
        for fk in self._insp.get_foreign_keys(table):
            for c, r in zip(fk["constrained_columns"], fk["referred_columns"]):
                out.append(ForeignKey(c, fk["referred_table"], r))
        return out

    def _execute(self, sql: str, timeout_s: float) -> pd.DataFrame:
        with self.engine.connect() as conn:
            if self.kind == "sqlite":
                raw = conn.connection.driver_connection
                deadline = time.time() + timeout_s
                raw.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10_000)
                try:
                    return pd.read_sql_query(sa.text(_escape_colons(sql)), conn)
                finally:
                    raw.set_progress_handler(None, 0)
            return pd.read_sql_query(sa.text(_escape_colons(sql)), conn)


def _escape_colons(sql: str) -> str:
    # sa.text treats ":name" as a bind parameter; Postgres casts use "::".
    return re.sub(r"(?<!\\):", r"\\:", sql)


class DuckDBSource(DataSource):
    """A DuckDB file, or an in-memory DuckDB holding uploaded CSV files."""

    def __init__(self, name: str, path: str | None = None):
        self.name = name
        self.dialect = "duckdb"
        self.kind = "duckdb" if path else "csv (duckdb)"
        self.con = duckdb.connect(path, read_only=True) if path else duckdb.connect()
        self._lock = threading.Lock()

    def add_csv(self, csv_path: str | Path, table: str | None = None) -> str:
        table = table or _safe_table_name(Path(csv_path).stem)
        with self._lock:
            self.con.execute(
                f"CREATE OR REPLACE TABLE {self.quote(table)} AS SELECT * FROM read_csv_auto(?, sample_size=-1)",
                [str(csv_path)],
            )
        return table

    def tables(self) -> list[str]:
        rows = self.con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema() ORDER BY 1"
        ).fetchall()
        return [r[0] for r in rows]

    def columns(self, table: str) -> list[Column]:
        rows = self.con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return [Column(n, t) for n, t in rows]

    def _execute(self, sql: str, timeout_s: float) -> pd.DataFrame:
        with self._lock:
            cur = self.con.cursor()
            timer = threading.Timer(timeout_s, cur.interrupt)
            timer.start()
            try:
                return cur.execute(sql).df()
            finally:
                timer.cancel()


def _safe_table_name(stem: str) -> str:
    name = re.sub(r"\W+", "_", stem.lower()).strip("_") or "uploaded"
    return name if not name[0].isdigit() else f"t_{name}"


def open_source(name: str, target: str) -> DataSource:
    """Open a source from a connection string or a file path. No manual setup."""
    t = target.strip()
    low = t.lower()
    if low.startswith(("postgresql://", "postgres://", "postgresql+psycopg2://", "postgresql+psycopg://", "sqlite:///")):
        # Always use the psycopg 3 driver, whatever SQLAlchemy's default is.
        for prefix in ("postgresql+psycopg2://", "postgresql://", "postgres://"):
            if low.startswith(prefix):
                t = "postgresql+psycopg://" + t[len(prefix):]
                break
        return SQLAlchemySource(name, t)
    p = Path(t).expanduser()
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        return SQLAlchemySource(name, f"sqlite:///{p.resolve()}")
    if p.suffix.lower() == ".duckdb":
        return DuckDBSource(name, str(p.resolve()))
    if p.suffix.lower() == ".csv":
        src = DuckDBSource(name)
        src.add_csv(p)
        return src
    raise ValueError("Give a postgresql:// or sqlite:/// connection string, or a .db/.sqlite/.duckdb/.csv file.")
