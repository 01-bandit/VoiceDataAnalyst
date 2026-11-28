"""Schema understanding: profile any database by looking at its tables, columns and values.

The profile is built once per source at connect time. It is used by
 - retrieval (pick the tables that matter for a question),
 - the SQL prompt (compact description of only those tables),
 - domain word correction (the real values of text columns).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .sources import DataSource, ForeignKey

SAMPLE_ROWS = 50_000       # stats are computed on at most this many rows per table
MAX_INDEX_VALUES = 5_000   # text columns with more distinct values are not indexed
ID_LIKE = re.compile(r"^[0-9a-fA-F\-]{16,}$")


@dataclass
class ColumnProfile:
    name: str
    type: str
    distinct: int = 0
    null_frac: float = 0.0
    samples: list = field(default_factory=list)
    kind: str = "other"           # text | number | date | id | other
    min: object = None
    max: object = None

    def short(self) -> str:
        bits = [self.type.lower()]
        if self.kind == "id":
            bits.append("identifier")
        if self.kind == "text" and self.samples:
            bits.append("e.g. " + ", ".join(repr(str(s)) for s in self.samples[:4]))
            bits.append(f"{self.distinct} distinct")
        if self.kind in ("number", "date") and self.min is not None:
            bits.append(f"range {self.min} .. {self.max}")
        if self.null_frac > 0.2:
            bits.append(f"{self.null_frac:.0%} null")
        return f"{self.name} ({'; '.join(bits)})"


@dataclass
class TableProfile:
    source: str
    table: str
    row_count: int
    columns: list[ColumnProfile]
    fks: list[ForeignKey] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.source}.{self.table}"

    def doc(self) -> str:
        """Description used for retrieval and in the prompt."""
        lines = [f"TABLE {self.table}  -- {self.row_count} rows"]
        lines += ["  " + c.short() for c in self.columns]
        for fk in self.fks:
            tag = " (inferred)" if fk.inferred else ""
            lines.append(f"  JOIN {self.table}.{fk.column} = {fk.ref_table}.{fk.ref_column}{tag}")
        return "\n".join(lines)


@dataclass
class SourceProfile:
    source: DataSource
    tables: dict[str, TableProfile]
    # (value, table, column) for every indexed text value: the domain vocabulary
    values: list[tuple[str, str, str]]


def _kind(type_str: str, samples: list) -> str:
    t = type_str.lower()
    if any(k in t for k in ("int", "real", "float", "double", "numeric", "decimal", "money")):
        return "number"
    if any(k in t for k in ("date", "time")):
        return "date"
    if samples and all(isinstance(s, str) and ID_LIKE.match(s) for s in samples):
        return "id"
    if any(k in t for k in ("char", "text", "string", "varchar", "clob")) or (samples and isinstance(samples[0], str)):
        # Text that parses as dates (common in CSV/SQLite) is treated as a date.
        try:
            pd.to_datetime(pd.Series(samples[:5]), errors="raise", format="mixed")
            if all(isinstance(s, str) and re.match(r"^\d{4}-\d{2}-\d{2}", s) for s in samples[:5]):
                return "date"
        except Exception:
            pass
        return "text"
    return "other"


def profile_table(src: DataSource, table: str) -> tuple[TableProfile, list[tuple[str, str, str]]]:
    q = src.quote
    row_count = int(src.internal(f"SELECT COUNT(*) AS n FROM {q(table)}").iloc[0, 0])
    sample = f"(SELECT * FROM {q(table)} LIMIT {SAMPLE_ROWS}) AS s"
    cols, values = [], []
    for c in src.columns(table):
        cp = ColumnProfile(c.name, c.type)
        try:
            stats = src.internal(
                f"SELECT COUNT(DISTINCT {q(c.name)}) AS d, "
                f"SUM(CASE WHEN {q(c.name)} IS NULL THEN 1 ELSE 0 END) AS nn, COUNT(*) AS n FROM {sample}"
            ).iloc[0]
            cp.distinct = int(stats["d"] or 0)
            n = int(stats["n"] or 0)
            cp.null_frac = float(stats["nn"] or 0) / n if n else 0.0
            top = src.internal(
                f"SELECT {q(c.name)} AS v, COUNT(*) AS n FROM {sample} WHERE {q(c.name)} IS NOT NULL "
                f"GROUP BY {q(c.name)} ORDER BY n DESC LIMIT 5"
            )
            cp.samples = [_plain(v) for v in top["v"].tolist()]
        except Exception:
            pass
        cp.kind = _kind(c.type, cp.samples)
        if cp.kind in ("number", "date"):
            try:
                mm = src.internal(f"SELECT MIN({q(c.name)}) AS lo, MAX({q(c.name)}) AS hi FROM {q(table)}").iloc[0]
                cp.min, cp.max = _plain(mm["lo"]), _plain(mm["hi"])
            except Exception:
                pass
        if cp.kind == "text" and 0 < cp.distinct <= MAX_INDEX_VALUES:
            try:
                vals = src.internal(
                    f"SELECT DISTINCT {q(c.name)} AS v FROM {q(table)} WHERE {q(c.name)} IS NOT NULL "
                    f"LIMIT {MAX_INDEX_VALUES + 1}"
                )["v"].tolist()
                if len(vals) <= MAX_INDEX_VALUES:
                    values += [(str(v), table, c.name) for v in vals if isinstance(v, str) and 1 < len(v) <= 60]
            except Exception:
                pass
        cols.append(cp)
    tp = TableProfile(src.name, table, row_count, cols, src.foreign_keys(table))
    return tp, values


def _plain(v):
    if hasattr(v, "item"):
        try:
            return v.item()
        except Exception:
            pass
    if isinstance(v, pd.Timestamp):
        return str(v)
    return v


def infer_foreign_keys(tables: dict[str, TableProfile], src: DataSource) -> None:
    """Guess joins that the database does not declare (CSV files, SQLite without FKs).

    Rule: column A.c points to B.c when both tables have a column with the same name,
    it looks like a key (ends in id/key/code or is an identifier), and B.c is unique.
    Also A.<x>_id -> <x>(s).id.
    """
    by_col: dict[str, list[str]] = {}
    for t in tables.values():
        for c in t.columns:
            by_col.setdefault(c.name.lower(), []).append(t.table)

    unique_cache: dict[tuple[str, str], bool] = {}

    def is_unique(table: str, col: str) -> bool:
        k = (table, col)
        if k not in unique_cache:
            q = src.quote
            try:
                r = src.internal(f"SELECT COUNT(*) AS n, COUNT(DISTINCT {q(col)}) AS d FROM {q(table)}").iloc[0]
                unique_cache[k] = int(r["n"]) > 0 and int(r["n"]) == int(r["d"])
            except Exception:
                unique_cache[k] = False
        return unique_cache[k]

    for t in tables.values():
        declared = {(f.column.lower(), f.ref_table) for f in t.fks}
        for c in t.columns:
            name = c.name.lower()
            keyish = c.kind == "id" or re.search(r"(_id|id|_key|_code|_name)$", name)
            if not keyish:
                continue
            for other in by_col.get(name, []):
                if other == t.table or (name, other) in declared:
                    continue
                other_col = next(oc.name for oc in tables[other].columns if oc.name.lower() == name)
                if is_unique(other, other_col) and not is_unique(t.table, c.name):
                    t.fks.append(ForeignKey(c.name, other, other_col, inferred=True))
            m = re.match(r"^(\w+?)_?id$", name)
            if m and m.group(1):
                for cand in (m.group(1), m.group(1) + "s", m.group(1) + "es"):
                    if cand in tables and cand != t.table:
                        idcol = next((oc.name for oc in tables[cand].columns if oc.name.lower() == "id"), None)
                        if idcol and (name, cand) not in declared:
                            t.fks.append(ForeignKey(c.name, cand, idcol, inferred=True))


def profile_source(src: DataSource) -> SourceProfile:
    tables, values = {}, []
    for t in src.tables():
        tp, vals = profile_table(src, t)
        tables[t] = tp
        values += vals
    infer_foreign_keys(tables, src)
    return SourceProfile(src, tables, values)
