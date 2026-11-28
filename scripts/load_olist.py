"""Load the Olist CSV files into PostgreSQL and/or SQLite.

Usage:
  python scripts/load_olist.py --csv-dir data/olist --pg postgresql://analyst:analyst@localhost:5432/olist
  python scripts/load_olist.py --csv-dir data/olist --sqlite data/olist.sqlite

This is only for preparing the development database. The app itself never relies on
Olist: it profiles whatever database it is given.
"""
import argparse
import csv
import io
from pathlib import Path

import pandas as pd
import sqlalchemy as sa


def table_name(csv_path: Path) -> str:
    return csv_path.stem.replace("olist_", "").replace("_dataset", "")


def pg_copy(table, conn, keys, data_iter):
    """Fast bulk insert for PostgreSQL using COPY."""
    dbapi = conn.connection
    with dbapi.cursor() as cur:
        buf = io.StringIO()
        csv.writer(buf).writerows(data_iter)
        buf.seek(0)
        cols = ", ".join(f'"{k}"' for k in keys)
        name = f'"{table.schema}"."{table.name}"' if table.schema else f'"{table.name}"'
        with cur.copy(f"COPY {name} ({cols}) FROM STDIN WITH CSV") as copy:
            copy.write(buf.getvalue())


def load(engine: sa.Engine, csv_dir: Path) -> None:
    is_pg = engine.dialect.name == "postgresql"
    for f in sorted(csv_dir.glob("*.csv")):
        name = table_name(f)
        df = pd.read_csv(f)
        for c in df.columns:
            if "date" in c or "timestamp" in c:
                df[c] = pd.to_datetime(df[c], errors="coerce")
        print(f"{name}: {len(df):,} rows")
        df.to_sql(name, engine, if_exists="replace", index=False, chunksize=20_000,
                  method=pg_copy if is_pg else None)
        with engine.begin() as conn:
            for c in df.columns:
                if c.endswith("_id") or c.endswith("_prefix"):
                    conn.execute(sa.text(f'CREATE INDEX IF NOT EXISTS "ix_{name}_{c}" ON "{name}" ("{c}")'))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="data/olist")
    ap.add_argument("--pg", help="PostgreSQL connection string")
    ap.add_argument("--sqlite", help="SQLite file to create")
    a = ap.parse_args()
    csv_dir = Path(a.csv_dir)
    if not list(csv_dir.glob("*.csv")):
        raise SystemExit(f"No CSV files in {csv_dir}. Download and unzip the Olist dataset there first.")
    if a.pg:
        url = a.pg.replace("postgresql://", "postgresql+psycopg://", 1).replace("postgres://", "postgresql+psycopg://", 1)
        load(sa.create_engine(url), csv_dir)
    if a.sqlite:
        load(sa.create_engine(f"sqlite:///{Path(a.sqlite).resolve()}"), csv_dir)
    if not (a.pg or a.sqlite):
        raise SystemExit("Give --pg and/or --sqlite.")
