"""DuckDB runner for the named queries in sql/merch_reporting.sql."""
import re
from pathlib import Path

import duckdb

SQL = Path(__file__).resolve().parent.parent / "sql" / "merch_reporting.sql"


def connect(root="."):
    base = Path(root).resolve().as_posix()
    text = SQL.read_text().replace("'data/", f"'{base}/data/")
    head = text.split("-- name:")[0]
    con = duckdb.connect()
    con.execute(head)
    return con


def queries():
    parts = re.split(r"^-- name: (\w+)\s*$", SQL.read_text(), flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def run(con, name):
    return con.execute(queries()[name]).df()
