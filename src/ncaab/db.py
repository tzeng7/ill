"""DuckDB connection and schema setup."""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path

import duckdb

DEFAULT_DB_PATH = Path("data/ncaab.duckdb")


def db_path() -> Path:
    return Path(os.environ.get("NCAAB_DB", DEFAULT_DB_PATH))


def connect(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Open the database and make sure every table exists."""
    path = Path(path) if path is not None else db_path()
    if str(path) != ":memory:":
        path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(files("ncaab").joinpath("schema.sql").read_text())
    return con
