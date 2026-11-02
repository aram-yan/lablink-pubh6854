"""Stage 8: DuckDB store for lab items, predictions, and review decisions."""
from __future__ import annotations

from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS lab_items (
    itemid INTEGER PRIMARY KEY,
    label TEXT NOT NULL,
    fluid TEXT,
    category TEXT,
    query_text TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    itemid INTEGER NOT NULL,
    stage TEXT NOT NULL,
    rank INTEGER NOT NULL,
    loinc TEXT NOT NULL,
    score DOUBLE,
    run_id TEXT NOT NULL,
    PRIMARY KEY (itemid, stage, rank, run_id)
);
CREATE TABLE IF NOT EXISTS review_decisions (
    itemid INTEGER NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    loinc TEXT,
    reviewed_at TIMESTAMP NOT NULL,
    note TEXT
);
"""
TABLES = ("lab_items", "predictions", "review_decisions")


def init_db(path: Path):
    """Create the database file and tables; return an open DuckDB connection."""
    import duckdb  # imported here so the rest of the package has no hard dependency

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    return con
