import pytest

from lablink import db


def test_init_db_creates_all_tables(tmp_path):
    pytest.importorskip("duckdb")
    con = db.init_db(tmp_path / "lablink.duckdb")
    names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert set(db.TABLES) <= names
    # re-running is idempotent
    con.execute(db.SCHEMA)
    con.close()
