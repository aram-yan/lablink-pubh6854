"""Offline tests for the DuckDB store: schema, the prediction write path, decisions.

All codes and names are made up; no LOINC content is used.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from lablink import db

pytest.importorskip("duckdb")

ITEMIDS = [101, 102, 103]


def _items():
    return pd.DataFrame({
        "itemid": ITEMIDS, "label": ["Alpha", "Beta", "Gamma"], "fluid": ["Blood", None, "Urine"],
        "category": ["Chemistry", "Chemistry", None], "query_text": ["alpha", "beta", "gamma"],
    })


def _candidates():
    # query_idx q holds codes Kq1, Kq2, Kq3 at ranks 1..3
    rows = [(q, r, f"K{q}{r}", 1.0 - r / 10) for q in range(3) for r in (1, 2, 3)]
    return pd.DataFrame(rows, columns=["query_idx", "rank", "loinc", "score"])


def _adjudicated(codes):
    rows = [(q, 1, code) for q, code in enumerate(codes)]
    return pd.DataFrame(rows, columns=["query_idx", "rank", "loinc"])


@pytest.fixture
def con(tmp_path):
    con = db.init_db(tmp_path / "lablink.duckdb")
    yield con
    con.close()


def _load_rerank(con, **kwargs):
    return db.load_run(
        con, db.to_predictions(_candidates(), ITEMIDS), run_id="rr", stage="rerank", **kwargs
    )


def test_init_db_creates_all_tables(tmp_path):
    con = db.init_db(tmp_path / "lablink.duckdb")
    names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert set(db.TABLES) <= names
    # re-running is idempotent
    con.execute(db.SCHEMA)
    con.close()


def test_to_predictions_maps_query_idx_to_itemid_and_cuts_at_top():
    out = db.to_predictions(_candidates(), ITEMIDS, top=2)
    assert list(out.columns) == ["itemid", "rank", "loinc", "score"]
    assert out["rank"].max() == 2 and len(out) == 6
    assert out.loc[out["loinc"].eq("K21"), "itemid"].item() == 103
    # an adjudication table has no score column
    assert db.to_predictions(_adjudicated(["K01", "K11", "K21"]), ITEMIDS)["score"].isna().all()
    with pytest.raises(ValueError, match="beyond the 2 lab items"):
        db.to_predictions(_candidates(), ITEMIDS[:2])


def test_to_confidence_keeps_itemid_and_margin_only():
    predictions = db.to_predictions(_candidates(), ITEMIDS)
    table = pd.DataFrame({
        "itemid": ITEMIDS, "top1": ["K01", "K11", "K21"], "margin": [0.5, 0.2, 0.1],
        "gold": ["K01", "K12", "K21"], "correct": [True, False, True],
    })
    out = db.to_confidence(table, predictions)
    assert list(out.columns) == ["itemid", "confidence"]  # gold and correct are left behind
    assert out["confidence"].tolist() == [0.5, 0.2, 0.1]
    with pytest.raises(ValueError, match="lacks columns"):
        db.to_confidence(table.drop(columns="margin"), predictions)
    with pytest.raises(ValueError, match="disagrees with the rank-1 prediction for 1 items"):
        db.to_confidence(table.assign(top1=["K01", "K13", "K21"]), predictions)


def test_load_run_writes_predictions_and_confidence(con):
    assert db.load_items(con, _items()) == 3
    confidence = pd.DataFrame(
        {"itemid": [101, 102, 103, 999], "confidence": [0.5, float("nan"), 0.1, 0.9]}
    )
    assert _load_rerank(con, confidence=confidence, source="made/up.parquet") == 9
    assert con.execute(
        "SELECT itemid, stage, rank, loinc, run_id FROM predictions WHERE rank = 1 ORDER BY itemid"
    ).fetchall() == [(101, "rerank", 1, "K01", "rr"), (102, "rerank", 1, "K11", "rr"),
                     (103, "rerank", 1, "K21", "rr")]
    # a missing margin stays missing, and an item the run does not hold is not written
    assert con.execute("SELECT itemid, confidence FROM confidence ORDER BY itemid").fetchall() == [
        (101, 0.5), (102, None), (103, 0.1)]
    assert con.execute("SELECT run_id, stage, input_run, source FROM runs").fetchall() == [
        ("rr", "rerank", None, "made/up.parquet")]
    assert con.execute("SELECT fluid FROM lab_items WHERE itemid = 102").fetchone() == (None,)


def test_load_run_twice_needs_replace(con):
    _load_rerank(con)
    with pytest.raises(ValueError, match="already loaded"):
        _load_rerank(con)
    shallow = db.to_predictions(_candidates(), ITEMIDS, top=1)
    assert db.load_run(con, shallow, run_id="rr", stage="rerank", replace=True) == 3
    assert con.execute("SELECT count(*) FROM predictions").fetchone() == (3,)


def test_load_run_rejects_broken_tables(con):
    predictions = db.to_predictions(_candidates(), ITEMIDS)
    with pytest.raises(ValueError, match="no predictions"):
        db.load_run(con, predictions.iloc[:0], run_id="rr", stage="rerank")
    with pytest.raises(ValueError, match="repeat"):
        db.load_run(con, pd.concat([predictions, predictions]), run_id="rr", stage="rerank")
    with pytest.raises(ValueError, match="1 items have no rank-1"):
        db.load_run(con, predictions.iloc[1:], run_id="rr", stage="rerank")
    assert con.execute("SELECT count(*) FROM runs").fetchone() == (0,)


def test_adjudication_code_must_be_a_candidate_of_the_input_run(con):
    chosen = db.to_predictions(_adjudicated(["K02", "ABSTAIN", "K21"]), ITEMIDS)
    with pytest.raises(ValueError, match="input run 'rr' is not loaded"):
        db.load_run(con, chosen, run_id="adj", stage="adjudicate", input_run="rr")
    _load_rerank(con)
    assert db.load_run(con, chosen, run_id="adj", stage="adjudicate", input_run="rr") == 3
    assert con.execute(
        "SELECT loinc, score FROM predictions WHERE run_id = 'adj' ORDER BY itemid"
    ).fetchall() == [("K02", None), ("ABSTAIN", None), ("K21", None)]

    # K11 is a candidate of item 102, not of item 101: the whole load is refused
    outside = db.to_predictions(_adjudicated(["K11", "K11", "K21"]), ITEMIDS)
    with pytest.raises(ValueError, match="1 codes are not among the loaded candidates"):
        db.load_run(con, outside, run_id="bad", stage="adjudicate", input_run="rr")
    assert con.execute("SELECT count(*) FROM predictions WHERE run_id = 'bad'").fetchone() == (0,)
    assert con.execute("SELECT count(*) FROM runs WHERE run_id = 'bad'").fetchone() == (0,)

    # the candidates another run chose from cannot be swapped underneath it
    with pytest.raises(ValueError, match="holds the candidates of adj"):
        _load_rerank(con, replace=True)


def test_record_decision_appends_and_validates(con):
    when = datetime(2026, 1, 2, 3, 4, 5)
    common = {"itemid": 101, "run_id": "rr", "reviewer": " ada ", "reviewed_at": when}
    db.record_decision(con, decision=db.ACCEPT, loinc="K01", note="", **common)
    db.record_decision(con, decision=db.SKIP, loinc=None, note="two fit equally", **common)
    assert con.execute("SELECT * FROM review_decisions").fetchall() == [
        (101, "rr", "ada", "accept", "K01", when, None),
        (101, "rr", "ada", "skip", None, when, "two fit equally"),
    ]
    with pytest.raises(ValueError, match="decision must be one of"):
        db.record_decision(con, decision="maybe", loinc="K01", **common)
    with pytest.raises(ValueError, match="need a code"):
        db.record_decision(con, decision=db.OVERRIDE, loinc=None, **common)
    with pytest.raises(ValueError, match="need a code"):
        db.record_decision(con, decision=db.SKIP, loinc="K01", **common)
    with pytest.raises(ValueError, match="reviewer"):
        db.record_decision(con, decision=db.ACCEPT, loinc="K01", **(common | {"reviewer": " "}))
    assert con.execute("SELECT count(*) FROM review_decisions").fetchone() == (2,)


def test_run_with_decisions_cannot_be_replaced(con):
    _load_rerank(con)
    db.record_decision(con, itemid=101, run_id="rr", reviewer="ada", decision=db.ACCEPT,
                       loinc="K01", reviewed_at=datetime(2026, 1, 2))
    with pytest.raises(ValueError, match="has 1 review decisions"):
        _load_rerank(con, replace=True)
