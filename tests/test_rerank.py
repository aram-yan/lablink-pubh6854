"""Offline tests for the reranking stage.

`OverlapScorer` stands in for the cross-encoder: it scores a (query, text)
pair by the number of shared lower-cased tokens, so the expected order is
obvious and nothing is downloaded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lablink import rerank as rr
from lablink.retrieve import CANDIDATE_COLUMNS


class OverlapScorer:
    def __init__(self):
        self.calls: list[dict] = []

    def predict(self, pairs, **kwargs):
        self.calls.append(kwargs)
        out = []
        for q, t in pairs:
            qt = set(q.lower().replace("|", " ").split())
            tt = set(t.lower().replace("|", " ").split())
            out.append(float(len(qt & tt)))
        return np.asarray(out, dtype=np.float32)


def _catalog():
    return pd.DataFrame({
        "loinc": ["1-1", "2-2", "3-3", "4-4"],
        "catalog_text": [
            "Hemoglobin in Blood | Hemoglobin | Bld",
            "Glucose in Urine | Glucose | Urine",
            "Glucose in Blood | Glucose | Bld",
            "Potassium in Serum | Potassium | Ser",
        ],
    })


def _candidates():
    # retrieval put the wrong glucose first for query 1; query 0 is already right
    rows = [
        (0, 1, "1-1", 0.9), (0, 2, "3-3", 0.5), (0, 3, "4-4", 0.1),
        (1, 1, "3-3", 0.8), (1, 2, "2-2", 0.7), (1, 3, "1-1", 0.2),
    ]
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


QUERIES = ["hemoglobin blood", "glucose urine"]


def test_rerank_reorders_per_query_and_keeps_retrieval_columns():
    out = rr.rerank(_candidates(), QUERIES, _catalog(), scorer=OverlapScorer())
    assert list(out.columns) == rr.RERANK_COLUMNS
    assert len(out) == 6
    q1 = out[out["query_idx"].eq(1)]
    assert q1["loinc"].tolist() == ["2-2", "3-3", "1-1"]
    assert q1["rank"].tolist() == [1, 2, 3]
    assert q1["retrieval_rank"].tolist() == [2, 1, 3]
    assert q1["retrieval_score"].tolist() == [0.7, 0.8, 0.2]
    assert q1["score"].tolist() == [2.0, 1.0, 0.0]


def test_rerank_breaks_ties_by_retrieval_rank():
    out = rr.rerank(_candidates(), QUERIES, _catalog(), scorer=OverlapScorer())
    q0 = out[out["query_idx"].eq(0)]
    # "hemoglobin blood": 1-1 scores 2, 3-3 scores 1 (blood), 4-4 scores 0
    assert q0["loinc"].tolist() == ["1-1", "3-3", "4-4"]
    # force a tie: two candidates with identical text overlap keep retrieval order
    cands = pd.DataFrame([(0, 1, "4-4", 0.9), (0, 2, "2-2", 0.8)], columns=CANDIDATE_COLUMNS)
    tied = rr.rerank(cands, ["zzz qqq"], _catalog(), scorer=OverlapScorer())
    assert tied["loinc"].tolist() == ["4-4", "2-2"] and tied["score"].tolist() == [0.0, 0.0]


def test_rerank_never_adds_or_drops_candidates():
    cands = _candidates()
    out = rr.rerank(cands, QUERIES, _catalog(), scorer=OverlapScorer())
    for q in (0, 1):
        before = set(cands.loc[cands["query_idx"].eq(q), "loinc"])
        after = set(out.loc[out["query_idx"].eq(q), "loinc"])
        assert before == after


def test_rerank_passes_batch_size_and_progress_to_scorer():
    scorer = OverlapScorer()
    rr.rerank(_candidates(), QUERIES, _catalog(), scorer=scorer, batch_size=7, progress=True)
    assert scorer.calls == [{"batch_size": 7, "show_progress_bar": True}]


def test_rerank_validates_inputs():
    with pytest.raises(ValueError, match="not in the catalog"):
        rr.rerank(_candidates(), QUERIES, _catalog().head(2), scorer=OverlapScorer())
    with pytest.raises(ValueError, match="beyond the queries"):
        rr.rerank(_candidates(), QUERIES[:1], _catalog(), scorer=OverlapScorer())
    with pytest.raises(ValueError, match="lack columns"):
        rr.rerank(_candidates().drop(columns="score"), QUERIES, _catalog(), scorer=OverlapScorer())


def test_rerank_empty_input_gives_empty_output():
    out = rr.rerank(_candidates().iloc[0:0], QUERIES, _catalog(), scorer=OverlapScorer())
    assert list(out.columns) == rr.RERANK_COLUMNS and out.empty


def test_confidence_table_margin_and_correctness():
    reranked = rr.rerank(_candidates(), QUERIES, _catalog(), scorer=OverlapScorer())
    items = pd.DataFrame({"itemid": [11, 12], "label": ["a", "b"],
                          "fluid": ["Blood", "Urine"], "category": ["x", "y"]})
    gold = pd.Series({0: "1-1", 1: None})
    conf = rr.confidence_table(reranked, items, gold)
    assert list(conf.columns) == rr.CONFIDENCE_COLUMNS
    assert conf["itemid"].tolist() == [11, 12]
    assert conf["top1"].tolist() == ["1-1", "2-2"]
    # query 0: 1-1 scores 2, 3-3 scores 1 -> margin 1; query 1: 2-2 scores 2, 3-3 scores 1
    assert conf["margin"].tolist() == [1.0, 1.0]
    assert conf.loc[0, "correct"] is True or conf.loc[0, "correct"] == True  # noqa: E712
    assert pd.isna(conf.loc[1, "correct"])  # unscorable item


def test_confidence_table_single_candidate_has_missing_margin():
    one = pd.DataFrame([(0, 1, "1-1", 0.5)], columns=CANDIDATE_COLUMNS)
    reranked = rr.rerank(one, ["hemoglobin"], _catalog(), scorer=OverlapScorer())
    items = pd.DataFrame({"itemid": [7], "label": ["a"], "fluid": ["Blood"], "category": ["x"]})
    conf = rr.confidence_table(reranked, items, pd.Series({0: "2-2"}))
    assert pd.isna(conf.loc[0, "margin"]) and conf.loc[0, "correct"] == False  # noqa: E712


def _write_inputs(tmp_path):
    """Three lab items (one unscorable), the gold file, the catalog and v1 candidates."""
    import json

    from lablink import data

    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    pd.DataFrame({
        "itemid": [1, 2, 3],
        "label": ["Hemoglobin", "Glucose", "Sodium"],
        "fluid": ["Blood", "Urine", "Blood"],
        "category": ["Hematology", "Chemistry", "Chemistry"],
    }).to_csv(raw / "d_labitems.csv.gz", index=False)
    pd.DataFrame({
        data.GOLD_ITEMID_COL: [1, 2, 3],
        "label": ["Hemoglobin", "Glucose", "Sodium"],
        "omop_concept_code": ["1-1", "2-2", None],
        "omop_concept_name": ["h", "g", None],
        "omop_vocabulary_id": ["LOINC"] * 3,
    }).to_csv(raw / "d_labitems_to_loinc.csv", index=False)
    cat_path = tmp_path / "catalog.parquet"
    _catalog().to_parquet(cat_path, index=False)
    cands = pd.concat([_candidates(), pd.DataFrame(
        [(2, 1, "4-4", 0.9), (2, 2, "3-3", 0.5), (2, 3, "1-1", 0.1)], columns=CANDIDATE_COLUMNS
    )])
    cands_path = tmp_path / "candidates_retrieval.parquet"
    cands.to_parquet(cands_path, index=False)
    return json, tmp_path / "data", cat_path, cands_path


def test_rerank_command_end_to_end_offline(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from lablink import cli

    json, data_dir, cat_path, cands_path = _write_inputs(tmp_path)
    monkeypatch.setattr(rr, "load_scorer", lambda name: OverlapScorer())
    out = tmp_path / "candidates_rerank.parquet"
    metrics = tmp_path / "metrics_rerank.json"
    confidence = tmp_path / "confidence_rerank.tsv"
    result = CliRunner().invoke(cli.main, [
        "rerank", "--candidates", str(cands_path), "--data-dir", str(data_dir),
        "--catalog", str(cat_path), "--out", str(out), "--metrics", str(metrics),
        "--confidence", str(confidence), "--batch-size", "4",
    ])
    conf = pd.read_csv(confidence, sep="\t")
    assert list(conf.columns) == rr.CONFIDENCE_COLUMNS and len(conf) == 3
    assert conf["itemid"].tolist() == [1, 2, 3]
    assert conf["correct"].tolist()[:2] == [True, True] and pd.isna(conf["correct"].iloc[2])
    assert result.exit_code == 0, result.output
    reranked = pd.read_parquet(out)
    assert list(reranked.columns) == rr.RERANK_COLUMNS and len(reranked) == 9
    m = json.loads(metrics.read_text())
    assert m["stage"] == "rerank" and m["n_pairs_scored"] == 9 and m["k"] == 3
    assert m["n_scorable"] == 2 and m["seconds"] >= 0
    # retrieval had query 1 wrong at rank 1 (recall@1 = 1/2); the overlap scorer fixes it
    assert m["recall_at_1"] == pytest.approx(1.0) and m["recall_at_3"] == pytest.approx(1.0)
    assert "recall_at_5" not in m
    assert "scoring 9" in result.output


@pytest.mark.network
def test_real_cross_encoder_prefers_matching_specimen():
    """Downloads cross-encoder/ms-marco-MiniLM-L-6-v2 on first run; `pytest -m network`."""
    out = rr.rerank(_candidates(), QUERIES, _catalog())
    assert out[out["query_idx"].eq(1) & out["rank"].eq(1)]["loinc"].item() == "2-2"
