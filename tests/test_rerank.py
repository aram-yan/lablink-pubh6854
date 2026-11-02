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


@pytest.mark.network
def test_real_cross_encoder_prefers_matching_specimen():
    """Downloads cross-encoder/ms-marco-MiniLM-L-6-v2 on first run; `pytest -m network`."""
    out = rr.rerank(_candidates(), QUERIES, _catalog())
    assert out[out["query_idx"].eq(1) & out["rank"].eq(1)]["loinc"].item() == "2-2"
