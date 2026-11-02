import pandas as pd
import pytest

from lablink.adjudicate import ABSTAIN, enforce_candidate_set
from lablink.evaluate import error_table, precision_at_k


def _cands():
    # query 0: gold at rank 1; query 1: gold at rank 3; query 2: miss; query 3: unscorable
    rows = []
    lists = [["A", "B", "C"], ["X", "Y", "G1"], ["M", "N", "O"], ["P", "Q", "R"]]
    for q, codes in enumerate(lists):
        rows += [(q, r + 1, c, 1.0 - 0.1 * r) for r, c in enumerate(codes)]
    return pd.DataFrame(rows, columns=["query_idx", "rank", "loinc", "score"])


def _gold():
    return pd.Series({0: "A", 1: "G1", 2: "ZZ", 3: None})


def test_precision_at_k_excludes_unscorable_from_denominator():
    assert precision_at_k(_cands(), _gold(), k=1) == pytest.approx(1 / 3)
    assert precision_at_k(_cands(), _gold(), k=3) == pytest.approx(2 / 3)


def test_precision_raises_without_gold():
    with pytest.raises(ValueError):
        precision_at_k(_cands(), pd.Series({0: None}), k=1)


def test_error_table_lists_only_misses():
    err = error_table(_cands(), _gold(), k=3)
    assert err["query_idx"].tolist() == [2]
    assert err.loc[0, "gold"] == "ZZ" and err.loc[0, "top1"] == "M"


def test_llm_choice_outside_candidates_becomes_abstain():
    allowed = {"1-1", "2-2"}
    assert enforce_candidate_set("2-2", allowed) == "2-2"
    assert enforce_candidate_set(" 1-1 ", allowed) == "1-1"
    assert enforce_candidate_set("3-3", allowed) == ABSTAIN
    assert enforce_candidate_set(None, allowed) == ABSTAIN
