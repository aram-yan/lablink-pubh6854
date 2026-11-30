"""Tests for result-type cues, the learned reranker's plumbing and query parts (offline)."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from lablink import learned_rerank as lr
from lablink import query_parts as qp
from lablink import result_type as rt


@pytest.mark.parametrize("prop, scale, divisor, expected", [
    ("NFr", "Qn", "", "fraction"), ("MFr.DF", "Qn", "", "fraction"),
    ("MCnc", "Qn", "Hemoglobin.total", "fraction"), ("NCnc", "Qn", "", "count"),
    ("MCnc", "Qn", "", "mass"), ("SCnc", "Qn", "", "moles"), ("CCnc", "Qn", "", "activity"),
    ("ACnc", "Qn", "", "units"), ("Titr", "Qn", "", "titer"), ("PrThr", "Ord", "", "presence"),
    ("MRto", "Qn", "", "ratio"), ("Imp", "Nom", "", "interpretation"),
    ("Type", "Nom", "", "presence"),
])
def test_result_class(prop, scale, divisor, expected):
    assert rt.result_class(prop, scale, divisor) == expected


def test_label_cues():
    assert rt.label_cues("Polys#") == ({"count"}, set())
    assert rt.label_cues("Lymphocytes, Percent") == ({"fraction"}, set())
    assert rt.label_cues("CD3 %")[0] == {"fraction"}
    assert rt.label_cues("HIT-Ab Numerical Result") == (set(), {"presence", "interpretation"})
    assert rt.label_cues("Glucose") == (set(), set())
    assert rt.label_cues("Absolute Lymphocyte Count") == ({"count"}, {"fraction"})
    assert rt.label_cues("Absolute A1c") == (set(), {"fraction"})  # a mass, not a count


def _parts():
    rows = [("N-pct", "Neutrophils", "Bld", "fraction", 20), ("N-abs", "Neutrophils", "Bld",
            "count", 40), ("N-pres", "Neutrophils", "Bld", "presence", math.inf),
            ("G", "Glucose", "Ser/Plas", "mass", 6)]
    return pd.DataFrame(rows, columns=["loinc", "analyte_core", "SYSTEM", "result_class",
                                       "common_rank"])


def _table(codes):
    return pd.DataFrame({"query_idx": 0, "rank": range(1, len(codes) + 1), "loinc": codes,
                         "score": 1.0})


def test_reorder_result_type_cue_then_default():
    t = _table(["N-pres", "G", "N-abs", "N-pct"])
    by_cue = rt.reorder_result_type(t, _parts(), {0: "Polys#"})
    assert by_cue["loinc"].tolist() == ["N-abs", "G", "N-pct", "N-pres"]  # slots 1, 3, 4 reused
    by_use = rt.reorder_result_type(t, _parts(), {0: "Polys"})
    assert by_use["loinc"].tolist() == ["N-pct", "G", "N-abs", "N-pres"]  # most used first
    as_is = rt.reorder_result_type(t, _parts(), {0: "Polys"}, use_rank=False)
    assert as_is["loinc"].tolist() == t["loinc"].tolist()
    prior = rt.reorder_result_type(t, _parts(), {0: "Polys"},
                                   default=lambda q, k: 1.0 if k == "count" else 0.0)
    assert prior["loinc"].iloc[0] == "N-abs"


def test_fold_assignment_is_stable_and_covers_every_item():
    a = lr.fold_assignment([5, 3, 9, 1], folds=2)
    assert a == lr.fold_assignment([1, 3, 5, 9], folds=2) and set(a) == {1, 3, 5, 9}
    assert set(a.values()) <= {0, 1}


def test_cross_fitted_rerank_never_trains_on_the_item():
    # two features: the gold is the candidate with feature 1; the model must learn it
    rows = []
    for q in range(40):
        for r, c in enumerate(["a", "b"], start=1):
            rows.append({"query_idx": q, "loinc": c, "rank": r,
                         **{f: 0.0 for f in lr.FEATURES}})
            rows[-1]["ce_score"] = 1.0 if c == "b" else 0.0
    feats = pd.DataFrame(rows)
    gold = pd.Series({q: "b" for q in range(40)})
    out = lr.cross_fitted_rerank(feats, gold, lr.fold_assignment(range(40), folds=4))
    assert (out[out["rank"].eq(1)]["loinc"] == "b").all()
    assert set(out.columns) == {"query_idx", "rank", "loinc", "score", "input_rank",
                                "input_score"}


def test_analyte_query_drops_cue_specimen_and_method_words():
    assert qp.analyte_query("Absolute Lymphocyte Count") == "lymphocyte"
    assert qp.analyte_query("Glucose, Urine") == "glucose"
    assert qp.analyte_query("HIV 1 Ab Confirmation") == "hiv 1 ab"
    assert qp.analyte_query("Urine") == "urine"  # nothing left: keep the label
    cat = pd.DataFrame({"loinc": ["1"], "COMPONENT": ["Hemoglobin"], "RELATEDNAMES2": ["Hgb; Hb"]})
    assert qp.component_catalog(cat)["catalog_text"].tolist() == ["Hemoglobin | Hgb; Hb"]
