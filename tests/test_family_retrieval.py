"""Tests for using LOINC families in retrieval (offline, synthetic codes)."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from lablink import adjudicate as adj
from lablink import family_retrieval as fr

# code: component, property, system, method, common test rank (0 = unranked)
CODES = {
    "G-SP": ("Glucose", "MCnc", "Ser/Plas", "", 6),
    "G-B": ("Glucose", "MCnc", "Bld", "", 52),
    "G-BA": ("Glucose", "MCnc", "BldA", "", 0),
    "G-SPm": ("Glucose", "MCnc", "Ser/Plas", "Enzymatic", 900),
    "G-S": ("Glucose", "SCnc", "Ser/Plas", "", 0),
    "N-SP": ("Sodium", "SCnc", "Ser/Plas", "", 3),
    "N-B": ("Sodium", "SCnc", "Bld", "", 40),
}


def parts():
    rows = []
    for code, (comp, prop, system, method, rank) in CODES.items():
        rows.append({"loinc": code, "COMPONENT": comp, "PROPERTY": prop, "TIME_ASPCT": "Pt",
                     "SYSTEM": system, "SCALE_TYP": "Qn", "METHOD_TYP": method,
                     "concept": f"{comp} | {prop} | Pt | Qn",
                     "common_rank": rank if rank else math.inf})
    return pd.DataFrame(rows)


def table(lists):
    return pd.DataFrame([(q, r, c, 1.0 / r) for q, codes in lists.items()
                         for r, c in enumerate(codes, start=1)],
                        columns=["query_idx", "rank", "loinc", "score"])


def test_learned_preferences_and_fallback():
    groups = pd.Series(["Blood|Chemistry", "Blood|Chemistry", "Blood|Blood Gas", "Urine|Chem"])
    system_of = {c: v[2] for c, v in CODES.items()}
    prefs = fr.learn_specimen_prefs(pd.Series(["G-SP", "N-SP", "G-B", None]), groups, system_of)
    assert prefs["Blood|Chemistry"] == {"Ser/Plas": 1.0}
    assert prefs["Blood|*"] == pytest.approx({"Ser/Plas": 2 / 3, "Bld": 1 / 3})
    assert fr.prefs_for("Blood|Hematology", prefs) == prefs["Blood|*"]  # unseen category
    assert fr.prefs_for("Stool|Chem", prefs) == {}


def test_cross_fitted_preferences_never_use_the_item_itself():
    gold = pd.Series({i: ("G-B" if i == 0 else "G-SP") for i in range(10)})
    groups = pd.Series(["Blood|Chemistry"] * 10)
    system_of = {c: v[2] for c, v in CODES.items()}
    cf = fr.cross_fitted_prefs(gold, groups, system_of, folds=10)
    assert "Bld" not in cf[0]["Blood|Chemistry"]  # item 0 is the only blood gold
    assert cf[1]["Blood|Chemistry"]["Bld"] > 0


def test_reorder_keeps_each_concepts_slots():
    cands = table({0: ["G-SP", "N-SP", "G-B", "G-BA", "N-B"]})
    out = fr.reorder_within_concepts(cands, parts(), lambda q: {"Bld": 0.9, "Ser/Plas": 0.1})
    assert out["loinc"].tolist() == ["G-B", "N-B", "G-SP", "G-BA", "N-SP"]
    assert out["input_rank"].tolist() == [3, 5, 1, 4, 2] and out["rank"].tolist() == [1, 2, 3, 4, 5]
    # no preference: the more used code first, then the input order
    out = fr.reorder_within_concepts(cands, parts(), lambda q: {})
    assert out["loinc"].tolist() == ["G-SP", "N-SP", "G-B", "G-BA", "N-B"]
    assert set(out["loinc"]) == set(cands["loinc"])


def test_group_for_display_contiguous_concepts_with_parts():
    cands = table({0: ["G-SP", "N-SP", "G-SPm", "G-S", "G-B"]})
    names = {c: f"name {c}" for c in CODES}
    out = fr.group_for_display(cands, parts(), names, top_n=4)
    assert out["loinc"].tolist() == ["G-SP", "G-SPm", "N-SP", "G-S"]  # top 4, mass group first
    assert out["group"].tolist() == ["A", "A", "", ""]
    assert out["display"].iloc[1] == "name G-SPm [group A: same test, specimen Ser/Plas, " \
        "method Enzymatic]"
    assert out["display"].iloc[2] == "name N-SP"


def test_concept_recall_and_capped_pool():
    concept_of = parts().set_index("loinc")["concept"].to_dict()
    cands = table({0: ["G-SP", "G-SPm", "N-SP", "G-B"], 1: ["N-SP", "G-S"]})
    gold = pd.Series({0: "G-B", 1: "G-S", 2: None})
    # item 0: G-SP at rank 1 shares G-B's concept; item 1: G-S's concept only at rank 2
    assert fr.concept_recall(cands, gold, concept_of, 1) == 0.5
    assert fr.concept_recall(cands, gold, concept_of, 3) == 1.0
    pool = fr.capped_pool(cands, concept_of, cap=1, depth=3)
    assert pool[pool.query_idx.eq(0)]["loinc"].tolist() == ["G-SP", "N-SP"]
    assert pool[pool.query_idx.eq(0)]["input_rank"].tolist() == [1, 3]


def test_adjudicate_shows_the_display_text():
    seen = []

    class Client:
        def __init__(self):
            from types import SimpleNamespace
            self.messages = SimpleNamespace(create=self.create)

        def create(self, **kwargs):
            from types import SimpleNamespace
            seen.append(kwargs["messages"][0]["content"])
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text='{"loinc": "G-B", "rationale": ""}')],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=1, output_tokens=1, cache_read_input_tokens=0))

    cands = table({0: ["G-SP", "G-B"]}).assign(display=["text one", "text two"])
    items = pd.DataFrame({"itemid": [1], "label": ["Glucose"], "fluid": ["Blood"],
                          "category": ["Blood Gas"]})
    catalog = pd.DataFrame({"loinc": list(CODES), "LONG_COMMON_NAME": list(CODES)})
    out = adj.adjudicate(cands, items, catalog, client=Client(), workers=1)
    assert out["loinc"].tolist() == ["G-B"]
    assert "1. G-SP: text one" in seen[0] and "2. G-B: text two" in seen[0]
