"""Tests for the specimen rule: the stated specimen, else blood, serum or plasma (offline)."""
from __future__ import annotations

import pandas as pd
import pytest

from lablink import family_retrieval as fr
from lablink import specimen as sp


@pytest.mark.parametrize("label, fluid, best, zero", [
    ("Creatinine", None, "Ser/Plas", "Urine"),  # nothing stated: blood, serum or plasma
    ("Creatinine", "Blood", "Bld", "Plr fld"),
    ("Creatinine", "Urine", "Urine", "Ser/Plas"),  # the fluid states it
    ("Sodium, Urine", None, "Urine", "Ser/Plas"),  # the label states it
    ("Chloride, Whole Blood", "Blood", "Bld", "Ser/Plas"),  # label over fluid
    ("Creatinine, Pleural", "Pleural", "Plr fld", "Ser/Plas"),
    ("Creatinine", "Other Body Fluid", "Body fld", "Ser/Plas"),
    ("Blood", "Urine", "Urine", "Ser/Plas"),  # "Blood" in urine is the analyte
    ("Plasma#", "Ascites", "Periton fld", "Plas"),  # plasma cells, not plasma
    ("Rapid Plasma Reagin Test", None, "Ser", "Urine"),  # an analyte's name, so the default
])
def test_rule_prefs(label, fluid, best, zero):
    rule = sp.rule_prefs(label, fluid)
    assert rule.get(best) == 1.0
    assert rule.get(zero) == 0.0


def test_broader_specimens_fit_halfway_and_other_persons_never():
    blood = sp.rule_prefs("Glucose")
    assert blood.get("XXX") == 0.5 and blood.get("Bld/Bone mar") == 0.5
    assert blood.get("RBC") == 0.5
    assert blood.get("PPP^Control") == 0.0 and blood.get("Bld^Fetus") == 0.0
    assert blood.get("Urine+Ser/Plas") == 0.0  # two specimens, not an or-list
    pleural = sp.rule_prefs("Protein", "Pleural")
    assert pleural.get("Body fld") == 0.5 and pleural.get("Plr fld") == 1.0
    body = sp.rule_prefs("Protein", "Other Body Fluid")
    assert body.get("Body fld") == 1.0 and body.get("XXX") == 0.5
    assert body.get("Amnio fld") == 0.5 and body.get("Dial fld") == 0.0


def test_names_specimen():
    assert not sp.names_specimen("Glucose") and not sp.names_specimen("Glucose", "Blood")
    assert sp.names_specimen("Glucose", "Urine") and sp.names_specimen("Albumin, Blood")


def test_rule_goes_before_learned_shares_in_the_reorder():
    parts = pd.DataFrame({"loinc": ["S", "B", "U"], "SYSTEM": ["Ser/Plas", "Bld", "Urine"],
                          "concept": "Na | SCnc | Pt | Qn", "common_rank": [1.0, 2.0, 3.0]})
    cands = pd.DataFrame({"query_idx": 0, "rank": [1, 2, 3], "loinc": ["U", "S", "B"],
                          "score": [3.0, 2.0, 1.0]})
    learned = lambda q: {"Urine": 0.9, "Bld": 0.1}  # noqa: E731
    out = fr.reorder_within_concepts(cands, parts, learned)
    assert out["loinc"].tolist() == ["U", "B", "S"]
    rule = {0: sp.rule_prefs("Sodium, Whole Blood")}
    out = fr.reorder_within_concepts(cands, parts, learned, rule=rule.get)
    assert out["loinc"].tolist() == ["B", "U", "S"]  # whole blood first, then the shares
    rule = {0: sp.rule_prefs("Sodium")}
    out = fr.reorder_within_concepts(cands, parts, learned, rule=rule.get)
    assert out["loinc"].tolist() == ["B", "S", "U"]  # blood default, then the shares
