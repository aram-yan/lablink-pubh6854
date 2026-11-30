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
    assert not sp.names_specimen("Glucose") and not sp.names_specimen("Glucose", "Fluid")
    assert sp.names_specimen("Glucose", "Blood")  # the fluid says blood: stated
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


def _usage_table():
    rows = [  # (code, component, system, rank)
        ("1", "Creatinine", "Ser/Plas", 4), ("2", "Creatinine", "Urine", 150),
        ("3", "Albumin/Creatinine", "Urine", 60), ("4", "Protein/Creatinine", "Urine", 90),
        ("5", "Ketones", "Urine", 60), ("6", "Ketones", "Ser/Plas", 900),
        ("7", "Glucose", "Ser/Plas", 2), ("8", "Glucose", "Urine", 300),
        ("9", "Albumin", "Ser/Plas", 30), ("10", "Albumin", "Urine", 40),
        ("11", "Ketones", "XXX", 5),  # unspecified: counts for neither side
    ]
    return pd.DataFrame(rows, columns=["LOINC_NUM", "COMPONENT", "SYSTEM", "common_test_rank"])


def test_usage_profile_verdicts():
    prof = sp.usage_profile(_usage_table())
    assert prof.loc["ketones", "default"] == "not blood"  # mostly measured in urine
    assert prof.loc["glucose", "default"] == "blood"
    assert prof.loc["albumin", "default"] == "split"  # 40% of its usage is urine
    # creatinine alone is mostly serum, but most codes that involve it (as divisor) are urine
    assert prof.loc["creatinine", "usage_non_blood"] < 0.25
    assert prof.loc["creatinine", "code_share_non_blood"] == 0.75
    assert prof.loc["creatinine", "default"] == "split"
    assert prof.loc["ketones", "usual_non_blood"] == "Urine"


def test_exceptions_apply_only_when_nothing_is_stated():
    defaults = sp.analyte_defaults(sp.usage_profile(_usage_table()))
    silent = sp.rule_prefs("Ketones", None, defaults)
    assert silent.weight("Urine", "Ketones") == 1.0 and silent.weight("Ser/Plas", "Ketones") == 0.5
    assert silent.weight("Ser/Plas", "Glucose") == 1.0 and silent.weight("Urine", "Glucose") == 0
    split = sp.rule_prefs("Creatinine", None, defaults)
    assert split.weight("Ser/Plas", "Creatinine") == 1.0
    assert split.weight("Urine", "Creatinine") == 0.5  # close behind, not pushed down
    stated = sp.rule_prefs("Ketones", "Blood", defaults)  # the fluid says blood
    assert stated.weight("Ser/Plas", "Ketones") == 1.0 and stated.weight("Urine", "Ketones") == 0


def test_review_rows_list_exceptions_and_doubtful_blood_verdicts():
    prof = sp.usage_profile(_usage_table())
    dev = sp.dev_summary(pd.DataFrame({
        "label": ["Glucose", "Glucose", "Ketone", "Creatinine", "24 hr Creatinine"],
        "fluid": ["Urine", "Urine", "Urine", "Blood", "Urine"],
        "root": ["glucose", "glucose", "ketones", "creatinine", "creatinine"],
        "gold_system": ["Urine", "Urine", "Urine", "Ser/Plas", "Urine"]}))
    assert dev.loc["glucose", "examples"] == "Glucose [Urine] → Urine"  # no repeats
    assert dev.loc["creatinine", "dev_gold_in_blood"] == 0.5
    rows = sp.review_rows(prof, dev).set_index("analyte")
    assert set(rows.index) == {"glucose", "creatinine", "ketones", "albumin", "protein"}
    # glucose is a blood verdict, listed because its dev items are mostly urine
    assert rows.loc["glucose", "default"] == "blood"
    assert rows.loc["glucose", "priority"] == "dev items mostly outside blood"
    assert rows.loc["ketones", "priority"] == "most used"
    assert rows.loc["creatinine", "codes_non_blood"] == 3
    assert "3 of 4 ranked codes" in rows.loc["creatinine", "reason"]
    assert rows["usage_position"].is_monotonic_increasing
    assert sp.review_rows(prof)["dev_items"].eq(0).all()  # without dev items: LOINC only
