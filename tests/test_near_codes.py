"""Tests for the near-equivalent code classification (offline, synthetic LOINC rows)."""
from __future__ import annotations

import pandas as pd

from lablink.near_codes import (
    AXES,
    NEAR_RULES,
    LoincRelations,
    active_group_terms,
    classify_axes,
    clusters,
    differing_axes,
    nested_components,
    split_divisor,
)


def _axes(comp, prop="MCnc", time="Pt", system="Ser/Plas", scale="Qn", method=None):
    return dict(zip(AXES, (comp, prop, time, system, scale, method), strict=True))


def _loinc():
    rows = {
        "G-1": _axes("Glucose"),
        "G-2": _axes("Glucose", system="Bld"),
        "G-3": _axes("Glucose", prop="SCnc"),
        "G-4": _axes("Glucose", method="Test strip"),
        "G-5": _axes("Glucose", system="Urine", scale="Ord", prop="PrThr"),
        "G-6": _axes("Glucose", system="Urine"),
        "G-7": _axes("Glucose", prop="SCnc", system="Bld"),
        "C-1": _axes("Calcium"),
        "C-2": _axes("Calcium.ionized"),
        "N-1": _axes("Sodium", prop="SCnc"),
        "OLD": _axes("Glucose", time="XXX"),
    }
    return pd.DataFrame([{"LOINC_NUM": k, **v} for k, v in rows.items()])


def _relations():
    mapto = pd.DataFrame({"LOINC": ["OLD"], "MAP_TO": ["G-1"]})
    groups = pd.DataFrame({"LoincNumber": ["G-1", "G-2", "C-1", "G-1", "G-6"],
                           "GroupId": ["LG1", "LG1", "LG2", "LGu", "LGu"],
                           "ParentGroupId": ["LG100-4", "LG100-4", "LG100-4", "LG74-7",
                                             "LG74-7"]})
    hierarchy = pd.DataFrame({
        "CODE": ["LPc", "LPcsp", "LPcisp", "LPnyc", "C-1", "C-2", "N-1"],
        "PATH_TO_ROOT": ["LProot", "LProot.LPc", "LProot.LPc.LPci", "LProot",
                         "LProot.LPc.LPcsp", "LProot.LPc.LPci.LPcisp", "LProot.LPnyc"],
        "IMMEDIATE_PARENT": ["LProot", "LPc", "LPci", "LProot", "LPcsp", "LPcisp", "LPnyc"],
        "CODE_TEXT": ["Calcium", "Calcium | Serum or Plasma | Chem",
                      "Calcium.ionized | Serum or Plasma | Chem", "Lab terms not yet categorized",
                      "c1", "c2", "n1"],
    })
    return LoincRelations.from_tables(_loinc(), mapto, groups, hierarchy)


def test_differing_axes_treats_missing_method_as_empty():
    a, b = _axes("Glucose"), _axes("Glucose", method=float("nan"))
    assert differing_axes(a, b) == ()
    assert differing_axes(a, _axes("Glucose", system="Bld", method="Test strip")) == (
        "system", "method")


def test_nested_components_needs_a_subpart_mark():
    assert nested_components("Calcium", "Calcium.ionized")
    assert nested_components("Glucose^2H post 75 g glucose PO", "Glucose")
    assert not nested_components("Iron", "Ironwood")
    assert not nested_components("Sodium", "Sodium")


def test_classify_axes_single_axis_multi_axis_nested_unrelated():
    base = _axes("Glucose")
    assert classify_axes(base, _axes("Glucose", method="Test strip")) == "method"
    assert classify_axes(base, _axes("Glucose", prop="SCnc")) == "property"
    assert classify_axes(base, _axes("Glucose", system="Bld")) == "system"
    assert classify_axes(base, _axes("Glucose", scale="Ord")) == "scale"
    assert classify_axes(base, _axes("Glucose", prop="SCnc", system="Bld")) == "same_component"
    assert classify_axes(base, _axes("Glucose.free")) == "nested_component"
    assert classify_axes(base, _axes("Sodium")) == "unrelated"
    assert classify_axes(base, _axes("Sodium"), nested=True) == "nested_component"
    assert classify_axes(base, dict(base)) == "same_axes"


def test_divisor_kind_and_split():
    assert split_divisor("Lactate dehydrogenase 1/Lactate dehydrogenase.total") == (
        "Lactate dehydrogenase 1", "Lactate dehydrogenase.total")
    assert split_divisor("Coagulation factor XII activity actual/Normal") == (
        "Coagulation factor XII activity", "actual/Normal")
    assert split_divisor("Sodium") == ("Sodium", "")
    frac = _axes("Cells.CD19/Cells", prop="NFr")
    assert classify_axes(frac, _axes("Cells.CD19", prop="NCnc")) == "divisor"
    assert classify_axes(frac, _axes("Cells.CD19/Lymphocytes", prop="NFr")) == "divisor"
    assert classify_axes(_axes("Granulocytes/Leukocytes"),
                         _axes("Neutrophils/Leukocytes")) == "unrelated"


def test_relations_kind_uses_mapto_hierarchy_and_unknown_codes():
    rel = _relations()
    assert rel.kind("G-1", "G-1") == "identical"
    assert rel.kind("G-1", "OLD") == "replacement" == rel.kind("OLD", "G-1")
    assert rel.kind("G-1", "ZZZ") == "unknown"
    assert rel.kind("C-1", "C-2") == "nested_component"
    assert rel.hierarchy_nested("C-2", "C-1")
    assert not rel.same_parent("C-1", "C-2")
    # an uncategorised code sits under the root, which is on every path: no nesting
    assert not rel.hierarchy_nested("N-1", "C-1") and rel.kind("N-1", "C-1") == "unrelated"


def test_describe_flags_blood_and_mass_molar_pairs():
    rel = _relations()
    d = rel.describe("G-1", "G-2")
    assert d["kind"] == "system" and d["blood_pair"] and d["same_group"]
    assert d["shared_groups"] == "LG1"
    assert not rel.describe("G-1", "G-6")["blood_pair"]  # urine is not blood
    urine = rel.describe("G-1", "G-6")  # share only a broad (urine roll-up) group
    assert urine["same_group"] and not urine["same_narrow_group"]
    assert d["same_narrow_group"] and d["shared_parent_groups"] == "LG100-4"
    assert rel.describe("G-1", "G-3")["mass_molar_pair"]
    assert not rel.describe("G-1", "G-7")["mass_molar_pair"]  # two axes differ


def test_near_rules_on_real_pairs():
    rel = _relations()
    rollup, close = NEAR_RULES["loinc_rollup"], NEAR_RULES["close"]
    assert rollup(rel.describe("G-1", "OLD"))      # replacement
    assert rollup(rel.describe("G-1", "G-4"))      # method only
    assert rollup(rel.describe("G-1", "G-3"))      # mass vs molar
    assert not rollup(rel.describe("G-1", "G-6"))  # serum vs urine: one axis, not a roll-up
    assert close(rel.describe("G-1", "G-6"))
    assert not close(rel.describe("G-1", "G-5"))   # three axes differ
    assert not close(rel.describe("G-1", "N-1"))


def test_active_group_terms_drops_inactive_groups():
    terms = pd.DataFrame({"LoincNumber": ["A", "B"], "GroupId": ["LG1", "LG2"]})
    groups = pd.DataFrame({"GroupId": ["LG1", "LG2"], "ParentGroupId": ["P", "P"],
                           "Status": ["Active", "Inactive"]})
    out = active_group_terms(terms, groups)
    assert out["LoincNumber"].tolist() == ["A"] and out["ParentGroupId"].tolist() == ["P"]


def test_clusters_are_connected_components_in_list_order():
    pairs = {frozenset("ac"), frozenset("cd")}
    labels = clusters("abcde", lambda x, y: frozenset((x, y)) in pairs)
    assert labels == [0, 1, 0, 0, 2]
