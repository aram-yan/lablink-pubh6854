"""Tests for LOINC family and umbrella rules (offline, synthetic terms)."""
from __future__ import annotations

import pandas as pd

from lablink import loinc_families as lf


def term(code, comp="Glucose", prop="MCnc", time="Pt", system="Ser/Plas", scale="Qn",
         method="", **parts):
    return {"LOINC_NUM": code, "COMPONENT": comp, "PROPERTY": prop, "TIME_ASPCT": time,
            "SYSTEM": system, "SCALE_TYP": scale, "METHOD_TYP": method,
            "analyte-core": parts.pop("core", comp), **parts}


def test_system_notation_rules():
    sc = lf.system_covers
    assert sc("XXX", "Ser/Plas") and sc("{Specimen}", "CSF")  # unspecified specimen
    assert sc("Ser/Plas", "Ser") and sc("Ser/Plas", "Plas")  # "/" = or
    assert sc("Ser/Plas/Bld", "Ser/Plas") and sc("Ser/Plas/Bld", "Bld")
    assert not sc("Ser", "Ser/Plas") and not sc("Ser/Plas", "Bld")
    assert sc("Bld", "Bld.dot") and sc("Plr fld", "Plr fld.spun")  # a dot narrows
    assert not sc("XXX", "Urine+Ser/Plas") and not sc("Urine", "Urine+Ser/Plas")  # "+" = both
    assert not sc("Bld", "Bld^Fetus") and sc("XXX^Fetus", "Bld^Fetus")  # whose specimen
    assert sc("Bld^Patient", "Bld")  # no super system means the patient


def test_curated_specimen_rules_can_be_switched_off():
    sc = lf.system_covers
    assert sc("Bld", "BldA") and sc("Bld", "BldCoV") and sc("Ser/Plas/Bld", "BldV")
    assert sc("Plas", "PPP") and sc("Ser/Plas", "PPP")
    assert sc("Body fld", "Plr fld") and sc("Body fld", "CSF") and sc("Body fld", "Synv fld.spun")
    assert not sc("Bld", "BldA", curated=False) and not sc("Body fld", "CSF", curated=False)
    assert not sc("BldA", "Bld") and not sc("Body fld", "Urine")
    assert not sc("Body fld", "Dial fld") and not sc("Body fld", "Dial fld.spun")


def test_method_time_scale_property_rules():
    assert lf.method_covers("", "IA") and lf.method_covers("IA", "IA.rapid")
    assert lf.method_covers("Microscopy.light", "Microscopy.light.HPF")
    assert not lf.method_covers("IA", "") and not lf.method_covers("IA", "IAx")
    assert lf.time_covers("XXX", "24H") and lf.time_covers("*", "Pt")
    assert not lf.time_covers("XXX", "Pt") and not lf.time_covers("24H", "XXX")
    assert lf.scale_covers("OrdQn", "Ord") and not lf.scale_covers("Qn", "OrdQn")
    assert lf.property_covers("MSCnc", "SCnc") and not lf.property_covers("MCnc", "SCnc")
    assert lf.property_covers("{Measurement}", "PrThr") and lf.time_covers("-", "24H")
    assert lf.scale_covers("-", "Ord") and not lf.scale_covers("Ord", "-")
    assert lf.convertible("MCnc", "SCnc") and lf.convertible("MRat", "SRat")
    assert lf.convertible("MFr", "MFr.DF") and lf.convertible("EntMCnc", "EntSCnc")
    assert not lf.convertible("MCnc", "ACnc") and not lf.convertible("MCnc", "MCnc")


def test_subsumes_needs_same_component_and_cover_on_every_part():
    spec = term("S-1", system="Ser/Plas", method="Enzymatic")
    assert lf.covered_axes(term("U-1", system="XXX"), spec) == ["system", "method"]
    assert lf.subsumes(term("U-2", method=""), spec)
    assert not lf.subsumes(spec, term("U-2"))
    assert not lf.subsumes(term("X", system="Bld"), spec)  # parallel specimens
    assert not lf.subsumes(term("Y", comp="Glucose^2H post 75 g glucose PO", system="XXX"), spec)
    assert lf.covered_axes(spec, dict(spec)) == []  # equal parts: covers, but no umbrella
    collating = term("M", prop="{Measurement}", time="-", scale="-", system="Ser/Plas")
    assert lf.covered_axes(collating, term("Q", prop="PrThr", scale="Ord", time="24H",
                                           system="Ser")) == ["property", "time", "system",
                                                               "scale"]
    assert not lf.subsumes(spec, dict(spec))


def test_relate_ladder():
    a = term("A-1")
    cases = {
        "same": term("A-1"),
        "umbrella": term("B", system="XXX"),
        "specimen_or_method": term("C", system="Bld", method="Test strip"),
        "convertible": term("D", prop="SCnc"),
        "result_type": term("E", prop="PrThr", scale="Ord"),
        "timing": term("F", time="24H", system="Urine"),
        "analyte_variant": term("G", comp="Glucose^post CFst", core="Glucose",
                                challenge="post CFst"),
        "unrelated": term("H", comp="Sodium", prop="SCnc"),
    }
    for expected, other in cases.items():
        assert lf.relate(a, other) == expected, expected
    old = term("OLD", time="XXX", system="Urine")
    assert lf.relate(a, old, replaced={frozenset(("A-1", "OLD"))}) == "replaced_by"
    assert lf.relate(a, {**a, "LOINC_NUM": "A-2"}) == "duplicate"
    assert lf.analyte_variant_kind(cases["analyte_variant"], a) == "challenge"


def test_umbrella_edges_direct_and_roots():
    terms = pd.DataFrame([
        term("SP", system="Ser/Plas"), term("S", system="Ser"), term("P", system="Plas"),
        term("SPB", system="Ser/Plas/Bld"), term("B", system="Bld"), term("X", system="XXX"),
        term("SPm", system="Ser/Plas", method="Enzymatic"), term("U", system="Urine", time="24H"),
    ])
    edges = lf.umbrella_edges(terms)
    pairs = set(zip(edges["umbrella"], edges["member"], strict=True))
    assert {("SP", "S"), ("SPB", "S"), ("X", "S"), ("SPB", "B"), ("SP", "SPm")} <= pairs
    assert ("X", "U") not in pairs and ("S", "SP") not in pairs  # 24H vs Pt; narrower
    direct = lf.direct_umbrellas(edges)
    dpairs = set(zip(direct["umbrella"], direct["member"], strict=True))
    assert ("SP", "S") in dpairs and ("X", "S") not in dpairs and ("SPB", "S") not in dpairs
    assert ("SPB", "SP") in dpairs and ("X", "SPB") in dpairs
    assert lf.roots_of(edges)["S"] == {"X"}


def test_component_tree_skips_class_headings_and_unplaced_codes():
    h = pd.DataFrame({
        "CODE": ["LPcls", "LPca", "LPcai", "LPcas", "LPcais", "C-1", "C-2", "N-1"],
        "PATH_TO_ROOT": ["LProot", "LProot.LPcls", "LProot.LPcls.LPca", "LProot.LPcls.LPca",
                         "LProot.LPcls.LPca.LPcai", "LProot.LPcls.LPca.LPcas",
                         "LProot.LPcls.LPca.LPcai.LPcais", "LProot.LPcls"],
        "IMMEDIATE_PARENT": ["LProot", "LPcls", "LPca", "LPca", "LPcai", "LPcas", "LPcais",
                             "LPcls"],
        "CODE_TEXT": ["Chemistry", "Calcium", "Calcium.ionized", "Calcium | Ser/Plas | Chem",
                      "Calcium.ionized | Ser/Plas | Chem", "c1", "c2", "n1"],
    })
    comp_of, above = lf.component_tree(h)
    assert comp_of == {"C-1": "LPca", "C-2": "LPcai"}  # N-1 is not placed
    assert above["LPcai"] == ["LPca"] and above["LPca"] == []  # "Chemistry" is no component
