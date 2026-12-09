"""Tests for the label-dictionary proposals (offline, synthetic LOINC rows)."""
from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from lablink import lab_dictionary as ld


def test_tokens_split_hash_and_keep_percent():
    assert ld.tokens("Polys#, CD16/56%") == ["polys", "#", "cd16", "56%"]


def _loinc():
    return pd.DataFrame({
        "LOINC_NUM": ["1", "2", "3", "4", "5"],
        "LONG_COMMON_NAME": ["Hemoglobin [Mass/volume] in Blood", "Hemoglobin A1c in Blood",
                             "Urate [Mass/volume] in Serum", "Factor VII gene mutation",
                             "Lutropin [Units/volume] in Serum"],
        "COMPONENT": ["Hemoglobin", "Hemoglobin A1c", "Urate", "F7 gene", "Lutropin"],
        "RELATEDNAMES2": ["Hb; Hgb; Haemoglobin", "HbA1c; Glycohemoglobin", "Uric acid; UA",
                          "Factor VII; F7", "Luteinizing hormone; LH"],
        "SHORTNAME": ["Hgb Bld-mCnc", "HbA1c Bld", "Urate SerPl-mCnc", "F7 gene", "LH SerPl"],
    })


def test_abbreviation_spelling_cue_and_override():
    loinc = _loinc()
    core = dict(zip(loinc["LOINC_NUM"], loinc["COMPONENT"], strict=True))
    vocab = ld.name_vocabulary(loinc) + Counter({"hemoglobin": 5})
    index = ld.synonym_index(loinc, core)
    labels = ["Hgb", "Hemogloblin", "Polys#", "CD 1a", "LH", "Absolute Hgb", "Ascites"]
    out = ld.propose_abbreviations(labels, vocab, index, existing={}, min_codes=1)
    got = out.set_index("token")
    assert got.at["hgb", "proposal"] == "hemoglobin"
    assert got.at["hgb", "source"].startswith("LOINC")
    assert got.at["hemogloblin", "kind"] == "spelling"
    assert got.at["polys", "source"] == "clinical knowledge (Claude)"
    assert got.at["#", "kind"] == "result-type cue" and got.at["absolute", "kind"] == \
        "result-type cue"
    assert got.at["ascites", "kind"] == "specimen word"
    assert got.at["cd", "proposal"].startswith("cells cd")  # override
    assert got.at["lh", "proposal"] == "lutropin"
    assert "1a" not in got.index or got.at["1a", "kind"] != "abbreviation"


def test_synonyms_skip_gene_tests_and_add_clinical_phrases():
    loinc = _loinc()
    core = dict(zip(loinc["LOINC_NUM"], loinc["COMPONENT"], strict=True))
    index = ld.synonym_index(loinc, core)
    labels = ["Luteinizing Hormone", "Factor VII", "Uric Acid, Urine"]
    clinical = {"uric acid": "urate", "factor vii": "coagulation factor vii"}
    syn = ld.propose_synonyms(labels, Counter(), index, clinical=clinical)
    got = syn.set_index("phrase")
    assert got.at["luteinizing hormone", "proposal"] == "lutropin"
    assert got.at["uric acid", "proposal"] == "urate"  # LOINC evidence present here too
    assert got.at["factor vii", "source"] == "clinical knowledge (Claude)"  # not the gene


def test_guards_need_extra_analyte_words_the_label_does_not_say():
    assert ld.extra_words("Hemoglobin", "Hemoglobin A1c") == ("a1c",)
    assert ld.extra_words("Cholesterol", "Cholesterol.total") is None  # "total" is no analyte
    assert ld.extra_words("Hemoglobin A1c", "Hemoglobin") is None
    core = {"G1": "Hemoglobin", "A1": "Hemoglobin A1c", "S1": "Hepatitis B virus surface",
            "S2": "Hepatitis B virus surface Ab"}
    dev = pd.DataFrame({"query_idx": [0, 1, 2], "label": ["Hemoglobin", "HbA1c a1c", "Anti-HBs"],
                        "gold": ["G1", "A1", "S1"]})
    lists = {0: ["A1", "G1"], 1: ["G1", "A1"], 2: ["S2", "S1"]}
    guards = ld.propose_guards(dev, lists, core, {"retrieval": {0: "A1", 1: "G1", 2: "S2"}})
    assert guards[["base", "not", "extra"]].values.tolist() == [
        ["hemoglobin", "hemoglobin a1c", "a1c"]]  # "Anti-HBs" says ab: no guard
    assert guards.at[0, "picked_by_retrieval"] == 1 and guards.at[0, "priority"] == "picked"


def test_gene_tests_are_not_evidence_for_an_abbreviation():
    loinc = _loinc()
    loinc.loc[loinc["LOINC_NUM"].eq("4"), "RELATEDNAMES2"] = "Factor VII; F7; PEP"
    core = dict(zip(loinc["LOINC_NUM"], loinc["COMPONENT"], strict=True))
    index = ld.synonym_index(loinc, core)
    out = ld.propose_abbreviations(["PEP"], ld.name_vocabulary(loinc), index, existing={},
                                   min_codes=1).set_index("token")
    # LOINC's only evidence is a gene test: Claude's reading (protein electrophoresis) is used
    assert out.at["pep", "proposal"] == "protein electrophoresis"
    assert out.at["pep", "source"] == "clinical knowledge (Claude)"


@pytest.mark.parametrize("base, other, relation", [
    ("creatinine", "creatinine.plr fld", "narrower"),
    ("lymphocytes", "lymphocytes.variant", "narrower"),
    ("cells.cd19", "cells.cd19+cd34+", "narrower"),
    ("cells.cd56", "cells.cd3-cd56+", "narrower"),
    ("cells.cd16+cd56+", "cells.cd3-cd16+cd56+", "narrower"),
    ("cells.cd11c", "cells.cd11c-cd20+", "different"),
    ("creatinine", "creatinine dial fld", "narrower"),
    ("hemoglobin", "hemoglobin a1c", "different"),
    ("influenza virus a", "influenza virus a & b", "broader"),
    ("lactate", "lactate & pyruvate panel", "broader"),
    ("monocytes", "monocytes+macrophages", "broader"),
    ("chloride", "vinyl chloride", "different"),
    ("terminal transferase", "cells.terminal transferase", "same"),
])
def test_suggest_relation(base, other, relation):
    assert ld.suggest_relation(base, other)[0] == relation


def test_suggest_relation_uses_the_component_tree():
    tree = {("hemoglobin", "hemoglobin a1c")}
    assert ld.suggest_relation("hemoglobin", "hemoglobin a1c")[0] == "different"
    assert ld.suggest_relation("hemoglobin", "hemoglobin a1c",
                               lambda a, b: (a, b) in tree)[0] == "narrower"
