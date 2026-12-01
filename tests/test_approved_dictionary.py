"""Tests for applying the reviewed dictionary: query terms, guards, specimen defaults."""
from __future__ import annotations

import pandas as pd

from lablink import approved_dictionary as ad
from lablink import learned_rerank as lr
from lablink import normalize
from lablink import result_type as rt


def _folder(tmp_path):
    rows = [  # kind, term, meaning, other, extra, decision
        ("abbreviation", "polys", "neutrophils", "", "", "edit"),
        ("abbreviation", "cea", "carcinoembryonic antigen", "", "", "accept"),
        ("spelling", "hemogloblin", "hemoglobin", "", "", "accept"),
        ("synonym", "growth hormone", "somatotropin", "", "", "accept"),
        ("not a synonym", "chloride", "", "vinyl chloride", "vinyl", "different"),
        ("narrower analyte", "creatinine", "", "creatinine.plr fld", "plr fld", "narrower"),
        ("synonym", "lithium", "", "lithium.plasma", "plasma", "same"),
        ("specimen default", "bilirubin", "blood", "", "", "blood"),
        ("specimen default", "ketones", "not blood", "Urine", "", "not blood"),
        ("result-type cue", "#", "", "", "", "accept"),
    ]
    pd.DataFrame(rows, columns=["kind", "term", "meaning", "other", "extra", "decision"]) \
        .to_csv(tmp_path / "approved.tsv", sep="\t", index=False)
    pd.DataFrame({"token": ["#", "index", "polys"],
                  "kind": ["result-type cue", "result-type cue", "abbreviation"]}) \
        .to_csv(tmp_path / "abbreviations.tsv", sep="\t", index=False)
    return ad.load(tmp_path)


def test_load_sorts_the_approved_entries(tmp_path):
    d = _folder(tmp_path)
    assert d.terms == {"polys": "neutrophils", "cea": "carcinoembryonic antigen",
                       "hemogloblin": "hemoglobin", "growth hormone": "somatotropin"}
    assert d.guards[("chloride", "vinyl chloride")] == ("different", ("vinyl",))
    assert d.guards[("lithium", "lithium.plasma")][0] == "same"
    assert d.specimens["ketones"] == ("not blood", ("Urine",))
    assert d.rejected_cues == {"index"}


def test_terms_rewrite_the_label(tmp_path):
    terms = _folder(tmp_path).terms
    assert ad.normalize_label("Polys, Ascites", terms) == "neutrophils ascites"
    assert ad.normalize_label("Growth Hormone", terms) == "somatotropin"
    # the meaning's words the label just said are not repeated
    assert ad.normalize_label("Carcinoembryonic Antigen (CEA)", terms) == \
        "carcinoembryonic antigen"
    assert ad.terms_in("Hemogloblin A, Polys", terms) == {"hemogloblin", "polys"}
    for label, fluid, cat in (("Hgb, Blood (POC)", "Blood", "Hematology"), ("pO2", None, None)):
        assert ad.build_query(label, fluid, cat, {}) == normalize.build_query(label, fluid, cat)


def _cands(codes):
    return pd.DataFrame({"query_idx": 0, "rank": range(1, len(codes) + 1), "loinc": codes})


def test_guards_flag_and_demote_without_promoting(tmp_path):
    d = _folder(tmp_path)
    core = {"V": "vinyl chloride", "C": "chloride", "P": "creatinine.plr fld",
            "S": "creatinine", "X": "sodium"}
    assert ad.guard_flags("Chloride", ["V", "C"], core, d.guards) == ["different", ""]
    assert ad.guard_flags("Vinyl chloride", ["V", "C"], core, d.guards) == ["", ""]
    assert ad.guard_flags("Chloride", ["V", "X"], core, d.guards) == ["", ""]  # no base listed
    out = ad.apply_guards(_cands(["V", "C", "X"]), {0: "Chloride"}, core, d.guards)
    assert out["loinc"].tolist() == ["C", "X", "V"]
    rel = ("different", "narrower", "broader")
    out = ad.apply_guards(_cands(["P", "X", "S"]), {0: "Creatinine"}, core, d.guards,
                          relations=rel)
    assert out["loinc"].tolist() == ["X", "S", "P"]  # below its base analyte
    out = ad.apply_guards(_cands(["S", "X", "P"]), {0: "Creatinine"}, core, d.guards,
                          relations=rel)
    assert out["loinc"].tolist() == ["S", "X", "P"]  # already below: never moved up


def test_reviewed_specimen_defaults_replace_the_usage_ones(tmp_path):
    d = _folder(tmp_path)
    usage = {"bilirubin": ("split", ("Urine",)), "ketones": ("not blood", ("Urine", "Stool"))}
    out = ad.specimen_defaults(usage, d.specimens)
    assert "bilirubin" not in out  # reviewed as blood: no exception
    assert out["ketones"] == ("not blood", ("Urine",))


def test_rejected_cue_words_are_skipped():
    assert rt.label_cues("CK-MB Index")[0]
    assert rt.label_cues("CK-MB Index", drop={"index"}) == (set(), set())


def test_reranker_gets_guard_features(tmp_path):
    d = _folder(tmp_path)
    table = pd.DataFrame({
        "LOINC_NUM": ["V", "C"], "analyte_core": ["vinyl chloride", "chloride"],
        "COMPONENT": ["Vinyl chloride", "Chloride"], "SYSTEM": ["Ser/Plas"] * 2,
        "PROPERTY": ["MCnc", "SCnc"], "SCALE_TYP": ["Qn"] * 2, "METHOD_TYP": ["", ""],
        "concept_key": ["v", "c"], "common_test_rank": [900.0, 20.0],
    }).set_index("LOINC_NUM")
    cands = _cands(["V", "C"]).assign(score=[2.0, 1.0], retrieval_rank=[1, 2],
                                      retrieval_score=[0.9, 0.8])
    groups = pd.Series({0: "Blood|Chemistry"})
    f = lr.build_features(cands, {0: "Chloride"}, groups, table, {}, guards=d.guards,
                          terms=d.terms)
    assert f.set_index("loinc").loc["V", "guard_different"] == 1.0
    assert f.set_index("loinc").loc["C", lr.GUARD_FEATURES].sum() == 0
    assert "guard_different" not in lr.build_features(cands, {0: "Chloride"}, groups, table,
                                                      {}).columns


def test_held_out_terms_come_only_from_other_folds():
    terms = {"monos": "monocytes", "hgb": "hemoglobin", "plt": "platelets"}
    labels = {1: "Monos", 2: "Monos #", 3: "Hgb", 4: "Plt"}
    fold_of = {1: 0, 2: 0, 3: 1}  # item 4 has no gold code, so no fold
    held = ad.held_out_terms(labels, terms, fold_of)
    assert held[1] == {"hgb": "hemoglobin", "plt": "platelets"}  # item 2 shares its fold
    assert held[3] == {"monos": "monocytes", "plt": "platelets"}
    assert held[4] == {"monos": "monocytes", "hgb": "hemoglobin"}  # any other item's terms
