from lablink.normalize import FLUID_TO_SPECIMEN, build_query, normalize_label, specimen_words


def test_lowercases_and_strips_punctuation():
    assert normalize_label("Free Calcium") == "free calcium"
    assert normalize_label("Hgb, Blood (POC)") == "hemoglobin blood poc"


def test_expands_single_token_abbreviations_only_as_whole_words():
    assert normalize_label("WBC Count") == "white blood cells count"
    # "alt" inside another word must not be expanded
    assert normalize_label("Alternate") == "alternate"


def test_expands_multi_word_abbreviation():
    assert normalize_label("Alk Phos") == "alkaline phosphatase"


def test_keeps_percent_sign():
    assert normalize_label("Hematocrit, %") == "hematocrit %"


def test_handles_none_and_empty():
    assert normalize_label(None) == ""
    assert normalize_label("   ") == ""
    assert normalize_label(float("nan")) == ""  # pandas reads blank labels as NaN


def test_build_query_includes_fluid_and_category():
    assert build_query("pCO2", "Blood", "Blood Gas") == (
        "carbon dioxide partial pressure | blood serum plasma | blood gas"
    )
    assert build_query("Glucose", None, None) == "glucose"


def test_build_query_skips_nan_parts():
    # d_labitems has items with a missing label; the query must not become "nan"
    assert build_query(float("nan"), "Blood", float("nan")) == "blood serum plasma"


def test_specimen_words_maps_mimic_fluids_to_loinc_terms():
    assert specimen_words("Blood") == "blood serum plasma"
    assert specimen_words("Cerebrospinal Fluid") == "cerebrospinal fluid csf"
    assert specimen_words("  URINE ") == "urine"  # case and whitespace insensitive
    assert specimen_words("Ascites") == "peritoneal fluid ascites"
    assert specimen_words("Q") == "q"  # unknown values pass through lower-cased
    assert specimen_words(None) == "" and specimen_words(float("nan")) == ""


def test_every_mimic_fluid_value_is_mapped():
    """The MIMIC-IV demo fluid vocabulary, apart from the placeholder codes Q and I."""
    seen = ["Blood", "Urine", "Other Body Fluid", "Cerebrospinal Fluid", "Joint Fluid",
            "Pleural", "Ascites", "Bone Marrow", "Stool", "Fluid"]
    assert all(f.lower() in FLUID_TO_SPECIMEN for f in seen)
