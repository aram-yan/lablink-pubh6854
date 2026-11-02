from lablink.normalize import build_query, normalize_label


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
        "carbon dioxide partial pressure | blood | blood gas"
    )
    assert build_query("Glucose", None, None) == "glucose"


def test_build_query_skips_nan_parts():
    # d_labitems has items with a missing label; the query must not become "nan"
    assert build_query(float("nan"), "Blood", float("nan")) == "blood"
