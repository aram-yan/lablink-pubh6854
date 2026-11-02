import pandas as pd
import pytest

from lablink import data

GOLD_COLS = [
    data.GOLD_ITEMID_COL, "label", "omop_concept_code", "omop_concept_name",
    "omop_vocabulary_id",
]


def _gold(rows):
    return pd.DataFrame(rows, columns=GOLD_COLS)


def test_load_gold_renames_and_filters(tmp_path):
    p = tmp_path / "gold.csv"
    _gold([
        [1, "A", "1-1", "a name", "LOINC"],
        [2, "B", None, None, "LOINC"],
        [3, "C", "9-9", "snomed thing", "SNOMED"],
    ]).to_csv(p, index=False)
    g = data.load_gold(p)
    assert list(g.columns) == ["itemid", "loinc", "loinc_name"]
    assert g["itemid"].tolist() == [1, 2]
    assert g["loinc"].tolist()[0] == "1-1" and pd.isna(g["loinc"].tolist()[1])


def test_load_gold_rejects_duplicates(tmp_path):
    p = tmp_path / "gold.csv"
    _gold([[1, "A", "1-1", "x", "LOINC"], [1, "A", "2-2", "y", "LOINC"]]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        data.load_gold(p)


def test_coverage_counts_each_bucket_once():
    items = pd.DataFrame({"itemid": [1, 2, 3], "label": list("abc"),
                          "fluid": ["Blood"] * 3, "category": ["Chemistry"] * 3})
    gold = pd.DataFrame({"itemid": [1, 2], "loinc": ["1-1", None], "loinc_name": ["n", None]})
    cov = data.coverage(items, gold)
    assert cov == {
        "n_items": 3, "n_in_gold": 2, "n_with_loinc": 1,
        "n_in_gold_without_loinc": 1, "n_absent_from_gold": 1,
    }


@pytest.mark.network
def test_live_coverage_matches_recorded_numbers(tmp_path):
    """Recorded 2026-11-01 from the live files; rerun with `pytest -m network`."""
    paths = data.fetch_all(tmp_path)
    cov = data.coverage(data.load_labitems(paths["labitems"]), data.load_gold(paths["gold"]))
    assert cov["n_items"] == 1622
    assert cov["n_with_loinc"] == 1373
    assert cov["n_absent_from_gold"] == 28
