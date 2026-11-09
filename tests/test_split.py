"""Offline tests for the dev / test split and the `lablink split` / `ablation-by-split` commands."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli, data
from lablink.split import gold_by_part, make_split, read_split, stratum_table


def _items(n_blood=40, n_urine=10, n_csf=3):
    rows = []
    for fluid, n in [("Blood", n_blood), ("Urine", n_urine), ("CSF", n_csf)]:
        rows += [{"itemid": 1000 + len(rows) + i, "fluid": fluid,
                  "category": "Chemistry" if i % 2 else "Hematology"} for i in range(n)]
    return pd.DataFrame(rows)


def test_make_split_is_fixed_and_proportional_per_stratum():
    df = _items()
    parts = make_split(df, test_fraction=0.3, seed=6854)
    assert len(parts["test"]) == round(0.3 * len(df)) == 16
    assert parts["dev"] == sorted(parts["dev"]) and parts["test"] == sorted(parts["test"])
    assert not set(parts["dev"]) & set(parts["test"])
    assert set(parts["dev"]) | set(parts["test"]) == set(df["itemid"])
    # row order does not matter, the seed does
    assert parts == make_split(df.sample(frac=1, random_state=1), test_fraction=0.3, seed=6854)
    assert parts != make_split(df, test_fraction=0.3, seed=1)
    # each fluid x category pair is held out at about 30%: Blood 20 -> 6, Urine 5 -> 1 or 2
    table = stratum_table(df, parts).set_index(["fluid", "category"])
    assert table.loc[("Blood", "Chemistry"), "test"] == 6
    assert table.loc[("Blood", "Chemistry"), "dev"] == 14
    assert table.loc[("Urine", "Chemistry"), "test"] in (1, 2)
    assert table["total"].sum() == len(df) and table["test"].sum() == 16


def test_make_split_rejects_bad_inputs():
    with pytest.raises(ValueError, match="test_fraction"):
        make_split(_items(), test_fraction=1.0)
    with pytest.raises(ValueError, match="unique"):
        make_split(pd.concat([_items(), _items()]))


def test_read_split_rejects_overlap(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"dev": [1, 2], "test": [2, 3]}))
    with pytest.raises(ValueError, match="both"):
        read_split(path)
    path.write_text(json.dumps({"dev": [1, 2], "test": [3]}))
    assert read_split(path) == {"dev": [1, 2], "test": [3]}


def test_gold_by_part_keeps_query_idx_and_drops_other_items():
    items = pd.DataFrame({"itemid": [11, 12, 13, 14]})
    gold = pd.Series(["A", "G", None, "P"], index=pd.RangeIndex(4, name="query_idx"))
    parts = gold_by_part(gold, items, {"dev": [11, 13], "test": [12]})  # 14 in neither
    assert parts["dev"].index.tolist() == [0, 2] and parts["dev"].notna().sum() == 1
    assert parts["test"].index.tolist() == [1] and parts["test"].tolist() == ["G"]


def _write_data_dir(tmp_path, items, gold_codes):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    items.assign(label=items["itemid"].astype(str)).to_csv(raw / "d_labitems.csv.gz", index=False)
    pd.DataFrame({
        data.GOLD_ITEMID_COL: items["itemid"], "label": items["itemid"].astype(str),
        "omop_vocabulary_id": "LOINC", "omop_concept_code": gold_codes,
        "omop_concept_name": gold_codes,
    }).to_csv(raw / "d_labitems_to_loinc.csv", index=False)
    return tmp_path / "data"


def test_split_command_writes_itemids_of_scorable_items_only(tmp_path):
    items = _items()
    gold_codes = [f"L{i}" for i in items["itemid"]]
    gold_codes[0] = None  # first Blood item is unscorable and must stay out of the split
    data_dir = _write_data_dir(tmp_path, items, gold_codes)
    out = tmp_path / "tools" / "split.json"

    result = CliRunner().invoke(
        cli.main, ["split", "--data-dir", str(data_dir), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(out.read_text())
    assert doc["seed"] == 6854 and doc["strata"] == ["fluid", "category"]
    assert doc["test_fraction"] == 0.3 and doc["n_scorable"] == 52
    assert doc["n_dev"] + doc["n_test"] == 52 and doc["n_test"] == round(0.3 * 52)
    assert 1000 not in doc["dev"] + doc["test"]
    assert "52 scorable items" in result.output and "Blood" in result.output
    assert not any(k.startswith("C:") for k in json.dumps(doc).split('"'))  # no local paths
