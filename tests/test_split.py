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


def test_ablation_by_split_reports_each_part_per_candidate_table(tmp_path):
    items = pd.DataFrame({"itemid": [11, 12, 13, 14], "fluid": "Blood", "category": "Chemistry"})
    data_dir = _write_data_dir(tmp_path, items, ["A", "G", "ZZ", None])
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"dev": [11, 13], "test": [12]}))
    results = tmp_path / "results"
    results.mkdir()
    # query 0 hits at 1, query 1 hits at 3, query 2 never (5 deep), query 3 unscorable
    pd.DataFrame([
        (0, 1, "A"), (0, 2, "B"), (1, 1, "X"), (1, 2, "Y"), (1, 3, "G"),
        *((2, r, c) for r, c in enumerate("MNOQR", start=1)), (3, 1, "P"),
    ], columns=["query_idx", "rank", "loinc"]).to_parquet(
        results / "candidates_demo.parquet", index=False
    )
    (results / "metrics_demo.json").write_text(json.dumps({"stage": "rerank", "model": "ce"}))
    (results / "candidates_other.parquet").write_bytes(
        (results / "candidates_demo.parquet").read_bytes()
    )  # no metrics file: stage falls back to the run name

    result = CliRunner().invoke(cli.main, [
        "ablation-by-split", "--results-dir", str(results), "--data-dir", str(data_dir),
        "--split", str(split_path),
    ])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(results / "ablation_by_split.tsv", sep="\t")
    assert list(table.columns) == cli.ABLATION_BY_SPLIT_COLUMNS
    assert table["run"].tolist() == ["demo"] * 3 + ["other"] * 3  # rerank sorts before unknown
    assert table["part"].tolist() == ["all", "dev", "test"] * 2
    demo = table[table["run"].eq("demo")].set_index("part")
    assert demo["stage"].tolist() == ["rerank"] * 3 and demo["model"].tolist() == ["ce"] * 3
    assert demo["n_scorable"].tolist() == [3, 2, 1]
    assert demo["recall@1"].tolist() == pytest.approx([1 / 3, 1 / 2, 0.0])
    assert demo["recall@5"].tolist() == pytest.approx([2 / 3, 1 / 2, 1.0])
    assert demo["recall@20"].isna().all()  # the table is only 5 deep
    assert table.loc[table["run"].eq("other"), "stage"].eq("other").all()


def test_ablation_by_split_errors_without_candidate_tables(tmp_path):
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"dev": [], "test": []}))
    result = CliRunner().invoke(cli.main, [
        "ablation-by-split", "--results-dir", str(tmp_path), "--split", str(split_path),
    ])
    assert result.exit_code != 0 and "no candidates_*.parquet" in result.output
