"""Tests for the error-analysis helpers and the `lablink errors` command (offline)."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli, data
from lablink.evaluate import ERROR_REPORT_COLUMNS, error_report, gold_rank, recall_ceiling


def _cands():
    rows = [
        (0, 1, "A", 0.9), (0, 2, "B", 0.8),
        (1, 1, "X", 0.9), (1, 2, "Y", 0.8), (1, 3, "G", 0.7),
        (2, 1, "M", 0.5), (2, 2, "N", 0.4),
        (3, 1, "P", 0.5),
    ]
    return pd.DataFrame(rows, columns=["query_idx", "rank", "loinc", "score"])


def _gold():
    # 0 hit at 1, 1 hit at 3, 2 gold never retrieved, 3 unscorable
    return pd.Series({0: "A", 1: "G", 2: "ZZ", 3: None})


def test_gold_rank_is_rank_or_nan_for_scorable_only():
    r = gold_rank(_cands(), _gold())
    assert r.index.tolist() == [0, 1, 2]
    assert r[0] == 1.0 and r[1] == 3.0 and pd.isna(r[2])


def test_recall_ceiling_counts_and_breakdown():
    loinc = pd.DataFrame({"LOINC_NUM": ["ZZ"], "STATUS": ["DEPRECATED"], "CLASSTYPE": ["1"]})
    c = recall_ceiling(_gold(), pd.Series(["A", "G", "M"]), loinc)
    assert c["n_scorable"] == 3 and c["n_gold_in_catalog"] == 2 and c["n_gold_absent"] == 1
    assert c["ceiling"] == pytest.approx(2 / 3)
    assert c["absent_by_status_classtype"] == [{"status": "DEPRECATED", "classtype": "1", "n": 1}]
    assert c["n_absent_not_in_loinc_release"] == 0
    assert "absent_by_status_classtype" not in recall_ceiling(_gold(), pd.Series(["A"]))


def _items():
    return pd.DataFrame({
        "itemid": [11, 12, 13, 14],
        "label": ["Alpha", "Gamma", "Zeta", "Pi"],
        "fluid": ["Blood", "Urine", "Blood", "Blood"],
        "category": ["Chemistry"] * 4,
    })


def _gold_table():
    return pd.DataFrame({
        "itemid": [11, 12, 13, 14],
        "loinc": ["A", "G", "ZZ", None],
        "loinc_name": ["Alpha name", "Gamma name", "Zeta gold name", None],
    })


def _catalog():
    return pd.DataFrame({
        "loinc": ["A", "B", "G", "M", "N", "P", "X", "Y"],
        "LONG_COMMON_NAME": [f"{c} long name" for c in "ABGMNPXY"],
        "catalog_text": [f"{c} text" for c in "ABGMNPXY"],
    })


def test_error_report_rows_and_columns():
    queries = ["alpha | blood", "gamma | urine", "zeta | blood", "pi | blood"]
    rep = error_report(_items(), queries, _gold_table(), _cands(), _catalog(), k=2)
    assert list(rep.columns) == ERROR_REPORT_COLUMNS
    # misses at top-2: query 1 (gold at rank 3) and query 2 (gold never retrieved)
    assert rep["itemid"].tolist() == [12, 13]
    gamma, zeta = rep.iloc[0], rep.iloc[1]
    assert gamma["gold"] == "G" and gamma["gold_rank"] == 3.0 and gamma["gold_in_catalog"]
    assert gamma["gold_name"] == "G long name" and gamma["top1"] == "X"
    assert gamma["top1_name"] == "X long name" and gamma["query"] == "gamma | urine"
    assert zeta["gold"] == "ZZ" and pd.isna(zeta["gold_rank"]) and not zeta["gold_in_catalog"]
    assert zeta["gold_name"] == "Zeta gold name"  # falls back to the gold file's name


def _write_errors_inputs(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    _items().to_csv(raw / "d_labitems.csv.gz", index=False)
    g = _gold_table().rename(columns={
        "itemid": data.GOLD_ITEMID_COL, "loinc": "omop_concept_code",
        "loinc_name": "omop_concept_name",
    })
    g["label"] = _items()["label"]
    g["omop_vocabulary_id"] = "LOINC"
    g.to_csv(raw / "d_labitems_to_loinc.csv", index=False)
    cat_path = tmp_path / "catalog.parquet"
    _catalog().to_parquet(cat_path, index=False)
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    cands_path = out_dir / "candidates_demo.parquet"
    _cands().to_parquet(cands_path, index=False)
    loinc_csv = tmp_path / "Loinc.csv"
    pd.DataFrame({
        "LOINC_NUM": ["ZZ"], "COMPONENT": ["Zeta"], "PROPERTY": [""], "TIME_ASPCT": [""],
        "SYSTEM": [""], "SCALE_TYP": [""], "METHOD_TYP": [""], "CLASS": [""],
        "CLASSTYPE": ["2"], "LONG_COMMON_NAME": ["Zeta"], "SHORTNAME": [""],
        "STATUS": ["ACTIVE"], "RELATEDNAMES2": [""],
    }).to_csv(loinc_csv, index=False)
    return cat_path, cands_path, loinc_csv, out_dir


def test_errors_command_writes_tsv_and_ceiling(tmp_path):
    cat_path, cands_path, loinc_csv, out_dir = _write_errors_inputs(tmp_path)
    result = CliRunner().invoke(cli.main, [
        "errors", str(cands_path), "--data-dir", str(tmp_path / "data"),
        "--catalog", str(cat_path), "--loinc", str(loinc_csv), "-k", "2",
        "--out-dir", str(out_dir),
    ])
    assert result.exit_code == 0, result.output
    tsv = pd.read_csv(out_dir / "errors_demo.tsv", sep="\t")
    assert tsv["itemid"].tolist() == [12, 13]
    assert list(tsv.columns) == ERROR_REPORT_COLUMNS
    ceiling = json.loads((out_dir / "recall_ceiling.json").read_text())
    assert ceiling["n_scorable"] == 3 and ceiling["n_gold_absent"] == 1
    assert ceiling["absent_by_status_classtype"] == [{"status": "ACTIVE", "classtype": "2", "n": 1}]
    assert "2 of 3 scorable items missed at top-2" in result.output


def test_errors_command_stage_option_picks_candidates_file(tmp_path):
    cat_path, _, loinc_csv, out_dir = _write_errors_inputs(tmp_path)
    args = ["errors", "--data-dir", str(tmp_path / "data"), "--catalog", str(cat_path),
            "--loinc", str(loinc_csv), "-k", "2", "--out-dir", str(out_dir)]
    result = CliRunner().invoke(cli.main, [*args, "--stage", "demo"])
    assert result.exit_code == 0, result.output
    assert (out_dir / "errors_demo.tsv").exists()
    # a stage with no candidate table is a clear error, not a traceback
    missing = CliRunner().invoke(cli.main, [*args, "--stage", "rerank"])
    assert missing.exit_code != 0 and "candidates_rerank.parquet" in missing.output
    assert "lablink rerank" in missing.output


def test_rerank_movement_counts():
    from lablink.evaluate import rerank_movement

    gold = pd.Series({i: f"G{i}" for i in range(4)})
    # before: gold at 7, 1, 2, beyond the list; after: at 1, 3, 9, beyond
    before = pd.DataFrame(
        [(0, 7, "G0"), (1, 1, "G1"), (2, 2, "G2"), (3, 1, "X")],
        columns=["query_idx", "rank", "loinc"])
    after = pd.DataFrame(
        [(0, 1, "G0"), (1, 3, "G1"), (2, 9, "G2"), (3, 1, "X")],
        columns=["query_idx", "rank", "loinc"])
    m = rerank_movement(before, after, gold)
    assert m["n_scorable"] == 4 and m["retrieval_gold_rank_6_50"] == 1
    assert m["moved_6_50_to_top1"] == m["moved_6_50_to_top5"] == 1
    assert m["retrieval_top1_lost_after_rerank"] == 1
    assert m["retrieval_top5_lost_after_rerank"] == 1
    assert m["gold_beyond_50_unchanged"] == m["gold_beyond_50_after_rerank"] == 1
    assert m["top1_net_change"] == 0


def test_movement_and_confidence_commands(tmp_path):
    _, cands_path, _, out_dir = _write_errors_inputs(tmp_path)
    runner = CliRunner()
    r = runner.invoke(cli.main, [
        "movement", "--before", str(cands_path), "--after", str(cands_path),
        "--data-dir", str(tmp_path / "data"), "--out", str(out_dir / "movement.json")])
    assert r.exit_code == 0, r.output
    assert json.loads((out_dir / "movement.json").read_text())["top1_net_change"] == 0
    r = runner.invoke(cli.main, [
        "confidence", "--candidates", str(cands_path), "--data-dir", str(tmp_path / "data")])
    assert r.exit_code == 0, r.output
    conf = pd.read_csv(out_dir / "confidence_demo.tsv", sep="\t")
    assert conf["itemid"].tolist() == [11, 12, 13, 14]
    assert conf["correct"].tolist()[:3] == [True, False, False]


def test_errors_command_runs_on_a_codes_only_catalog(tmp_path):
    """reproduction/catalog_codes_Loinc_<version>.parquet has codes but no LOINC names."""
    cat_path, cands_path, _, out_dir = _write_errors_inputs(tmp_path)
    codes = tmp_path / "codes.parquet"
    pd.read_parquet(cat_path)[["loinc"]].to_parquet(codes, index=False)
    r = CliRunner().invoke(cli.main, [
        "errors", str(cands_path), "--data-dir", str(tmp_path / "data"),
        "--catalog", str(codes), "-k", "2", "--out-dir", str(out_dir)])
    assert r.exit_code == 0, r.output
    tsv = pd.read_csv(out_dir / "errors_demo.tsv", sep="\t")
    assert tsv["top1_name"].isna().all()
    assert tsv["gold_name"].tolist() == ["Gamma name", "Zeta gold name"]  # from the gold file
