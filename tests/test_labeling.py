"""Offline tests for the labelling queue and `lablink export-queue`."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli
from lablink.evaluate import ERROR_REPORT_COLUMNS
from lablink.labeling import build_queue, calibration_sample


def _errors():
    # two retrieval misses, deliberately not in itemid order
    return pd.DataFrame([
        (2, 30, "Zeta", "Urine", "Chemistry", "zeta | urine", "ZZ", "Zeta gold", False,
         float("nan"), "M", "M long name"),
        (1, 20, "Gamma", "Blood", "Hematology", "gamma | blood", "G", "G long name", True,
         7.0, "X", "X long name"),
    ], columns=ERROR_REPORT_COLUMNS)


def _reranked():
    rows = [(0, 1, "A", 3.0)]  # query 0 was a hit, not in the queue
    rows += [(1, r, c, 3.0 - r / 10) for r, c in enumerate("YGXBNP", start=1)]
    rows += [(2, r, c, 1.0 - r / 10) for r, c in enumerate("MN", start=1)]
    return pd.DataFrame(rows, columns=["query_idx", "rank", "loinc", "score"])


def _catalog():
    codes = list("ABGMNPXY")
    return pd.DataFrame({"loinc": codes, "LONG_COMMON_NAME": [f"{c} long name" for c in codes]})


def test_build_queue_records_sorted_with_rerank_fields():
    queue = build_queue(_errors(), _reranked(), _catalog(), top=5)
    assert [r["itemid"] for r in queue] == [20, 30]
    gamma, zeta = queue
    assert gamma["gold_rank_retrieval"] == 7 and gamma["gold_rank_rerank"] == 2
    assert gamma["top1_retrieval"] == "X" and gamma["top1_retrieval_name"] == "X long name"
    assert gamma["top1_rerank"] == "Y" and gamma["top1_rerank_name"] == "Y long name"
    assert [c["code"] for c in gamma["candidates_rerank"]] == list("YGXBN")  # top 5 only
    assert gamma["candidates_rerank"][0] == {"code": "Y", "name": "Y long name", "score": 2.9}
    # gold never retrieved: both ranks are null, not NaN, and the record is valid JSON
    assert zeta["gold_rank_retrieval"] is None and zeta["gold_rank_rerank"] is None
    assert zeta["gold_in_catalog"] is False and len(zeta["candidates_rerank"]) == 2
    assert json.loads(json.dumps(queue, allow_nan=False)) == queue


def _many(n_blood=40, n_urine=8, n_csf=2):
    rows = []
    for fluid, n in [("Blood", n_blood), ("Urine", n_urine), ("CSF", n_csf)]:
        rows += [{"itemid": 1000 + len(rows) + i, "fluid": fluid, "gold_in_catalog": i % 4 != 0}
                 for i in range(n)]
    return pd.DataFrame(rows)


def test_calibration_sample_is_reproducible_and_covers_every_stratum():
    df = _many()
    ids = calibration_sample(df, n=12, seed=6854)
    assert ids == sorted(ids) and len(set(ids)) == 12
    assert ids == calibration_sample(df.sample(frac=1, random_state=1), n=12, seed=6854)
    assert ids != calibration_sample(df, n=12, seed=1)
    picked = df[df["itemid"].isin(ids)]
    strata = set(map(tuple, df[["fluid", "gold_in_catalog"]].drop_duplicates().to_numpy()))
    assert set(map(tuple, picked[["fluid", "gold_in_catalog"]].to_numpy())) == strata
    # the biggest stratum gets the most items
    assert picked.groupby(["fluid", "gold_in_catalog"]).size().idxmax() == ("Blood", True)


def test_calibration_sample_rejects_impossible_sizes():
    with pytest.raises(ValueError, match="strata"):
        calibration_sample(_many(), n=3)
    with pytest.raises(ValueError, match="larger"):
        calibration_sample(_many(), n=51)


def test_export_queue_command_writes_queue_and_calibration(tmp_path):
    errors_path = tmp_path / "errors_retrieval.tsv"
    _errors().to_csv(errors_path, sep="\t", index=False)
    cands_path = tmp_path / "candidates_rerank.parquet"
    _reranked().to_parquet(cands_path, index=False)
    cat_path = tmp_path / "catalog.parquet"
    _catalog().to_parquet(cat_path, index=False)
    out = tmp_path / "results" / "labeling_queue.json"
    cal = tmp_path / "tools" / "calibration_ids.json"

    result = CliRunner().invoke(cli.main, [
        "export-queue", "--errors", str(errors_path), "--candidates", str(cands_path),
        "--catalog", str(cat_path), "--out", str(out), "--calibration-out", str(cal),
        "--n-calibration", "2",
    ])
    assert result.exit_code == 0, result.output
    queue = json.loads(out.read_text(encoding="utf-8"))
    assert queue["n_items"] == 2 and queue["top"] == 5
    assert [r["itemid"] for r in queue["items"]] == [20, 30]
    calibration = json.loads(cal.read_text())
    assert calibration["itemids"] == [20, 30] and calibration["seed"] == 6854
    assert calibration["strata"] == ["fluid", "gold_in_catalog"]
