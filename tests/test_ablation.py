"""Tests for `lablink ablation`: one row per results/metrics_*.json."""
from __future__ import annotations

import json

import pandas as pd
from click.testing import CliRunner

from lablink import cli


def _write(results, name, payload):
    (results / f"metrics_{name}.json").write_text(json.dumps(payload))


def test_ablation_collects_metric_files_in_pipeline_order(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    # v1 used the precision_at_* names; same definition (one gold per item)
    _write(results, "retrieval_v1", {
        "stage": "retrieval", "model": "m1", "k": 20, "n_scorable": 3,
        "precision_at_1": 0.2, "precision_at_5": 0.4, "precision_at_20": 0.6,
    })
    _write(results, "rerank", {
        "stage": "rerank", "model": "ce", "k": 50, "n_scorable": 3, "seconds": 12.5,
        "recall_at_1": 0.5, "recall_at_5": 0.7, "recall_at_20": 0.8, "recall_at_50": 0.9,
    })
    _write(results, "retrieval", {
        "stage": "retrieval", "model": "m1", "k": 50, "n_scorable": 3,
        "recall_at_1": 0.3, "recall_at_5": 0.5, "recall_at_20": 0.7, "recall_at_50": 0.9,
    })
    (results / "coverage.json").write_text("{}")  # not a metrics file, must be ignored
    out = results / "ablation.tsv"

    result = CliRunner().invoke(
        cli.main, ["ablation", "--results-dir", str(results), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    table = pd.read_csv(out, sep="\t")
    assert list(table.columns) == cli.ABLATION_COLUMNS
    assert table["run"].tolist() == ["retrieval_v1", "retrieval", "rerank"]
    assert table["stage"].tolist() == ["retrieval", "retrieval", "rerank"]
    assert table["recall@1"].tolist() == [0.2, 0.3, 0.5]
    assert pd.isna(table.loc[0, "recall@50"]) and table.loc[2, "recall@50"] == 0.9
    assert pd.isna(table.loc[0, "seconds"]) and table.loc[2, "seconds"] == 12.5
    assert "retrieval_v1" in result.output and "rerank" in result.output


def test_ablation_errors_when_no_metrics(tmp_path):
    result = CliRunner().invoke(cli.main, ["ablation", "--results-dir", str(tmp_path)])
    assert result.exit_code != 0 and "no metrics_*.json" in result.output


def test_ablation_says_which_items_an_llm_run_was_scored_on(tmp_path):
    _write(tmp_path, "rerank", {"stage": "rerank", "model": "ce", "k": 50, "n_scorable": 10,
                                "recall_at_1": 0.3})
    llm = {"stage": "adjudicate", "model": "llm", "k": 1, "recall_at_1": 0.5,
           "abstention_rate": 0.2, "precision_answered": 0.625, "part": "dev"}
    _write(tmp_path, "adjudicate_dev", llm | {"n_scorable": 7, "sample": None})
    _write(tmp_path, "adjudicate_sample3", llm | {"n_scorable": 3, "sample": 3})
    _write(tmp_path, "llm_cascade", {"stage": "llm_rank", "model": "llm", "k": 50,
                                     "n_scorable": 7, "recall_at_1": 0.6, "part": "dev"})

    result = CliRunner().invoke(cli.main, ["ablation", "--results-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(tmp_path / "ablation.tsv", sep="\t").set_index("run")
    # pipeline order: the LLM ranking sits between the reranker and the adjudicator
    assert table.index.tolist() == ["rerank", "llm_cascade", "adjudicate_dev", "adjudicate_sample3"]
    assert table["part"].tolist() == ["all", "dev", "dev", "dev"]
    assert pd.isna(table.loc["adjudicate_dev", "sample"])
    assert table.loc["adjudicate_sample3", "sample"] == 3
    assert table.loc["adjudicate_dev", "abstention_rate"] == 0.2
    assert table.loc["adjudicate_dev", "precision_answered"] == 0.625
    assert pd.isna(table.loc["rerank", "abstention_rate"])  # only the LLM stages write it
