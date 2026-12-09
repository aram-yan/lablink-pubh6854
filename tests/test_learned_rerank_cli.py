"""Offline end-to-end tests for `lablink learned-rerank` (synthetic items, codes and index)."""
from __future__ import annotations

import json

import pandas as pd
from click.testing import CliRunner

from lablink import cli, data

N_DEV, N_TEST = 120, 10


def _write_inputs(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    n = N_DEV + N_TEST
    ids = list(range(100, 100 + n))
    pd.DataFrame({"itemid": ids, "label": [f"Analyte {i}" for i in range(n)],
                  "fluid": "Blood", "category": "Chemistry"}) \
        .to_csv(raw / "d_labitems.csv.gz", index=False)
    pd.DataFrame({data.GOLD_ITEMID_COL: ids, "label": "x",
                  "omop_concept_code": [f"G{i}" for i in range(n)],
                  "omop_concept_name": "x", "omop_vocabulary_id": "LOINC"}) \
        .to_csv(raw / "d_labitems_to_loinc.csv", index=False)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ids[:N_DEV], "test": ids[N_DEV:]}))
    # each list: a distractor scored first by the cross-encoder, the gold second; only the
    # gold codes are LOINC common tests, which the model can learn
    rows, index = [], []
    for i in range(n):
        for r, (code, ce) in enumerate([(f"D{i}", 2.0), (f"G{i}", 1.0), (f"E{i}", 0.5)], 1):
            rows.append((i, r, code, ce, r, 1.0 / r))
            index.append({"LOINC_NUM": code, "concept_key": f"A{i} | MCnc | Pt | Qn",
                          "analyte_core": f"A{i}", "SYSTEM": "Ser/Plas", "PROPERTY": "MCnc",
                          "SCALE_TYP": "Qn", "COMPONENT": f"A{i}", "METHOD_TYP": "",
                          "common_test_rank": 10 + i if code.startswith("G") else None,
                          "n_umbrellas": 0, "n_covers": 0, "levels_above": 0,
                          "is_representative": False})
    results = tmp_path / "results"
    results.mkdir()
    cands = pd.DataFrame(rows, columns=["query_idx", "rank", "loinc", "score", "retrieval_rank",
                                        "retrieval_score"])
    cands.to_parquet(results / "candidates_rerank_hybrid.parquet", index=False)
    idx = results / "loinc_index.parquet"
    pd.DataFrame(index).to_parquet(idx, index=False)
    return tmp_path / "data", split, results, idx, cands


def _run(args):
    return CliRunner().invoke(cli.main, ["learned-rerank", *args])


def test_dev_part_is_cross_fitted_and_scored(tmp_path):
    data_dir, split, results, idx, cands = _write_inputs(tmp_path)
    res = _run(["--data-dir", str(data_dir), "--split", str(split), "--index", str(idx),
                "--out-dir", str(results), "--folds", "3"])
    assert res.exit_code == 0, res.output
    out = pd.read_parquet(results / "candidates_learned_rerank_dev.parquet")
    assert out["query_idx"].nunique() == N_DEV and out["query_idx"].max() < N_DEV
    for q, g in out.groupby("query_idx"):
        assert set(g["loinc"]) == set(cands.loc[cands["query_idx"].eq(q), "loinc"])
        assert g["rank"].tolist() == [1, 2, 3]
    m = json.loads((results / "metrics_learned_rerank_dev.json").read_text())
    assert m["stage"] == "learned_rerank" and m["part"] == "dev" and m["n_scorable"] == N_DEV
    assert m["input_recall_at_1"] == 0.0 and m["recall_at_1"] >= 0.9


def test_test_part_is_ranked_not_scored_and_the_model_saved(tmp_path):
    data_dir, split, results, idx, _ = _write_inputs(tmp_path)
    model = tmp_path / "models" / "learned_rerank.joblib"
    res = _run(["--data-dir", str(data_dir), "--split", str(split), "--index", str(idx),
                "--out-dir", str(results), "--part", "test", "--save-model", str(model)])
    assert res.exit_code == 0, res.output
    out = pd.read_parquet(results / "candidates_learned_rerank_test.parquet")
    assert sorted(out["query_idx"].unique()) == list(range(N_DEV, N_DEV + N_TEST))
    m = json.loads((results / "metrics_learned_rerank_test.json").read_text())
    assert not any(k.startswith("recall_at") for k in m) and m["trained_on"] == "all of dev"
    assert model.exists()


def test_errors_name_the_missing_input(tmp_path):
    data_dir, split, results, idx, cands = _write_inputs(tmp_path)
    res = _run(["--data-dir", str(data_dir), "--split", str(split), "--index",
                str(tmp_path / "none.parquet"), "--out-dir", str(results)])
    assert res.exit_code != 0 and "lablink loinc-index" in res.output
    cands.drop(columns=["retrieval_score"]).to_parquet(
        results / "candidates_rerank_hybrid.parquet", index=False)
    res = _run(["--data-dir", str(data_dir), "--split", str(split), "--index", str(idx),
                "--out-dir", str(results)])
    assert res.exit_code != 0 and "lablink rerank" in res.output
