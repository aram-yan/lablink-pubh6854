"""Offline tests for BM25 retrieval, reciprocal rank fusion and `lablink hybrid`.

Every catalog here is a handful of made-up rows, so expected ranks can be
worked out by hand and nothing is downloaded.
"""
from __future__ import annotations

import json
import math

import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli
from lablink.lexical import MODEL_NAME, BM25Index, reciprocal_rank_fusion, tokenize
from lablink.retrieve import CANDIDATE_COLUMNS


def _catalog():
    return pd.DataFrame({
        "loinc": ["1-1", "2-2", "3-3", "4-4", "5-5"],
        "catalog_text": [
            "Tidal setting | Ventilator",
            "Volume of Urine | Volume | Urine",
            "Volume of Stool | Volume | Stool",
            "Volume of Serum | Volume | Ser",
            "Potassium in Serum | Potassium | Ser",
        ],
    })


def _table(rows):
    return pd.DataFrame(rows, columns=CANDIDATE_COLUMNS)


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Hemoglobin A1c/Total | Bld") == ["hemoglobin", "a1c", "total", "bld"]
    assert tokenize(" | ") == []


def test_rare_word_outranks_common_word():
    # "volume" occurs twice in row 2-2 and in 3 of the 5 rows; "tidal" occurs once, in 1 row
    out = BM25Index(_catalog()).search(["tidal volume"], k=2)
    assert out["loinc"].tolist()[0] == "1-1"


def test_score_matches_hand_computation():
    catalog = pd.DataFrame({"loinc": ["a", "b"], "catalog_text": ["alpha beta", "alpha"]})
    scores = BM25Index(catalog, k1=1.5, b=0.75).scores("beta")
    # N=2, df=1, row length 2, mean length 1.5
    idf = math.log(1 + 1.5 / 1.5)
    expected = idf * 1 * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
    assert scores.tolist() == pytest.approx([expected, 0.0])


def test_search_has_candidate_schema_and_respects_k():
    out = BM25Index(_catalog()).search(["volume serum", "potassium"], k=2)
    assert list(out.columns) == CANDIDATE_COLUMNS
    assert out[out["query_idx"].eq(0)]["rank"].tolist() == [1, 2]
    assert out.groupby("query_idx").size().max() == 2
    assert out.loc[out["query_idx"].eq(1), "loinc"].tolist() == ["5-5"]  # only one row matches


def test_query_sharing_no_word_returns_no_rows_for_it():
    out = BM25Index(_catalog()).search(["zzz", "tidal"], k=5)
    assert out["query_idx"].tolist() == [1]
    empty = BM25Index(_catalog()).search(["zzz"], k=5)
    assert list(empty.columns) == CANDIDATE_COLUMNS and empty.empty


def test_repeated_query_word_counts_once():
    index = BM25Index(_catalog())
    assert index.scores("tidal tidal").tolist() == index.scores("tidal").tolist()


def test_ties_keep_catalog_order():
    catalog = pd.DataFrame({"loinc": ["b", "a"], "catalog_text": ["same text", "same text"]})
    assert BM25Index(catalog).search(["same"], k=2)["loinc"].tolist() == ["b", "a"]


def test_blank_catalog_text_is_tolerated():
    catalog = pd.DataFrame({"loinc": ["a", "b"], "catalog_text": [None, "tidal"]})
    assert BM25Index(catalog).search(["tidal"], k=2)["loinc"].tolist() == ["b"]


def test_index_rejects_bad_catalog_and_bad_k():
    with pytest.raises(ValueError, match="catalog_text"):
        BM25Index(pd.DataFrame({"loinc": ["a"]}))
    with pytest.raises(ValueError, match="empty"):
        BM25Index(pd.DataFrame({"loinc": [], "catalog_text": []}))
    with pytest.raises(ValueError, match="k must be"):
        BM25Index(_catalog()).search(["tidal"], k=0)


def test_fusion_sums_reciprocal_ranks():
    dense = _table([(0, 1, "A", 0.9), (0, 2, "B", 0.8)])
    lexical = _table([(0, 1, "B", 9.0), (0, 2, "C", 5.0)])
    out = reciprocal_rank_fusion(dense, lexical, k=10, c=60)
    assert list(out.columns) == CANDIDATE_COLUMNS
    assert out["loinc"].tolist() == ["B", "A", "C"]
    assert out["rank"].tolist() == [1, 2, 3]
    assert out["score"].tolist() == pytest.approx([1 / 62 + 1 / 61, 1 / 61, 1 / 62])


def test_fusion_tie_goes_to_the_dense_list():
    # both score 1/61; "A" would win on code order, so this pins the dense preference
    out = reciprocal_rank_fusion(
        _table([(0, 1, "Z", 0.9)]), _table([(0, 1, "A", 9.0)]), k=2, c=60
    )
    assert out["loinc"].tolist() == ["Z", "A"]


def test_fusion_mirrored_ranks_tie_breaks_on_dense_rank():
    dense = _table([(0, 3, "Z", 0.9), (0, 4, "A", 0.8)])
    lexical = _table([(0, 3, "A", 9.0), (0, 4, "Z", 5.0)])
    assert reciprocal_rank_fusion(dense, lexical, k=2, c=60)["loinc"].tolist() == ["Z", "A"]


def test_fusion_cuts_each_query_to_k_and_invents_nothing():
    dense = _table([(0, 1, "A", 0.9), (0, 2, "B", 0.8), (1, 1, "C", 0.7), (1, 2, "D", 0.6)])
    lexical = _table([(0, 1, "E", 9.0), (0, 2, "F", 8.0), (1, 1, "G", 7.0)])
    out = reciprocal_rank_fusion(dense, lexical, k=3)
    assert out.groupby("query_idx").size().tolist() == [3, 3]
    assert set(out["loinc"]) <= set(dense["loinc"]) | set(lexical["loinc"])


def test_fusion_keeps_dense_order_when_lexical_has_nothing():
    dense = _table([(0, 1, "A", 0.9), (0, 2, "B", 0.8), (1, 1, "C", 0.7)])
    out = reciprocal_rank_fusion(dense, BM25Index(_catalog()).search(["zzz"], k=5), k=5)
    assert out["loinc"].tolist() == ["A", "B", "C"]
    assert out["rank"].tolist() == [1, 2, 1]
    assert out["query_idx"].dtype.kind == "i" and out["rank"].dtype.kind == "i"


def test_fusion_leaves_inputs_unchanged():
    dense = _table([(0, 1, "A", 0.9)])
    lexical = _table([(0, 1, "B", 9.0)])
    before = dense.copy(), lexical.copy()
    reciprocal_rank_fusion(dense, lexical)
    pd.testing.assert_frame_equal(dense, before[0])
    pd.testing.assert_frame_equal(lexical, before[1])


def test_fusion_rejects_bad_input():
    good = _table([(0, 1, "A", 0.9)])
    with pytest.raises(ValueError, match="lexical candidates lack"):
        reciprocal_rank_fusion(good, good.drop(columns="rank"))
    with pytest.raises(ValueError, match="dense candidates repeat"):
        reciprocal_rank_fusion(_table([(0, 1, "A", 0.9), (0, 2, "A", 0.8)]), good)
    with pytest.raises(ValueError, match="k must be"):
        reciprocal_rank_fusion(good, good, k=0)


def _hybrid_inputs(tmp_path, monkeypatch, n_queries=2):
    """Catalog and dense candidates on disk; the MIMIC loader replaced by two queries."""
    queries = ["tidal volume | ventilator", "potassium | serum"][:n_queries]
    gold = pd.Series(["2-2", None], index=pd.RangeIndex(2, name="query_idx"), dtype=object)
    monkeypatch.setattr(
        cli, "_load_items_and_queries", lambda data_dir: (None, None, gold[:n_queries], queries)
    )
    catalog_path = tmp_path / "catalog.parquet"
    _catalog().to_parquet(catalog_path, index=False)
    dense_path = tmp_path / "dense.parquet"
    _table([(0, 1, "3-3", 0.9), (0, 2, "2-2", 0.8), (1, 1, "5-5", 0.7)]).to_parquet(
        dense_path, index=False
    )
    return [
        "hybrid", "--candidates", str(dense_path), "--catalog", str(catalog_path),
        "--data-dir", str(tmp_path / "unused"), "--out", str(tmp_path / "out.parquet"),
        "--metrics", str(tmp_path / "metrics.json"), "-k", "3",
    ], dense_path


def test_hybrid_command_writes_candidates_and_metrics(tmp_path, monkeypatch):
    args, dense_path = _hybrid_inputs(tmp_path, monkeypatch)
    dense_bytes = dense_path.read_bytes()

    result = CliRunner().invoke(cli.main, args)

    assert result.exit_code == 0, result.output
    out = pd.read_parquet(tmp_path / "out.parquet")
    assert list(out.columns) == CANDIDATE_COLUMNS
    assert out["rank"].max() == 3
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["stage"] == "hybrid"
    assert metrics["model"] == MODEL_NAME
    assert (metrics["k"], metrics["n_queries"], metrics["n_scorable"]) == (3, 2, 1)
    # 3-3: 1/61 + 1/63, 2-2: 1/62 + 1/62, 1-1 (lexical only): 1/61
    assert out.loc[out["query_idx"].eq(0), "loinc"].tolist() == ["3-3", "2-2", "1-1"]
    assert (metrics["recall_at_1"], metrics["recall_at_3"]) == (0.0, 1.0)
    assert dense_path.read_bytes() == dense_bytes  # the input table is only read


def test_hybrid_command_rejects_dense_table_from_other_queries(tmp_path, monkeypatch):
    args, _ = _hybrid_inputs(tmp_path, monkeypatch, n_queries=1)
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code != 0 and "query_idx" in result.output
    assert not (tmp_path / "out.parquet").exists()


def test_ablation_places_hybrid_between_retrieval_and_rerank(tmp_path):
    for run, stage in (("rerank", "rerank"), ("hybrid", "hybrid"), ("retrieval", "retrieval")):
        (tmp_path / f"metrics_{run}.json").write_text(json.dumps(
            {"stage": stage, "model": "m", "k": 50, "n_scorable": 3, "recall_at_1": 0.5}
        ))
    result = CliRunner().invoke(cli.main, ["ablation", "--results-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    table = pd.read_csv(tmp_path / "ablation.tsv", sep="\t")
    assert table["run"].tolist() == ["retrieval", "hybrid", "rerank"]
