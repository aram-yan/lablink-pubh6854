"""Offline tests for the retrieval stage.

The real sentence-transformers model needs a download, so every test here
except the `network`-marked one uses `BagOfWordsEncoder`, a deterministic
stand-in with the same `.encode()` surface. The FAISS code path is the real one.
"""
from __future__ import annotations

import functools
import json
import zlib

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from lablink import cli, data, retrieve
from lablink.retrieve import CANDIDATE_COLUMNS, Retriever

DIM = 64


class BagOfWordsEncoder:
    """Hashed bag of words: shared tokens -> higher inner product, no model needed."""

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in text.lower().replace("|", " ").split():
                out[i, zlib.crc32(tok.encode()) % DIM] += 1.0
        return out


def _catalog() -> pd.DataFrame:
    rows = [
        ("1-1", "Hemoglobin [Mass/volume] in Blood | Hemoglobin | Bld | MCnc"),
        ("2-2", "Glucose [Mass/volume] in Urine | Glucose | Urine | MCnc"),
        ("3-3", "Glucose [Mass/volume] in Blood | Glucose | Bld | MCnc"),
        ("4-4", "Potassium [Moles/volume] in Serum or Plasma | Potassium | Ser/Plas | SCnc"),
        ("5-5", "Creatinine [Mass/volume] in Urine | Creatinine | Urine | MCnc"),
    ]
    return pd.DataFrame(rows, columns=["loinc", "catalog_text"])


def _retriever() -> Retriever:
    r = Retriever(encoder=BagOfWordsEncoder())
    r.build(_catalog())
    return r


def test_search_returns_long_table_with_1_based_rank():
    out = _retriever().search(["hemoglobin blood", "glucose urine"], k=3)
    assert list(out.columns) == CANDIDATE_COLUMNS
    assert len(out) == 6
    assert out["query_idx"].tolist() == [0, 0, 0, 1, 1, 1]
    assert out["rank"].tolist() == [1, 2, 3, 1, 2, 3]
    top1 = out[out["rank"].eq(1)].set_index("query_idx")["loinc"]
    assert top1.to_dict() == {0: "1-1", 1: "2-2"}


def test_scores_are_cosine_and_sorted_best_first():
    out = _retriever().search(["glucose blood"], k=5)
    scores = out["score"].to_numpy()
    assert np.all(np.diff(scores) <= 1e-6)
    assert scores.max() <= 1.0 + 1e-6 and scores.min() >= -1.0 - 1e-6
    assert out.loc[0, "loinc"] == "3-3"


def test_k_is_clamped_to_catalog_size():
    out = _retriever().search(["potassium serum"], k=50)
    assert len(out) == 5
    assert out["rank"].tolist() == [1, 2, 3, 4, 5]
    assert out["loinc"].is_unique


def test_empty_query_list_gives_empty_table():
    out = _retriever().search([], k=3)
    assert list(out.columns) == CANDIDATE_COLUMNS and out.empty


def test_build_save_load_roundtrip(tmp_path):
    enc = BagOfWordsEncoder()
    idx = tmp_path / "idx.faiss"
    a = Retriever(encoder=enc)
    a.build(_catalog(), index_path=idx)
    assert idx.exists()
    b = Retriever(encoder=enc)
    b.load(_catalog(), idx)
    queries = ["hemoglobin blood", "creatinine urine"]
    pd.testing.assert_frame_equal(a.search(queries, k=4), b.search(queries, k=4))


def test_build_or_load_reports_what_it_did(tmp_path):
    enc = BagOfWordsEncoder()
    idx = tmp_path / "idx.faiss"
    assert retrieve.build_or_load(Retriever(encoder=enc), _catalog(), idx) == "built"
    assert retrieve.build_or_load(Retriever(encoder=enc), _catalog(), idx) == "loaded"
    assert retrieve.build_or_load(Retriever(encoder=enc), _catalog(), idx, rebuild=True) == "built"


def test_load_rejects_index_that_does_not_match_catalog(tmp_path):
    idx = tmp_path / "idx.faiss"
    Retriever(encoder=BagOfWordsEncoder()).build(_catalog(), index_path=idx)
    with pytest.raises(ValueError, match="rebuild"):
        Retriever(encoder=BagOfWordsEncoder()).load(_catalog().head(4), idx)


def test_search_before_build_raises():
    with pytest.raises(RuntimeError, match="build"):
        Retriever(encoder=BagOfWordsEncoder()).search(["x"])


def test_build_validates_catalog():
    r = Retriever(encoder=BagOfWordsEncoder())
    with pytest.raises(ValueError, match="lacks columns"):
        r.build(pd.DataFrame({"loinc": ["1-1"]}))
    with pytest.raises(ValueError, match="empty"):
        r.build(_catalog().iloc[0:0])


def test_gold_series_is_positional_and_nan_when_missing():
    items = pd.DataFrame({"itemid": [30, 10, 20], "label": list("abc"),
                          "fluid": ["Blood"] * 3, "category": ["Chemistry"] * 3})
    gold = pd.DataFrame({"itemid": [10, 20], "loinc": ["1-1", None], "loinc_name": ["n", None]})
    s = data.gold_series(items, gold)
    assert s.index.tolist() == [0, 1, 2] and s.index.name == "query_idx"
    assert pd.isna(s[0]) and s[1] == "1-1" and pd.isna(s[2])


def test_retrieve_command_end_to_end_offline(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    pd.DataFrame({
        "itemid": [1, 2, 3],
        "label": ["Hemoglobin", "Glucose", "Sodium"],
        "fluid": ["Blood", "Urine", "Blood"],
        "category": ["Hematology", "Chemistry", "Chemistry"],
    }).to_csv(raw / "d_labitems.csv.gz", index=False)
    pd.DataFrame({
        data.GOLD_ITEMID_COL: [1, 2, 3],
        "label": ["Hemoglobin", "Glucose", "Sodium"],
        "omop_concept_code": ["1-1", "2-2", None],   # item 3 has no gold code
        "omop_concept_name": ["h", "g", None],
        "omop_vocabulary_id": ["LOINC"] * 3,
    }).to_csv(raw / "d_labitems_to_loinc.csv", index=False)
    cat_path = tmp_path / "catalog.parquet"
    _catalog().to_parquet(cat_path, index=False)
    monkeypatch.setattr(
        retrieve, "Retriever", functools.partial(Retriever, encoder=BagOfWordsEncoder())
    )
    out = tmp_path / "cands.parquet"
    metrics = tmp_path / "metrics.json"
    result = CliRunner().invoke(cli.main, [
        "retrieve", "--data-dir", str(tmp_path / "data"), "--catalog", str(cat_path),
        "--index", str(tmp_path / "idx.faiss"), "--out", str(out),
        "--metrics", str(metrics), "-k", "3",
    ])
    assert result.exit_code == 0, result.output
    cands = pd.read_parquet(out)
    assert list(cands.columns) == CANDIDATE_COLUMNS and len(cands) == 9
    m = json.loads(metrics.read_text())
    assert m["n_queries"] == 3 and m["n_scorable"] == 2 and m["n_catalog"] == 5
    assert m["recall_at_1"] == pytest.approx(1.0)
    assert m["recall_at_3"] == pytest.approx(1.0)
    assert "recall_at_5" not in m  # cutoffs above k are not reported
    assert "index built" in result.output


def test_retrieve_command_explains_missing_catalog(tmp_path):
    result = CliRunner().invoke(
        cli.main, ["retrieve", "--catalog", str(tmp_path / "missing.parquet")]
    )
    assert result.exit_code != 0
    assert "lablink build-catalog" in result.output


@pytest.mark.network
def test_real_minilm_model_ranks_hemoglobin_first():
    """Downloads all-MiniLM-L6-v2 on first run; `pytest -m network`."""
    r = Retriever()
    r.build(_catalog())
    out = r.search(["hemoglobin | blood | hematology"], k=5)
    assert out.loc[0, "loinc"] == "1-1"
    assert out["score"].between(-1.0, 1.0 + 1e-6).all()
