"""Stage 3: embed catalog + queries with sentence-transformers, search with FAISS.

Owner: Aram. Returns, for each lab item, the top-k candidate LOINC codes with
cosine scores. Everything downstream (rerank, adjudicate) works on these
candidates only.

Embeddings are L2-normalised before they go into an inner-product index, so
the score FAISS returns is the cosine similarity in [-1, 1].
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, CPU-viable

# Shared schema for every stage's output: one row per (query, candidate).
CANDIDATE_COLUMNS = ["query_idx", "rank", "loinc", "score"]

# Columns the catalog must carry (see catalog.build_catalog).
CATALOG_COLUMNS = ["loinc", "catalog_text"]


class Retriever:
    """Build or load a FAISS index over the catalog, then search queries.

    `encoder` is anything with an `.encode(list[str], **kw) -> ndarray`
    method. It defaults to a lazily loaded SentenceTransformer so that
    importing this module, and unit-testing it with a stand-in encoder, needs
    no model download.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, encoder=None, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._encoder = encoder
        self.index = None
        self.catalog: pd.DataFrame | None = None

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode texts to a C-contiguous float32 matrix with unit L2 norm per row."""
        import faiss

        vecs = self.encoder.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vecs = np.ascontiguousarray(np.asarray(vecs, dtype=np.float32))
        if vecs.ndim != 2 or vecs.shape[0] != len(texts):
            raise ValueError(f"encoder returned shape {vecs.shape} for {len(texts)} texts")
        faiss.normalize_L2(vecs)  # zero rows are left as is, never NaN
        return vecs

    def build(self, catalog: pd.DataFrame, index_path: Path | None = None) -> None:
        """Encode catalog_text, normalise, build an inner-product index, optionally save."""
        import faiss

        missing = set(CATALOG_COLUMNS) - set(catalog.columns)
        if missing:
            raise ValueError(f"catalog lacks columns {sorted(missing)}")
        if catalog.empty:
            raise ValueError("catalog is empty")
        self.catalog = catalog.reset_index(drop=True)
        vecs = self.embed(self.catalog["catalog_text"].fillna("").tolist())
        index = faiss.IndexFlatIP(vecs.shape[1])
        index.add(vecs)
        self.index = index
        if index_path is not None:
            index_path = Path(index_path)
            index_path.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(index_path))

    def load(self, catalog: pd.DataFrame, index_path: Path) -> None:
        """Read a saved index from disk and attach the matching catalog."""
        import faiss

        index = faiss.read_index(str(index_path))
        if index.ntotal != len(catalog):
            raise ValueError(
                f"index at {index_path} holds {index.ntotal} vectors but the catalog has "
                f"{len(catalog)} rows; rebuild the index"
            )
        self.catalog = catalog.reset_index(drop=True)
        self.index = index

    def search(self, queries: list[str], k: int = 20) -> pd.DataFrame:
        """Long table with CANDIDATE_COLUMNS; rank is 1-based, best first."""
        if self.index is None or self.catalog is None:
            raise RuntimeError("call build() or load() before search()")
        if k < 1:
            raise ValueError("k must be >= 1")
        k = min(k, self.index.ntotal)
        if len(queries) == 0:
            return pd.DataFrame(columns=CANDIDATE_COLUMNS)
        scores, idx = self.index.search(self.embed(queries), k)
        n = len(queries)
        out = pd.DataFrame(
            {
                "query_idx": np.repeat(np.arange(n), k),
                "rank": np.tile(np.arange(1, k + 1), n),
                "catalog_row": idx.ravel(),
                "score": scores.ravel().astype(float),
            }
        )
        out = out[out["catalog_row"] >= 0]  # FAISS pads with -1 when it runs short
        out["loinc"] = self.catalog["loinc"].to_numpy()[out["catalog_row"].to_numpy()]
        return out[CANDIDATE_COLUMNS].reset_index(drop=True)


def build_or_load(
    retriever: Retriever, catalog: pd.DataFrame, index_path: Path, rebuild: bool = False
) -> str:
    """Load the saved index if present and consistent, otherwise build and save it.

    Returns "loaded" or "built" so callers can report what happened.
    """
    index_path = Path(index_path)
    if index_path.exists() and not rebuild:
        retriever.load(catalog, index_path)
        return "loaded"
    retriever.build(catalog, index_path)
    return "built"
