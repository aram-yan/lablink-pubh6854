"""Stage 3: embed catalog + queries with sentence-transformers, search with FAISS.

Owner: Aram. Returns, for each lab item, the top-k candidate LOINC codes with
cosine scores. Everything downstream (rerank, adjudicate) works on these
candidates only.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, CPU-viable

# Shared schema for every stage's output: one row per (query, candidate).
CANDIDATE_COLUMNS = ["query_idx", "rank", "loinc", "score"]


class Retriever:
    """Build or load a FAISS index over the catalog, then search queries."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.index = None
        self.catalog: pd.DataFrame | None = None

    def build(self, catalog: pd.DataFrame, index_path: Path | None = None) -> None:
        """Encode catalog_text, normalise, build an inner-product index, optionally save."""
        raise NotImplementedError("TODO(Aram): encode catalog_text, build IndexFlatIP, save")

    def load(self, catalog: pd.DataFrame, index_path: Path) -> None:
        """Read a saved index from disk and attach the matching catalog."""
        raise NotImplementedError("TODO(Aram): read index from disk")

    def search(self, queries: list[str], k: int = 20) -> pd.DataFrame:
        """Long table with CANDIDATE_COLUMNS; rank is 1-based."""
        raise NotImplementedError("TODO(Aram): encode queries, index.search, tidy to long")
