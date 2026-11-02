"""Stage 4: cross-encoder reranking of the retrieved candidates.

Owner: Aram. Input and output share the long candidate table schema
(query_idx, rank, loinc, score) so stages are interchangeable in the ablation.
"""
from __future__ import annotations

import pandas as pd

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank(
    candidates: pd.DataFrame,
    queries: list[str],
    catalog: pd.DataFrame,
    model_name: str = DEFAULT_MODEL,
) -> pd.DataFrame:
    """Score (query, catalog_text) pairs with a cross-encoder and re-rank per query."""
    raise NotImplementedError("TODO(Aram): score pairs, re-rank per query, keep schema")
