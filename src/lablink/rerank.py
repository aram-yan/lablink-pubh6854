"""Stage 4: cross-encoder reranking of the retrieved candidates.

Owner: Aram. Input and output share the long candidate table schema
(query_idx, rank, loinc, score) so stages are interchangeable in the ablation.
The reranked table carries two extra columns, retrieval_rank and
retrieval_score, so the error analysis can show what the reranker moved.

The reranker only reorders the candidates it is given: it can never introduce
a code that retrieval did not return. Beyond-k misses stay misses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lablink.retrieve import CANDIDATE_COLUMNS

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_COLUMNS = CANDIDATE_COLUMNS + ["retrieval_rank", "retrieval_score"]


def load_scorer(model_name: str = DEFAULT_MODEL):
    """The real cross-encoder. Anything with the same `.predict(pairs, ...)` works as a scorer."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def rerank(
    candidates: pd.DataFrame,
    queries: list[str],
    catalog: pd.DataFrame,
    model_name: str = DEFAULT_MODEL,
    scorer=None,
    batch_size: int = 64,
    progress: bool = False,
) -> pd.DataFrame:
    """Score (query, catalog_text) pairs with a cross-encoder and re-rank per query.

    candidates: long table with CANDIDATE_COLUMNS (any stage's output).
    queries: query text per query_idx. catalog: loinc + catalog_text.
    scorer: object with `.predict(list[tuple[str, str]], batch_size=, show_progress_bar=)`
    returning one float per pair; defaults to the CrossEncoder named by model_name.
    Ties keep the retrieval order.
    """
    missing = set(CANDIDATE_COLUMNS) - set(candidates.columns)
    if missing:
        raise ValueError(f"candidates lack columns {sorted(missing)}")
    text = catalog.set_index("loinc")["catalog_text"]
    unknown = candidates.loc[~candidates["loinc"].isin(text.index), "loinc"].unique()
    if len(unknown):
        raise ValueError(f"{len(unknown)} candidate codes are not in the catalog: {unknown[:5]}")
    if len(candidates) and candidates["query_idx"].max() >= len(queries):
        raise ValueError("candidates refer to a query_idx beyond the queries list")

    pairs = list(
        zip(
            (queries[i] for i in candidates["query_idx"]),
            candidates["loinc"].map(text),
            strict=True,
        )
    )
    if scorer is None:
        scorer = load_scorer(model_name)
    scores = np.asarray(
        scorer.predict(pairs, batch_size=batch_size, show_progress_bar=progress), dtype=float
    ).reshape(-1)
    if scores.shape[0] != len(pairs):
        raise ValueError(f"scorer returned {scores.shape[0]} scores for {len(pairs)} pairs")

    out = candidates[CANDIDATE_COLUMNS].rename(
        columns={"rank": "retrieval_rank", "score": "retrieval_score"}
    )
    out = out.assign(score=scores).sort_values(
        ["query_idx", "score", "retrieval_rank"], ascending=[True, False, True], kind="mergesort"
    )
    out["rank"] = out.groupby("query_idx").cumcount() + 1
    return out[RERANK_COLUMNS].reset_index(drop=True)


CONFIDENCE_COLUMNS = [
    "query_idx", "itemid", "top1", "top1_score", "top2_score", "margin", "gold", "correct",
]


def confidence_table(reranked: pd.DataFrame, items: pd.DataFrame, gold: pd.Series) -> pd.DataFrame:
    """Per-item confidence: top-1 score minus top-2 score (`margin`), with correctness.

    `correct` is True/False for scorable items and missing (pd.NA) otherwise,
    so a review threshold can be read off the margin distribution later.
    A query with a single candidate has no top-2 and gets a missing margin.
    """
    top1 = reranked[reranked["rank"].eq(1)].set_index("query_idx")
    top2 = reranked[reranked["rank"].eq(2)].set_index("query_idx")["score"]
    out = pd.DataFrame(index=top1.index)
    out["itemid"] = items["itemid"].to_numpy()[top1.index.to_numpy()]
    out["top1"] = top1["loinc"]
    out["top1_score"] = top1["score"]
    out["top2_score"] = top2.reindex(top1.index)
    out["margin"] = out["top1_score"] - out["top2_score"]
    out["gold"] = gold.reindex(top1.index)
    correct = pd.array([pd.NA] * len(out), dtype="boolean")
    scorable = out["gold"].notna().to_numpy()
    correct[scorable] = (out["top1"] == out["gold"]).to_numpy()[scorable]
    out["correct"] = correct
    return out.reset_index()[CONFIDENCE_COLUMNS]
