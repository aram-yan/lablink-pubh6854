"""Stage 6: score candidate tables against the gold mapping.

Owner: Isabel. Metrics are precision@k over the items that have a gold LOINC
code. Each pipeline stage produces the same long candidate table, so the
ablation is just: evaluate(retrieval), evaluate(reranked), evaluate(adjudicated).
"""
from __future__ import annotations

import pandas as pd


def _hit_queries(candidates: pd.DataFrame, scorable: pd.Series, k: int) -> set:
    topk = candidates[candidates["rank"] <= k]
    gold_df = scorable.rename("gold").rename_axis("query_idx").reset_index()
    merged = topk.merge(gold_df, on="query_idx")
    return set(merged.loc[merged["loinc"].eq(merged["gold"]), "query_idx"])


def precision_at_k(candidates: pd.DataFrame, gold: pd.Series, k: int) -> float:
    """Fraction of scorable queries whose gold code appears in the top-k candidates.

    candidates: long table with columns query_idx, rank (1-based), loinc.
    gold: Series indexed by query_idx with the gold LOINC code (NaN = unscorable).
    Queries with no gold code are excluded from the denominator.
    """
    scorable = gold.dropna()
    if scorable.empty:
        raise ValueError("no scorable queries")
    return len(_hit_queries(candidates, scorable, k)) / len(scorable)


def error_table(candidates: pd.DataFrame, gold: pd.Series, k: int = 5) -> pd.DataFrame:
    """Scorable queries with no hit in top-k: query_idx, gold, top1 guess."""
    scorable = gold.dropna().rename("gold")
    top1 = candidates[candidates["rank"].eq(1)].set_index("query_idx")["loinc"].rename("top1")
    hits = _hit_queries(candidates, scorable, k)
    out = pd.concat([scorable, top1], axis=1).loc[scorable.index]
    return out[~out.index.isin(hits)].rename_axis("query_idx").reset_index()
