"""Labelling queue for the hand-made error analysis (issue #1).

Owner: Aram. `lablink export-queue` turns the retrieval miss table into one
JSON record per item for the browser labelling tool in `tools/labeling/`,
and picks the calibration items that both reviewers label for the
agreement check. The queue carries LOINC long names from the catalog, so it
stays in `results/` (git-ignored); the calibration file holds itemids only
and is committed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lablink.evaluate import gold_rank

CALIBRATION_SEED = 6854  # the course number; fixed so the calibration ids never change
CALIBRATION_STRATA = ("fluid", "gold_in_catalog")


def _clean(value):
    """NaN and None become None (JSON null); numpy scalars become Python ones."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


def _rank(value) -> int | None:
    value = _clean(value)
    return None if value is None else int(value)


def build_queue(
    errors: pd.DataFrame, reranked: pd.DataFrame, catalog: pd.DataFrame, top: int = 5
) -> list[dict]:
    """One labelling record per row of a retrieval miss table, sorted by itemid.

    errors: `lablink errors` output (evaluate.ERROR_REPORT_COLUMNS) for the
    retrieval stage, so `gold_rank`, `top1` and `top1_name` are retrieval's.
    reranked: the rerank candidate table (query_idx, rank, loinc, score).
    catalog: loinc + LONG_COMMON_NAME, for the candidate names.
    Each record keeps the miss table's columns (as `gold_rank_retrieval`,
    `top1_retrieval`, `top1_retrieval_name`) so the tool can write the same
    TSV back, and adds where the reranker put the gold code, its top-1 and
    its top `top` candidates with scores.
    """
    names = catalog.set_index("loinc")["LONG_COMMON_NAME"]
    gold = errors.set_index("query_idx")["gold"]
    rank_after = gold_rank(reranked, gold)
    shown = reranked[reranked["query_idx"].isin(gold.index) & reranked["rank"].le(top)]
    shown = shown.sort_values(["query_idx", "rank"])
    candidates = {
        qi: [
            {
                "code": c.loinc,
                "name": _clean(names.get(c.loinc)),
                "score": round(float(c.score), 4),
            }
            for c in grp.itertuples(index=False)
        ]
        for qi, grp in shown.groupby("query_idx")
    }
    records = []
    for r in errors.sort_values("itemid", kind="mergesort").itertuples(index=False):
        cands = candidates.get(r.query_idx, [])
        records.append({
            "itemid": int(r.itemid),
            "query_idx": int(r.query_idx),
            "label": _clean(r.label),
            "fluid": _clean(r.fluid),
            "category": _clean(r.category),
            "query": _clean(r.query),
            "gold": _clean(r.gold),
            "gold_name": _clean(r.gold_name),
            "gold_in_catalog": bool(r.gold_in_catalog),
            "gold_rank_retrieval": _rank(r.gold_rank),
            "gold_rank_rerank": _rank(rank_after.get(r.query_idx)),
            "top1_retrieval": _clean(r.top1),
            "top1_retrieval_name": _clean(r.top1_name),
            "top1_rerank": cands[0]["code"] if cands else None,
            "top1_rerank_name": cands[0]["name"] if cands else None,
            "candidates_rerank": cands,
        })
    return records


def calibration_sample(
    queue: pd.DataFrame,
    n: int = 50,
    seed: int = CALIBRATION_SEED,
    strata: tuple[str, ...] = CALIBRATION_STRATA,
) -> list[int]:
    """n itemids spread over the strata, the same every time for the same seed.

    Every non-empty stratum gets one item; the remaining n - (number of
    strata) are shared out in proportion to stratum size beyond that first
    item, rounding by largest remainder. Items inside a stratum are drawn
    without replacement by numpy's default_rng(seed), strata visited in
    sorted order. Returns sorted itemids.
    """
    groups = queue.groupby(list(strata), sort=True)["itemid"]
    sizes = groups.size()
    if n < len(sizes):
        raise ValueError(f"n={n} is smaller than the {len(sizes)} strata")
    if n > sizes.sum():
        raise ValueError(f"n={n} is larger than the {sizes.sum()} items")
    spare = sizes - 1
    share = (n - len(sizes)) * spare / spare.sum() if spare.sum() else spare.astype(float)
    alloc = 1 + np.floor(share).astype(int)
    short = int(n - alloc.sum())
    by_remainder = (share - np.floor(share)).sort_values(ascending=False, kind="mergesort")
    alloc.loc[by_remainder.index[:short]] += 1

    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for (_, ids), size in zip(groups, alloc.to_numpy(), strict=True):
        pool = np.sort(ids.to_numpy())
        picked.extend(int(i) for i in rng.choice(pool, size=int(size), replace=False))
    return sorted(picked)
