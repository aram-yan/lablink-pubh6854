"""Fixed development / test split of the scorable items.

Owner: Aram. Retrieval, the reranker and every error-driven fix are tuned
while looking at the scorable items, so without a held-out part the final
numbers would describe the tuning set. `lablink split` draws a stratified
test part once, with a fixed seed, and writes itemids only to
`tools/evaluation/split.json` (committed; no LOINC content). Rules,
prompts and thresholds are developed on the dev part; test is for the
final report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_SEED = 6854  # the course number, like the calibration draw
SPLIT_STRATA = ("fluid", "category")
TEST_FRACTION = 0.3
PARTS = ("dev", "test")


def make_split(
    items: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
    seed: int = SPLIT_SEED,
    strata: tuple[str, ...] = SPLIT_STRATA,
) -> dict[str, list[int]]:
    """Split *items* (itemid plus the strata columns) into sorted dev and test itemids.

    The test part holds round(test_fraction * n) items, shared out over the
    strata in proportion to stratum size by largest remainder, so each
    fluid x category pair is held out at about the same rate. Items inside
    a stratum are drawn without replacement by numpy's default_rng(seed),
    strata visited in sorted order, so the result depends only on the set
    of items and the seed, not on row order.
    """
    if not 0 < test_fraction < 1:
        raise ValueError(f"test_fraction={test_fraction} must be between 0 and 1")
    if not items["itemid"].is_unique:
        raise ValueError("itemid must be unique")
    groups = items.groupby(list(strata), sort=True, dropna=False)["itemid"]
    sizes = groups.size()
    n_test = int(round(test_fraction * len(items)))
    share = test_fraction * sizes.astype(float)
    alloc = np.floor(share).astype(int)
    short = n_test - int(alloc.sum())
    by_remainder = (share - np.floor(share)).sort_values(ascending=False, kind="mergesort")
    alloc.loc[by_remainder.index[:short]] += 1

    rng = np.random.default_rng(seed)
    test: list[int] = []
    for (_, ids), size in zip(groups, alloc.to_numpy(), strict=True):
        pool = np.sort(ids.to_numpy())
        test.extend(int(i) for i in rng.choice(pool, size=int(size), replace=False))
    dev = sorted(int(i) for i in set(items["itemid"]) - set(test))
    return {"dev": dev, "test": sorted(test)}


def read_split(path: Path) -> dict[str, list[int]]:
    """The dev and test itemid lists from a split.json written by `lablink split`."""
    doc = json.loads(Path(path).read_text())
    parts = {part: [int(i) for i in doc[part]] for part in PARTS}
    if set(parts["dev"]) & set(parts["test"]):
        raise ValueError(f"{path}: an itemid is in both dev and test")
    return parts


def gold_by_part(
    gold: pd.Series, items: pd.DataFrame, split: dict[str, list[int]]
) -> dict[str, pd.Series]:
    """The gold Series (indexed by query_idx) restricted to each part's items.

    This is how the split is applied without touching evaluate.py: each
    part's Series is passed to precision_at_k as the gold argument, so the
    denominator is that part's scorable items. Unscorable items stay NaN
    and are dropped by the metric; items in neither part are left out.
    """
    itemids = pd.Series(items["itemid"].to_numpy(), index=gold.index)
    return {part: gold[itemids.isin(set(ids))] for part, ids in split.items()}


def stratum_table(items: pd.DataFrame, split: dict[str, list[int]]) -> pd.DataFrame:
    """Items per stratum and part, for the console and for checking the split by eye."""
    part = pd.Series("dev", index=items.index)
    part[items["itemid"].isin(set(split["test"]))] = "test"
    table = items.assign(part=part).groupby(list(SPLIT_STRATA), dropna=False)["part"]
    counts = table.value_counts().unstack(fill_value=0).reindex(columns=PARTS, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    return counts.reset_index()
