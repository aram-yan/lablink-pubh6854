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


def gold_rank(candidates: pd.DataFrame, gold: pd.Series) -> pd.Series:
    """Rank at which each scorable query's gold code appears; NaN when it does not.

    Indexed like *gold* (query_idx) restricted to scorable queries.
    """
    scorable = gold.dropna()
    gold_df = scorable.rename("gold").rename_axis("query_idx").reset_index()
    merged = candidates.merge(gold_df, on="query_idx")
    hits = merged.loc[merged["loinc"].eq(merged["gold"])].groupby("query_idx")["rank"].min()
    return hits.reindex(scorable.index).astype("float").rename("gold_rank")


def rerank_movement(before: pd.DataFrame, after: pd.DataFrame, gold: pd.Series) -> dict:
    """Where a reordering stage moved each scorable item's gold code.

    *before* and *after* are candidate tables over the same candidates (a
    reranker only reorders, so a gold code beyond the list stays beyond it).
    Counts are over the scorable items of *gold*.
    """
    b, a = gold_rank(before, gold), gold_rank(after, gold)
    mid = b.between(6, 50)
    return {
        "n_scorable": int(len(b)),
        "retrieval_gold_rank_6_50": int(mid.sum()),
        "moved_6_50_to_top1": int((mid & a.eq(1)).sum()),
        "moved_6_50_to_top5": int((mid & a.le(5)).sum()),
        "moved_6_50_to_top20": int((mid & a.le(20)).sum()),
        "retrieval_top1_lost_after_rerank": int((b.eq(1) & ~a.eq(1)).sum()),
        "retrieval_top5_lost_after_rerank": int((b.le(5) & ~a.le(5)).sum()),
        "gold_beyond_50_unchanged": int((b.isna() & a.isna()).sum()),
        "gold_beyond_50_after_rerank": int(a.isna().sum()),
        "top1_net_change": int(a.eq(1).sum() - b.eq(1).sum()),
    }


def recall_ceiling(
    gold: pd.Series, catalog_codes: pd.Series, loinc_table: pd.DataFrame | None = None
) -> dict:
    """How many gold codes retrieval could ever reach: those present in the catalog.

    With the full LOINC table, absent codes are broken down by STATUS and
    CLASSTYPE so the cause (deprecated, not lab class, missing from release)
    is visible. Fractions are over the scorable items.
    """
    scorable = gold.dropna()
    present = scorable.isin(set(catalog_codes))
    out = {
        "n_scorable": int(len(scorable)),
        "n_gold_in_catalog": int(present.sum()),
        "n_gold_absent": int((~present).sum()),
        "ceiling": float(present.mean()) if len(scorable) else float("nan"),
    }
    if loinc_table is not None:
        table = loinc_table.set_index("LOINC_NUM")
        absent = scorable[~present]
        known = absent[absent.isin(table.index)]
        breakdown = (
            table.loc[known.to_numpy(), ["STATUS", "CLASSTYPE"]]
            .value_counts()
            .reset_index(name="n")
        )
        out["absent_by_status_classtype"] = [
            {"status": r.STATUS, "classtype": r.CLASSTYPE, "n": int(r.n)}
            for r in breakdown.itertuples(index=False)
        ]
        out["n_absent_not_in_loinc_release"] = int(len(absent) - len(known))
    return out


ERROR_REPORT_COLUMNS = [
    "query_idx", "itemid", "label", "fluid", "category", "query", "gold", "gold_name",
    "gold_in_catalog", "gold_rank", "top1", "top1_name",
]


def error_report(
    items: pd.DataFrame,
    queries: list[str],
    gold_table: pd.DataFrame,
    candidates: pd.DataFrame,
    catalog: pd.DataFrame,
    k: int = 5,
) -> pd.DataFrame:
    """Human-readable version of error_table: one row per scorable item missed at top-k.

    items: d_labitems rows in query order; gold_table: data.load_gold output
    (itemid, loinc, loinc_name); catalog: the LOINC catalog with loinc and
    LONG_COMMON_NAME. gold_rank is the rank of the gold code anywhere in the
    candidate list, NaN when retrieval never surfaced it.
    """
    gold = pd.Series(
        items[["itemid"]].merge(gold_table[["itemid", "loinc"]], on="itemid", how="left")["loinc"]
        .to_numpy(),
        index=pd.RangeIndex(len(items), name="query_idx"),
    )
    err = error_table(candidates, gold, k).set_index("query_idx")
    # a codes-only catalog (reproduction/catalog_codes_Loinc_<version>.parquet) has no
    # names: leave them blank
    names = (catalog.set_index("loinc")["LONG_COMMON_NAME"] if "LONG_COMMON_NAME" in catalog
             else pd.Series(pd.NA, index=pd.Index(catalog["loinc"]), dtype="string"))
    gold_names = gold_table.set_index("itemid")["loinc_name"]
    rows = items.loc[err.index, ["itemid", "label", "fluid", "category"]].copy()
    rows.index.name = "query_idx"
    rows["query"] = [queries[i] for i in err.index]
    rows["gold"] = err["gold"]
    rows["gold_name"] = rows["gold"].map(names).fillna(rows["itemid"].map(gold_names))
    rows["gold_in_catalog"] = rows["gold"].isin(set(catalog["loinc"]))
    rows["gold_rank"] = gold_rank(candidates, gold).reindex(err.index)
    rows["top1"] = err["top1"]
    rows["top1_name"] = rows["top1"].map(names)
    return rows.reset_index()[ERROR_REPORT_COLUMNS]
