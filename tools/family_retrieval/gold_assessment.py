"""Profile the curated gold codes by LOINC family, and rescore every saved dev run on the ladder.

Dev items only; no LLM is called, only saved answers are read. Writes TSVs to
--out (git-ignored; LOINC codes and MIMIC labels, no LOINC names).

    PYTHONPATH=src python tools/family_retrieval/gold_assessment.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --extra-dir results/family_retrieval \
        --out results/family_retrieval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import family_eval as fe
from lablink import loinc_families as lf
from lablink import split as split_mod
from lablink.adjudicate import ABSTAIN
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex

RUNS = [  # name, folder key, file: the rank-1 code is the run's answer
    ("retrieval", "runs", "candidates_retrieval.parquet"),
    ("hybrid", "runs", "candidates_hybrid.parquet"),
    ("rerank", "runs", "candidates_rerank.parquet"),
    ("rerank_hybrid", "runs", "candidates_rerank_hybrid.parquet"),
    ("family_order (rerank_hybrid reordered)", "extra", "candidates_family_order_dev.parquet"),
    ("haiku_cascade", "runs", "candidates_llm_cascade_haiku_dev.parquet"),
    ("sonnet_adjudicate", "runs", "candidates_adjudicate_dev.parquet"),
    ("haiku_adjudicate", "runs", "candidates_adjudicate_haiku_dev.parquet"),
    ("gemma4_12b_local", "runs", "candidates_adjudicate_local_gemma4-12b_dev.parquet"),
    ("qwen3_5_9b_local", "runs", "candidates_adjudicate_local_qwen3-5-9b_dev.parquet"),
]
NEAR = ("exact", "equivalent", "broader", "narrower", "convertible")
SAME_TEST = (*NEAR, "other_specimen_or_method")


def bins(s: pd.Series, edges, labels) -> pd.Series:
    return pd.cut(s, edges, labels=labels, right=True).astype(str)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--extra-dir", type=Path, default=Path("results/family_retrieval"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    index = LoincIndex.from_release(args.release)
    catalog = set(pd.read_parquet(args.data_dir / "processed" / "loinc_catalog.parquet",
                                  columns=["loinc"])["loinc"])
    info = items.loc[dev.index, ["itemid", "label", "fluid", "category"]]

    # ---- the gold codes
    prof = fe.gold_profile(dev, index, catalog).set_index("query_idx")
    prof = info.join(prof)
    prof["near_bin"] = bins(prof["n_near_equivalent_in_catalog"].fillna(0),
                            [-1, 0, 3, 10, 10_000], ["0", "1-3", "4-10", "11+"])
    prof.to_csv(out / "gold_profile.tsv", sep="\t")
    n = len(prof)
    rows = [("dev items", n)]
    rows += [(f"gold kind: {k}", int(v)) for k, v in prof["gold_kind"].value_counts().items()]
    rows += [(f"gold status: {k}", int(v)) for k, v in prof["status"].value_counts().items()]
    inc = prof[prof["in_catalog"].fillna(False).astype(bool)]
    rows += [
        ("gold outside the catalog but its MapTo replacement is in it",
         int((prof["replacement_in_catalog"].fillna("") != "").sum())),
        ("gold in the catalog", len(inc)),
        ("... method-less", int(inc["method_less"].sum())),
        ("... unspecified specimen (XXX)", int(inc["system_unspecified"].sum())),
        ("... has an umbrella above it", int(inc["umbrellas_above"].gt(0).sum())),
        ("... is an umbrella of other codes", int(inc["codes_below"].gt(0).sum())),
        ("... is its concept's representative", int(inc["is_concept_representative"].sum())),
        ("... has a LOINC common test rank", int(inc["common_test_rank"].notna().sum())),
        ("... has at least one near-equivalent in the catalog",
         int(inc["n_near_equivalent_in_catalog"].gt(0).sum())),
        ("... median near-equivalents in the catalog",
         float(inc["n_near_equivalent_in_catalog"].median())),
    ]
    for t in ("equivalent", "broader", "narrower", "convertible", "other_specimen_or_method"):
        rows.append((f"... with a catalog code at tier {t}", int(inc[f"n_{t}"].gt(0).sum())))
    rows += [(f"... near-equivalents in the catalog: {k}", int(v))
             for k, v in inc["near_bin"].value_counts().sort_index().items()]
    pd.DataFrame(rows, columns=["measure", "value"]).to_csv(out / "gold_summary.tsv",
                                                             sep="\t", index=False)

    # how consistent is the curated gold's choice of specimen within a fluid and category?
    conv = []
    sys_of = {q: index.recs[g]["SYSTEM"] for q, g in dev.items() if g in index.recs}
    for (fluid, cat), g in info.groupby(["fluid", "category"]):
        systems = pd.Series([sys_of.get(q, "?") for q in g.index]).value_counts()
        top, second = systems.index[0], (systems.index[1] if len(systems) > 1 else "")
        related = bool(second) and (lf.system_covers(top, second) or lf.system_covers(second, top))
        conv.append({"fluid": fluid, "category": cat, "items": len(g),
                     "distinct_gold_systems": len(systems), "most_common": top,
                     "most_common_share": round(systems.iloc[0] / len(g), 3),
                     "second": second, "second_share": round(systems.iloc[1] / len(g), 3)
                     if second else 0.0, "one_covers_the_other": related,
                     "all": "; ".join(f"{s} {v}" for s, v in systems.items())})
    pd.DataFrame(conv).sort_values("items", ascending=False).to_csv(
        out / "gold_specimen_conventions.tsv", sep="\t", index=False)

    # ---- every run on the ladder
    tier_rows, ladders = [], []
    for name, where, fname in RUNS:
        path = (args.runs_dir if where == "runs" else args.extra_dir) / fname
        if not path.exists():
            continue
        t = pd.read_parquet(path, columns=["query_idx", "rank", "loinc"])
        ans = t[t["rank"].eq(1)].drop_duplicates("query_idx").set_index("query_idx")["loinc"] \
            .reindex(dev.index).fillna(ABSTAIN)
        tiers = pd.Series({q: fe.tier(ans[q], dev[q], index) for q in dev.index})
        for q in dev.index:
            tier_rows.append({"run": name, "query_idx": int(q), "answer": ans[q],
                              "gold": dev[q], "tier": tiers[q]})
        ladders.append({"run": name, **fe.ladder(tiers),
                        **{f"n_{k}": int(v) for k, v in tiers.value_counts().items()}})
    long = pd.DataFrame(tier_rows)
    long.to_csv(out / "tiers_by_item.tsv", sep="\t", index=False)
    # broader and narrower answers: which parts the more general code leaves open
    wide = []
    for r in long[long["tier"].isin(["broader", "narrower"])].itertuples(index=False):
        a, g = index.recs[r.answer], index.recs[r.gold]
        general, specific = (a, g) if r.tier == "broader" else (g, a)
        axes = ",".join(lf.covered_axes(general, specific) or [])
        detail = ""
        if "system" in axes:
            detail = f"{specific['SYSTEM']} -> {general['SYSTEM']}"
        elif axes == "method":
            detail = f"{specific['METHOD_TYP']} -> {general['METHOD_TYP'] or 'method-less'}"
        wide.append({"run": r.run, "tier": r.tier, "wider_axes": axes, "detail": detail})
    w = pd.DataFrame(wide)
    if len(w):
        w.groupby(["run", "tier", "wider_axes"]).size().rename("answers").reset_index() \
            .to_csv(out / "umbrella_answers_by_axes.tsv", sep="\t", index=False)
        w.groupby(["run", "tier", "detail"]).size().rename("answers").reset_index() \
            .sort_values(["run", "tier", "answers"], ascending=[True, True, False]) \
            .to_csv(out / "umbrella_answers_detail.tsv", sep="\t", index=False)
    lad = pd.DataFrame(ladders)
    lad.to_csv(out / "ladder_by_run.tsv", sep="\t", index=False)

    # ---- the same, by what kind of gold code the item has
    long = long.join(prof[["gold_kind", "near_bin"]], on="query_idx")
    strata = []
    for by in ("gold_kind", "near_bin"):
        for (run, level), g in long.groupby(["run", by], sort=False):
            strata.append({"by": by, "group": level, "run": run, "items": len(g),
                           "strict": float(g["tier"].eq("exact").mean()),
                           "near_equivalent": float(g["tier"].isin(NEAR).mean()),
                           "same_test": float(g["tier"].isin(SAME_TEST).mean()),
                           "abstain": float(g["tier"].eq("abstain").mean())})
    pd.DataFrame(strata).to_csv(out / "scores_by_gold_type.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(lad.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
