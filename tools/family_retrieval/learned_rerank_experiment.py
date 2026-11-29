"""Point 4: a learned reranker with LOINC-family features, cross-fitted on dev.

Saved candidate lists and scores only (no model, no LLM). Writes
learned_rerank.tsv and learned_rerank_importance.tsv to --out.

    PYTHONPATH=src python tools/family_retrieval/learned_rerank_experiment.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --index results/loinc_families/loinc_index.parquet \
        --out results/family_retrieval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import evaluate
from lablink import family_eval as fe
from lablink import family_retrieval as fr
from lablink import learned_rerank as lr
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--index", type=Path,
                    default=Path("results/loinc_families/loinc_index.parquet"))
    ap.add_argument("--candidates", type=Path, default=None,
                    help="candidate table with score, retrieval_rank, retrieval_score "
                    "(default: RUNS_DIR/candidates_rerank_hybrid.parquet)")
    ap.add_argument("--name", default="learned_rerank")
    ap.add_argument("--group-by-gold", action="store_true",
                    help="items sharing a gold code go to one fold (no code seen in training "
                    "and testing)")
    ap.add_argument("--coarse-rank", action="store_true",
                    help="common test rank in coarse buckets, so it cannot identify a code")
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    labels = {int(q): items.at[q, "label"] for q in dev.index}
    groups = fr.item_groups(items)
    table = pd.read_parquet(args.index).set_index("LOINC_NUM")
    system_of = table["SYSTEM"].fillna("").to_dict()
    cands = pd.read_parquet(args.candidates or args.runs_dir / "candidates_rerank_hybrid.parquet")
    cands = cands[cands["query_idx"].isin(dev.index)]

    fold_of = lr.fold_assignment(dev.index)
    if args.group_by_gold:
        codes = sorted(set(dev))
        code_fold = lr.fold_assignment(range(len(codes)))
        code_fold = {c: code_fold[i] for i, c in enumerate(codes)}
        fold_of = {int(q): code_fold[g] for q, g in dev.items()}
    prefs = {}
    for k in sorted(set(fold_of.values())):
        train = [q for q in dev.index if fold_of[int(q)] != k]
        learned = fr.learn_specimen_prefs(dev[train], groups, system_of)
        prefs.update({int(q): learned for q in dev.index if fold_of[int(q)] == k})
    feats = lr.build_features(cands, labels, groups, table, prefs)
    if args.coarse_rank:
        import numpy as np

        feats["log_common_rank"] = np.floor(feats["log_common_rank"])
    ranked = lr.cross_fitted_rerank(feats, dev, fold_of)
    ranked.to_parquet(args.out / f"candidates_{args.name}_dev.parquet", index=False)

    idx = LoincIndex.from_release(args.release)
    rows = []
    for name, t in (("input", cands), (args.name, ranked)):
        top1 = t[t["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
        tiers = [fe.tier(a, g, idx) for a, g in zip(top1, dev, strict=True)]
        rows.append({"table": name,
                     **{f"recall_at_{k}": evaluate.precision_at_k(t, dev, k) for k in (1, 5, 20)},
                     **{f"ladder: {k}": round(v, 3) for k, v in fe.ladder(tiers).items()
                        if k != "abstain"}})
    res = pd.DataFrame(rows)
    res.to_csv(args.out / f"{args.name}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))

    # which features carry the model: permutation importance on the whole dev set (a description)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance

    y = (feats["loinc"] == feats["query_idx"].map(dev)).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         random_state=6854).fit(feats[lr.FEATURES], y)
    imp = permutation_importance(clf, feats[lr.FEATURES], y, n_repeats=3, random_state=6854,
                                 scoring="average_precision")
    pd.DataFrame({"feature": lr.FEATURES, "importance": imp.importances_mean}) \
        .sort_values("importance", ascending=False) \
        .to_csv(args.out / f"{args.name}_importance.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
