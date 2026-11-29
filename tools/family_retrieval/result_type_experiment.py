"""Point 1: the result type from label cues, with a default when the label says nothing.

Dev items only, saved candidate lists only (no model, no LLM). Writes
cue_validity.tsv and result_type.tsv to --out.

    PYTHONPATH=src python tools/family_retrieval/result_type_experiment.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --extra-dir results/family_retrieval \
        --out results/family_retrieval
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from lablink import evaluate
from lablink import family_eval as fe
from lablink import family_retrieval as fr
from lablink import loinc_families as lf
from lablink import result_type as rt
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--extra-dir", type=Path, default=Path("results/family_retrieval"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    labels = {int(q): items.at[q, "label"] for q in dev.index}
    groups = fr.item_groups(items)
    terms = lf.read_terms(args.release)
    rank = pd.to_numeric(lf.read_member(args.release, lf.LOINC_MEMBER,
                                        usecols=["LOINC_NUM", "COMMON_TEST_RANK"])
                         .set_index("LOINC_NUM")["COMMON_TEST_RANK"], errors="coerce").fillna(0)
    parts = pd.DataFrame({
        "loinc": terms["LOINC_NUM"], "SYSTEM": terms["SYSTEM"].fillna(""),
        "analyte_core": terms["analyte-core"].fillna(terms["COMPONENT"]),
        "result_class": [rt.result_class(p, s, d) for p, s, d in zip(
            terms["PROPERTY"], terms["SCALE_TYP"], terms["analyte-divisor"].fillna(""),
            strict=True)],
    })
    parts["common_rank"] = parts["loinc"].map(rank).where(lambda r: r > 0, math.inf)
    class_of = parts.set_index("loinc")["result_class"].to_dict()

    # ---- do the cues point at the gold's kind of result?
    rows = []
    for q, g in dev.items():
        want, avoid = rt.label_cues(labels[q])
        if not (want or avoid):
            continue
        k = class_of.get(g, "other")
        rows.append({"query_idx": int(q), "label": labels[q], "gold_class": k,
                     "asks_for": ",".join(sorted(want)), "rules_out": ",".join(sorted(avoid)),
                     "agrees": (not want or k in want) and k not in avoid})
    cues = pd.DataFrame(rows)
    cues.to_csv(args.out / "cue_validity.tsv", sep="\t", index=False)
    no_cue = [q for q in dev.index if not any(rt.label_cues(labels[q]))]
    gold_classes = Counter(class_of.get(dev[q], "other") for q in no_cue)
    print(f"cues in {len(cues)} of {len(dev)} dev labels; "
          f"agree with the gold {cues['agrees'].mean():.3f}")
    print("gold result class where the label has no cue:", dict(gold_classes.most_common()))

    # ---- reorder result-type siblings, on two inputs
    idx = LoincIndex.from_release(args.release)
    fold = pd.Series(np.random.default_rng(6854).integers(0, args.folds, len(dev)), index=dev.index)
    priors = {}
    for f in range(args.folds):
        learned = rt.learn_prior(dev[fold.ne(f)], groups, class_of, labels)
        for q in fold.index[fold.eq(f)]:
            priors[int(q)] = learned

    def prior(q: int, k: str) -> float:
        c = priors[q].get(groups[q], Counter())
        return c[k] / sum(c.values()) if c else 0.0

    inputs = {"rerank_hybrid": args.runs_dir / "candidates_rerank_hybrid.parquet",
              "family_order": args.extra_dir / "candidates_family_order_dev.parquet"}
    out = []
    for name, path in inputs.items():
        t = pd.read_parquet(path)
        t = t[t["query_idx"].isin(dev.index)]
        variants = {
            "as is": t,
            "label cues only": rt.reorder_result_type(t, parts, labels, use_rank=False),
            "cues, else most used (common test rank)": rt.reorder_result_type(t, parts, labels),
            "cues, else learned prior, then most used": rt.reorder_result_type(
                t, parts, labels, default=prior),
        }
        for v, tab in variants.items():
            top1 = tab[tab["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
            tiers = [fe.tier(a, g, idx) for a, g in zip(top1, dev, strict=True)]
            out.append({"input": name, "variant": v,
                        **{f"recall_at_{k}": evaluate.precision_at_k(tab, dev, k)
                           for k in (1, 5, 20)},
                        **{f"ladder: {k}": round(x, 3) for k, x in fe.ladder(tiers).items()
                           if k != "abstain"}})
    res = pd.DataFrame(out)
    res.to_csv(args.out / "result_type.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
