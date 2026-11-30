"""Aram's specimen rule: a specimen the label or fluid names, else blood, serum or plasma.

Dev items only, saved candidate lists only (no model, no LLM). Compares the
rule with the learned specimen preferences (fluid|category, cross-fitted),
in the within-concept reorder (followed by the result-type step, as in the
best rule-based pipeline) and as features of the learned reranker. "label
only" drops the fluid and category, as for a hospital that sends labels
alone; with the saved lists, retrieved with the fluid in the query, it
isolates the reordering step; with --candidates from label_only_run.py the
whole pipeline is label only. Writes
specimen_rule.tsv and specimen_rule_by_item.tsv to --out.

    PYTHONPATH=src python tools/family_retrieval/specimen_rule_experiment.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --index results/loinc_families/loinc_index.parquet \
        --out results/family_retrieval
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from lablink import evaluate
from lablink import family_eval as fe
from lablink import family_retrieval as fr
from lablink import learned_rerank as lr
from lablink import loinc_families as lf
from lablink import result_type as rt
from lablink import specimen as sp
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex


def result_type_parts(release: Path) -> pd.DataFrame:
    terms = lf.read_terms(release)
    rank = pd.to_numeric(lf.read_member(release, lf.LOINC_MEMBER,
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
    return parts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--index", type=Path,
                    default=Path("results/loinc_families/loinc_index.parquet"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--candidates", type=Path, default=None,
                    help="a reranked candidate table (default: RUNS_DIR/"
                    "candidates_rerank_hybrid.parquet); label_only_run.py writes label-only ones")
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    labels = {int(q): items.at[q, "label"] for q in dev.index}
    fluids = {int(q): items.at[q, "fluid"] for q in dev.index}
    groups = fr.item_groups(items)
    no_groups = pd.Series("?|?", index=groups.index)  # label only: no fluid, no category
    parts = fr.read_parts(args.release)
    system_of = parts.set_index("loinc")["SYSTEM"].to_dict()
    rt_parts = result_type_parts(args.release)
    table = pd.read_parquet(args.index).set_index("LOINC_NUM")
    cands = pd.read_parquet(args.candidates or args.runs_dir / "candidates_rerank_hybrid.parquet")
    cands = cands[cands["query_idx"].isin(dev.index)]
    idx = LoincIndex.from_release(args.release)

    def score(name: str, step: str, t: pd.DataFrame) -> dict:
        top1 = t[t["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
        tiers = [fe.tier(a, g, idx) for a, g in zip(top1, dev, strict=True)]
        lad = fe.ladder(tiers)
        return {"step": step, "variant": name,
                **{f"recall_at_{k}": round(evaluate.precision_at_k(t, dev, k), 4)
                   for k in (1, 5, 20)},
                "ladder: strict": round(lad["strict"], 3),
                "ladder: + other specimen or method": round(
                    lad["+ other specimen or method"], 3)}

    # ---- 1. within-concept reorder, then the result-type step (cues, else most used)
    learned = fr.cross_fitted_prefs(dev, groups, system_of, folds=args.folds)
    learned_lo = fr.cross_fitted_prefs(dev, no_groups, system_of, folds=args.folds)
    with_fluid = {q: sp.rule_prefs(labels[q], fluids[q]) for q in labels}
    label_only = {q: sp.rule_prefs(labels[q]) for q in labels}
    # analyte exceptions to the blood default, from LOINC usage ranks (LOINC table only)
    defaults = sp.analyte_defaults(sp.usage_profile(table.reset_index()))
    with_fluid_x = {q: sp.rule_prefs(labels[q], fluids[q], defaults) for q in labels}
    label_only_x = {q: sp.rule_prefs(labels[q], None, defaults) for q in labels}

    def by(prefs, grp):
        return lambda q: fr.prefs_for(grp[q], prefs.get(q, {}))

    none = lambda q: {}  # noqa: E731
    variants = {
        "no within-concept reorder": None,
        "most used only (no specimen preference)": (none, None),
        "learned (fluid|category)": (by(learned, groups), None),
        "rule (label, fluid)": (none, with_fluid.get),
        "rule, then learned": (by(learned, groups), with_fluid.get),
        "rule with exceptions (label, fluid)": (none, with_fluid_x.get),
        "label only: learned (no groups)": (by(learned_lo, no_groups), None),
        "label only: rule": (none, label_only.get),
        "label only: rule, then learned": (by(learned_lo, no_groups), label_only.get),
        "label only: rule with exceptions": (none, label_only_x.get),
    }
    rows, tops = [], {}
    for name, how in variants.items():
        t = cands if how is None else fr.reorder_within_concepts(cands, parts, how[0],
                                                                 rule=how[1])
        t = rt.reorder_result_type(t, rt_parts, labels)
        rows.append(score(name, "reorder + result type", t))
        tops[name] = t[t["rank"].eq(1)].set_index("query_idx")["loinc"]
        print(rows[-1])

    # ---- 2. the learned reranker (folds grouped by gold code, coarse common rank)
    fold_of = lr.grouped_folds(dev, folds=args.folds)
    old, new = lr.FEATURES, [*lr.FEATURES, *lr.RULE_FEATURES]
    for setting, grp in (("label, fluid, category", groups), ("label only", no_groups)):
        prefs = lr.prefs_by_fold(dev, grp, system_of, fold_of)
        feats = lr.build_features(cands, labels, grp, table, prefs, coarse_rank=True)
        feats_x = lr.build_features(cands, labels, grp, table, prefs, coarse_rank=True,
                                    specimen_defaults=defaults)
        for f, cols, name in ((feats, old, "without the rule"), (feats, new, "with the rule"),
                              (feats_x, new, "with the rule and exceptions")):
            ranked = lr.cross_fitted_rerank(f, dev, fold_of, columns=cols)
            rows.append(score(f"{setting}: {name}", "learned reranker", ranked))
            tops[f"learned, {setting}: {name}"] = \
                ranked[ranked["rank"].eq(1)].set_index("query_idx")["loinc"]
            print(rows[-1])

    res = pd.DataFrame(rows)
    res.to_csv(args.out / "specimen_rule.tsv", sep="\t", index=False)
    by_item = pd.DataFrame({"label": pd.Series(labels), "fluid": pd.Series(fluids),
                            "gold": dev, "gold_system": dev.map(system_of),
                            "stated": {q: sp.names_specimen(labels[q], fluids[q])
                                       for q in labels}})
    for name, top in tops.items():
        by_item[f"top1 ok: {name}"] = top.reindex(by_item.index).eq(by_item["gold"])
    by_item.to_csv(args.out / "specimen_rule_by_item.tsv", sep="\t", index_label="query_idx")
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
