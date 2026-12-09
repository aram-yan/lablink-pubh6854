"""Apply the dictionary Aram approved and score it on dev items (dev only; nothing on test).

Inputs: the saved candidate lists (usual queries) and the lists that
tools/family_retrieval/label_only_run.py --dictionary wrote (queries
rewritten with the approved terms; --crossfit: an item gets only the terms
that dev labels in other folds also use). Steps compared, each on the same
dev items:

1. retrieval + cross-encoder rerank, then the guards (demote a candidate
   whose analyte holds another candidate's analyte words plus words the label
   does not name: "different" to the bottom, "narrower"/"broader" below their
   base analyte);
2. the within-concept reorder with Aram's specimen rule and the result-type
   step, with the LOINC-usage exceptions or with the reviewed specimen
   defaults and without the rejected cue words, then the guards;
3. the learned reranker, with the dictionary's word features and the guards
   as features.

The dictionary was built from these dev items (guards from their gold codes),
so "all entries" rows are in-sample. "held out by fold" rows give an item
only terms and guards that other folds' items (folds grouped by gold code)
also produced: the fairer estimate for labels the dictionary was not built
from. Writes dictionary_apply.tsv and dictionary_apply_by_item.tsv to --out.

    PYTHONPATH=src python tools/dictionary/apply_dictionary_experiment.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --out results/dictionary_apply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lablink import approved_dictionary as ad
from lablink import evaluate
from lablink import family_eval as fe
from lablink import family_retrieval as fr
from lablink import lab_dictionary as ld
from lablink import learned_rerank as lr
from lablink import result_type as rt
from lablink import specimen as sp
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "family_retrieval"))
from specimen_rule_experiment import result_type_parts  # noqa: E402


def guards_by_fold(dev: pd.Series, labels, lists, core_of, guards, fold_of, top_n=20):
    """fold -> the approved guards that items of other folds produced (as in propose_guards)."""
    made: dict[int, set] = {}
    for q, gold in dev.items():
        keys = {k for _, k, _ in ld.item_guards(labels[int(q)], core_of.get(gold, ""),
                                                lists.get(int(q), [])[:top_n], core_of)}
        made[int(q)] = keys
    out = {}
    for f in set(fold_of.values()):
        seen = set().union(*(k for q, k in made.items() if fold_of[q] != f))
        out[f] = {k: v for k, v in guards.items() if k in seen}
    return out


def by_fold(t: pd.DataFrame, fold_of, fn) -> pd.DataFrame:
    """Apply fn(part, fold) to each fold's items and put the parts back together."""
    f = t["query_idx"].map(fold_of)
    return pd.concat([fn(t[f.eq(k)], k) for k in sorted(set(fold_of.values()))],
                     ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--index", type=Path,
                    default=Path("results/loinc_families/loinc_index.parquet"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--dictionary", type=Path, default=Path("results/dictionary"))
    ap.add_argument("--lists", type=Path, default=Path("results/dictionary_apply"),
                    help="where label_only_run.py --dictionary wrote its lists")
    ap.add_argument("--label-only", type=Path, default=Path("results/label_only"),
                    help="label-only lists without the dictionary")
    ap.add_argument("--out", type=Path, default=Path("results/dictionary_apply"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev_all = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"]
    dev = dev_all.dropna()
    labels = {int(q): items.at[q, "label"] for q in dev.index}
    fluids = {int(q): items.at[q, "fluid"] for q in dev.index}
    groups = fr.item_groups(items)
    no_groups = pd.Series("?|?", index=groups.index)
    parts = fr.read_parts(args.release)
    system_of = parts.set_index("loinc")["SYSTEM"].to_dict()
    rt_parts = result_type_parts(args.release)
    table = pd.read_parquet(args.index).set_index("LOINC_NUM")
    core_of = table["analyte_core"].fillna("").str.lower().to_dict()
    idx = LoincIndex.from_release(args.release)
    book = ad.load(args.dictionary)
    fold_of = lr.grouped_folds(dev, folds=args.folds)
    # held out: the terms dev labels of other folds use (as label_only_run.py --crossfit)
    used = {int(q): ad.terms_in(items.at[q, "label"], book.terms) for q in dev_all.index}
    fold_terms = {}
    for f in set(fold_of.values()):
        seen = set().union(*(u for q, u in used.items() if fold_of.get(q) != f))
        fold_terms[f] = {t: m for t, m in book.terms.items() if t in seen}

    def lists_of(path: Path) -> pd.DataFrame:
        t = pd.read_parquet(path)
        return t[t["query_idx"].isin(dev.index)]

    sets = {
        "usual queries": lists_of(args.runs_dir / "candidates_rerank_hybrid.parquet"),
        "dictionary queries": lists_of(
            args.lists / "candidates_rerank_hybrid_with_fluid_dict_dev.parquet"),
        "dictionary queries, held out by fold": lists_of(
            args.lists / "candidates_rerank_hybrid_with_fluid_dict_crossfit_dev.parquet"),
        "label only": lists_of(
            args.label_only / "candidates_rerank_hybrid_label_only_dev.parquet"),
        "label only, dictionary queries": lists_of(
            args.lists / "candidates_rerank_hybrid_label_only_dict_dev.parquet"),
    }
    first = sets["usual queries"].sort_values(["query_idx", "rank"])
    proposal_lists = {int(q): g["loinc"].tolist() for q, g in first.groupby("query_idx")}
    fold_guards = guards_by_fold(dev, labels, proposal_lists, core_of, book.guards, fold_of)
    print("guards approved:", len(book.guards), "| per fold, made by other folds:",
          {f: len(g) for f, g in sorted(fold_guards.items())}, flush=True)

    usage = sp.analyte_defaults(sp.usage_profile(table.reset_index()))
    reviewed = ad.specimen_defaults(usage, book.specimens)
    changed = sorted(a for a in set(usage) | set(reviewed) if usage.get(a) != reviewed.get(a))
    print("specimen defaults the review changed:", changed, flush=True)

    rows, tops = [], {}

    def score(setting: str, step: str, variant: str, t: pd.DataFrame) -> None:
        top1 = t[t["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
        lad = fe.ladder([fe.tier(a, g, idx) for a, g in zip(top1, dev, strict=True)])
        rows.append({"setting": setting, "step": step, "variant": variant,
                     **{f"recall_at_{k}": round(evaluate.precision_at_k(t, dev, k), 4)
                        for k in (1, 5, 20)},
                     "ladder: strict": round(lad["strict"], 3),
                     "ladder: + other specimen or method": round(
                         lad["+ other specimen or method"], 3)})
        tops[f"{setting} | {step} | {variant}"] = top1
        print(rows[-1], flush=True)

    def guarded(t, held_out, relations, terms):
        if not held_out:
            return ad.apply_guards(t, labels, core_of, book.guards, terms, relations)
        return by_fold(t, fold_of, lambda p, k: ad.apply_guards(
            p, labels, core_of, fold_guards[k], fold_terms[k] if terms else None, relations))

    all_rel = ("different", "narrower", "broader")
    for setting in sets:
        cands = sets[setting]
        label_only = setting.startswith("label only")
        dictionary = "dictionary" in setting
        held_out = "held out" in setting
        terms = book.terms if dictionary else None
        g_note = ", guards held out by fold" if held_out else ""
        # ---- 1. retrieval + rerank, then the guards
        score(setting, "retrieval + rerank", "as retrieved", cands)
        if dictionary:
            for rel, name in ((("different",), "guards: different"), (all_rel, "guards: all")):
                score(setting, "retrieval + rerank", name + g_note,
                      guarded(cands, held_out, rel, terms))
        # ---- 2. reorder (specimen rule) + result type, then the guards
        fl = (lambda q: None) if label_only else fluids.get
        none = lambda q: {}  # noqa: E731
        for name, defaults, drop in (("rule with LOINC-usage exceptions", usage, ()),
                                     ("rule with reviewed defaults, rejected cues dropped",
                                      reviewed, book.rejected_cues)):
            if not dictionary and drop:
                continue
            rule = {q: sp.rule_prefs(labels[q], fl(q), defaults) for q in labels}
            t = fr.reorder_within_concepts(cands, parts, none, rule=rule.get)
            t = rt.reorder_result_type(t, rt_parts, labels, drop_cues=drop)
            score(setting, "reorder + result type", name, t)
            if dictionary and drop:
                for rel, gname in ((("different",), "guards: different"), (all_rel, "guards: all")):
                    score(setting, "reorder + result type", f"{name}, {gname}{g_note}",
                          guarded(t, held_out, rel, terms))
                    if label_only:  # the label-only lists use every term; guards held out too
                        score(setting, "reorder + result type",
                              f"{name}, {gname}, guards held out by fold",
                              guarded(t, True, rel, terms))
        # ---- 3. the learned reranker
        grp = no_groups if label_only else groups
        prefs = lr.prefs_by_fold(dev, grp, system_of, fold_of)
        base_cols = [*lr.FEATURES, *lr.RULE_FEATURES] if label_only else lr.FEATURES
        feats = lr.build_features(cands, labels, grp, table, prefs,
                                  specimen_defaults=usage if label_only else None)
        score(setting, "learned reranker", "usual features",
              lr.cross_fitted_rerank(feats, dev, fold_of, columns=base_cols))
        if not dictionary:
            continue
        build = dict(terms=terms, drop_cues=book.rejected_cues,
                     specimen_defaults=reviewed if label_only else None)
        if held_out:
            feats_d = by_fold(cands, fold_of, lambda p, k, grp=grp, prefs=prefs, build=build:
                              lr.build_features(p, labels, grp, table, prefs,
                                                guards=fold_guards[k],
                                                **{**build, "terms": fold_terms[k]}))
        else:
            feats_d = lr.build_features(cands, labels, grp, table, prefs, guards=book.guards,
                                        **build)
        score(setting, "learned reranker", "dictionary words",
              lr.cross_fitted_rerank(feats_d, dev, fold_of, columns=base_cols))
        score(setting, "learned reranker", "dictionary words + guard features" + g_note,
              lr.cross_fitted_rerank(feats_d, dev, fold_of,
                                     columns=[*base_cols, *lr.GUARD_FEATURES]))

    args.out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "dictionary_apply.tsv", sep="\t", index=False)
    by_item = pd.DataFrame({"label": pd.Series(labels), "fluid": pd.Series(fluids), "gold": dev})
    for name, top in tops.items():
        by_item[f"top1 ok: {name}"] = top.reindex(by_item.index).eq(by_item["gold"])
    by_item.to_csv(args.out / "dictionary_apply_by_item.tsv", sep="\t", index_label="query_idx")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
