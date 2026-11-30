"""What limits each stage: the kind of miss at top-1, stage by stage (dev items only).

For the usual queries and for the dictionary queries held out by fold (the
fair dictionary estimate), with fluid, each stage's top-1 answer is put in
one class: right code; gold code not in the 50 retrieved (nothing later can
fix it); a near code (MapTo equivalent, umbrella, mass vs moles); the same
test in another specimen or method; the same analyte with another result
type, timing or variant; another analyte. Writes stage_errors.tsv to --out.

    PYTHONPATH=src python tools/dictionary/stage_errors.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --out results/dictionary_apply
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lablink import approved_dictionary as ad
from lablink import family_eval as fe
from lablink import family_retrieval as fr
from lablink import learned_rerank as lr
from lablink import result_type as rt
from lablink import specimen as sp
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "family_retrieval"))
from specimen_rule_experiment import result_type_parts  # noqa: E402

KINDS = {"exact": "right code", "equivalent": "near code (equivalent, umbrella, mass/moles)",
         "broader": "near code (equivalent, umbrella, mass/moles)",
         "narrower": "near code (equivalent, umbrella, mass/moles)",
         "convertible": "near code (equivalent, umbrella, mass/moles)",
         "other_specimen_or_method": "same test, other specimen or method",
         "related": "same analyte, other result type, timing or variant",
         "unrelated": "another analyte", "abstain": "another analyte"}
ORDER = ["right code", "gold not in the 50 retrieved",
         "near code (equivalent, umbrella, mass/moles)", "same test, other specimen or method",
         "same analyte, other result type, timing or variant", "another analyte"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--index", type=Path,
                    default=Path("results/loinc_families/loinc_index.parquet"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--dictionary", type=Path, default=Path("results/dictionary"))
    ap.add_argument("--lists", type=Path, default=Path("results/dictionary_apply"))
    ap.add_argument("--out", type=Path, default=Path("results/dictionary_apply"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    labels = {int(q): items.at[q, "label"] for q in dev.index}
    fluids = {int(q): items.at[q, "fluid"] for q in dev.index}
    groups = fr.item_groups(items)
    parts = fr.read_parts(args.release)
    system_of = parts.set_index("loinc")["SYSTEM"].to_dict()
    rt_parts = result_type_parts(args.release)
    table = pd.read_parquet(args.index).set_index("LOINC_NUM")
    idx = LoincIndex.from_release(args.release)
    book = ad.load(args.dictionary)
    usage = sp.analyte_defaults(sp.usage_profile(table.reset_index()))
    fold_of = lr.grouped_folds(dev, folds=args.folds)
    prefs = lr.prefs_by_fold(dev, groups, system_of, fold_of)

    def dev_only(path: Path) -> pd.DataFrame:
        t = pd.read_parquet(path)
        return t[t["query_idx"].isin(dev.index)]

    sets = {
        "usual queries": (dev_only(args.runs_dir / "candidates_rerank_hybrid.parquet"),
                          usage, ()),
        "dictionary queries, held out by fold": (
            dev_only(args.lists / "candidates_rerank_hybrid_with_fluid_dict_crossfit_dev.parquet"),
            ad.specimen_defaults(usage, book.specimens), book.rejected_cues),
    }
    rows = []
    for setting, (cands, defaults, drop) in sets.items():
        in_list = cands.groupby("query_idx")["loinc"].agg(set)
        rule = {q: sp.rule_prefs(labels[q], fluids[q], defaults) for q in labels}
        reordered = rt.reorder_result_type(
            fr.reorder_within_concepts(cands, parts, lambda q: {}, rule=rule.get),
            rt_parts, labels, drop_cues=drop)
        learned = lr.cross_fitted_rerank(
            lr.build_features(cands, labels, groups, table, prefs), dev, fold_of)
        for step, t in (("1. retrieval + rerank", cands),
                        ("2. reorder (specimen rule) + result type", reordered),
                        ("3. learned reranker", learned)):
            top1 = t[t["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
            kinds = []
            for q, a, g in zip(dev.index, top1, dev, strict=True):
                if a == g:
                    kinds.append("right code")
                elif g not in in_list.get(q, set()):
                    kinds.append("gold not in the 50 retrieved")
                else:
                    kinds.append(KINDS[fe.tier(a, g, idx)])
            share = pd.Series(kinds).value_counts(normalize=True)
            rows.append({"setting": setting, "step": step,
                         **{k: round(float(share.get(k, 0.0)), 3) for k in ORDER}})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "stage_errors.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
