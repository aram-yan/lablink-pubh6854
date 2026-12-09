"""The improved candidate lists for the LLM stage, with what each retrieval step made of
the item, for adjudicate.PIPELINE_SYSTEM_PROMPT (dev items only).

The list is the final one of error_analysis.py: dictionary queries held out by
fold, hybrid search, cross-encoder, learned reranker (held out by fold), then the
label's result-type cues. For every dev item it adds:

- item_note: the query the search ran with, the result-type cues found in the
  label, and the specimen the specimen rule assumed;
- note, per candidate: the learned reranker's probability that the code is right.

Writes to --out:
  candidates_final_dict_crossfit_dev.parquet  query_idx, rank, loinc, score, note,
      item_note (50 per item; `lablink adjudicate` shows the top 20)
  catalog_final_dev.parquet  loinc + LONG_COMMON_NAME of those codes only
  prompt_figures.tsv  how often the right code is first / in the top 5 / 20,
      overall and by the first code's score (describes the lists; the prompt
      quotes no figures, so it carries over to another hospital's items)
Both parquet files hold LOINC codes and names: git-ignored, never committed.

--part test writes the same for the test items instead (candidates_final_dict_test.parquet,
catalog_final_test.parquet; no figures): lists from label_only_run.py --part test in
--lists/test, ranked by a learned reranker trained on every dev item, queries with every
approved term (the dictionary was built from dev labels only). Their gold codes are not
read.

    PYTHONPATH=src python tools/dictionary/llm_prompt_inputs.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --out results/dictionary_apply/llm_prompt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lablink import approved_dictionary as ad
from lablink import family_retrieval as fr
from lablink import learned_rerank as lr
from lablink import result_type as rt
from lablink import specimen as sp
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "family_retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_lists as pl  # noqa: E402
from specimen_rule_experiment import result_type_parts  # noqa: E402

FINAL = pl.STAGES[-1]
# result classes (result_type.CUES) in words
CLASS_WORDS = {"fraction": "a percent or fraction", "count": "a count", "ratio": "a ratio",
               "titer": "a titer", "presence": "presence (positive / negative)",
               "interpretation": "an interpretation"}
SCORE_BINS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0001]


def cue_note(label: str, drop=()) -> str:
    want, avoid = rt.label_cues(label, drop)
    said = [f"asks for {' or '.join(CLASS_WORDS.get(c, c) for c in sorted(want))}"] if want else []
    if avoid:
        said.append(f"rules out {' or '.join(CLASS_WORDS.get(c, c) for c in sorted(avoid))}")
    return "Label cues: " + ("; ".join(said) if said else "none")


# LOINC systems the labels and fluids name (specimen.stated), in words
SPECIMEN_WORDS = {"Ser/Plas": "serum, plasma or blood", "Ser": "serum", "Plas": "plasma",
                  "Bld": "whole blood", "Urine": "urine", "Body fld": "body fluid",
                  "Bone mar": "bone marrow", "CSF": "cerebrospinal fluid",
                  "Synv fld": "synovial (joint) fluid", "Periton fld": "peritoneal fluid",
                  "Plr fld": "pleural fluid", "Stool": "stool", "Amnio fld": "amniotic fluid"}


def specimen_note(label: str, fluid: str | None) -> str:
    found = sp.stated(label, fluid)
    if found is None:
        return "Specimen named: none"
    first = found[0][0]
    words = SPECIMEN_WORDS.get(first, ", ".join(found[0]))
    where = "label" if sp.names_specimen(label) else "fluid"
    return f"Specimen named: {words} (by the {where})"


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
    ap.add_argument("--out", type=Path, default=Path("results/dictionary_apply/llm_prompt"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--part", choices=["dev", "test"], default="dev")
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    by_part = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))
    dev_all = by_part["dev"]
    dev = dev_all.dropna()
    targets = [int(q) for q in (dev.index if args.part == "dev" else by_part["test"].index)]
    labels = {int(q): items.at[q, "label"] for q in [*dev.index, *targets]}
    fluids = {int(q): items.at[q, "fluid"] for q in [*dev.index, *targets]}
    groups = fr.item_groups(items)
    parts = fr.read_parts(args.release)
    system_of = parts.set_index("loinc")["SYSTEM"].to_dict()
    table = pd.read_parquet(args.index).set_index("LOINC_NUM")
    book = ad.load(args.dictionary)
    fold_of = lr.grouped_folds(dev, folds=args.folds)
    prefs = lr.prefs_by_fold(dev, groups, system_of, fold_of)
    usage = sp.analyte_defaults(sp.usage_profile(table.reset_index()))

    def only(path: Path, keep) -> pd.DataFrame:
        t = pd.read_parquet(path)
        return t[t["query_idx"].isin(keep)]

    dev_reranked = only(
        args.lists / "candidates_rerank_hybrid_with_fluid_dict_crossfit_dev.parquet", dev.index)
    if args.part == "dev":
        stages = pl.stage_lists(
            only(args.lists / "candidates_hybrid_with_fluid_dict_crossfit_dev.parquet", dev.index),
            dev_reranked, labels=labels, fluids=fluids, groups=groups, table=table, prefs=prefs,
            dev=dev, fold_of=fold_of, parts=parts, rt_parts=result_type_parts(args.release),
            defaults=ad.specimen_defaults(usage, book.specimens), drop=book.rejected_cues)
        final = stages[FINAL]
        # the query each item was searched with (label_only_run.py --queries with-fluid
        # --dictionary --crossfit): only the terms that labels of other folds use
        terms_of = ad.held_out_terms({int(q): items.at[q, "label"] for q in dev_all.index},
                                     book.terms, fold_of)
    else:
        learned = fr.learn_specimen_prefs(dev, groups, system_of)
        final = pl.test_list(
            dev_reranked,
            only(args.lists / "test" / "candidates_rerank_hybrid_with_fluid_dict_test.parquet",
                 targets),
            labels=labels, groups=groups, table=table, dev_prefs=prefs,
            test_prefs={q: learned for q in targets}, dev=dev,
            rt_parts=result_type_parts(args.release), drop=book.rejected_cues)
        # label_only_run.py --queries with-fluid --dictionary --part test: every term
        terms_of = {q: book.terms for q in targets}
    final = final.sort_values(["query_idx", "rank"]).reset_index(drop=True)
    if sorted(final["query_idx"].unique()) != sorted(targets):
        raise SystemExit(f"lists cover {final['query_idx'].nunique()} of {len(targets)} items")

    item_note = {}
    for q in targets:
        query = ad.build_query(labels[q], fluids[q], items.at[q, "category"], terms_of[q])
        item_note[q] = "\n".join([f"Searched as: {query}", cue_note(labels[q], book.rejected_cues),
                                  specimen_note(labels[q], fluids[q])])
    final["note"] = [f"score {s:.2f}" for s in final["score"]]
    final["item_note"] = final["query_idx"].map(item_note)
    final = final[["query_idx", "rank", "loinc", "score", "note", "item_note"]]

    args.out.mkdir(parents=True, exist_ok=True)
    lists_name = ("candidates_final_dict_crossfit_dev.parquet" if args.part == "dev"
                  else "candidates_final_dict_test.parquet")
    final.to_parquet(args.out / lists_name, index=False)
    names = table["LONG_COMMON_NAME"].rename("LONG_COMMON_NAME")
    codes = sorted(set(final["loinc"]))
    pd.DataFrame({"loinc": codes, "LONG_COMMON_NAME": names.reindex(codes).fillna("").values}) \
        .to_parquet(args.out / f"catalog_final_{args.part}.parquet", index=False)
    q0 = targets[0]
    if args.part == "test":  # no figures: the test items are scored once, elsewhere
        print(f"{len(targets)} test items, {len(final)} rows\nexample item note "
              f"({labels[q0]!r}):\n{item_note[q0]}\nwrote {args.out}")
        return

    # where the right code sits, overall and by the first code's score (not in the prompt)
    pos = final[final["loinc"].eq(final["query_idx"].map(dev))].groupby("query_idx")["rank"] \
        .min().reindex(dev.index)
    first = final[final["rank"].eq(1)].set_index("query_idx")["score"].reindex(dev.index)
    rows = [{"group": "all items", "n": len(dev),
             **{f"right code {k}": round(float(pos.le(n).mean()), 3)
                for k, n in (("first", 1), ("in top 5", 5), ("in top 20", 20),
                             ("in the 50", 50))}}]
    bins = pd.cut(first, SCORE_BINS, right=False)
    for b, idx in first.groupby(bins, observed=True).groups.items():
        p = pos.loc[idx]
        rows.append({"group": f"first code's score {b.left:.2f} to {min(b.right, 1):.2f}",
                     "n": len(idx), "right code first": round(float(p.le(1).mean()), 3),
                     "right code in top 5": round(float(p.le(5).mean()), 3),
                     "right code in top 20": round(float(p.le(20).mean()), 3),
                     "right code in the 50": round(float(p.le(50).mean()), 3)})
    figures = pd.DataFrame(rows)
    figures.to_csv(args.out / "prompt_figures.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    print(figures.to_string(index=False))
    print(f"\nexample item note ({labels[q0]!r}):\n{item_note[q0]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
