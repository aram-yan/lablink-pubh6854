"""Per item, what the final pipeline got: a table for the error analysis, with no LOINC content.

One row per scorable item (dev and test): itemid, label, fluid, category, part, and
whether the learned reranker's first code is right (`reranker_right`) and what the
main run answered (`final`: right, wrong or abstained; `kept_first` when the
reranker's first code was kept without asking the model). No codes or LOINC names,
so the file can go to a reviewer who has no LOINC licence; joined on itemid with
annotations/error_labels_retrieval.tsv it shows which hand-labelled retrieval misses
the later stages fixed.

    python tools/dictionary/final_outcomes.py --data-dir /path/to/lablink/data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import split as split_mod
from lablink.adjudicate import ABSTAIN
from lablink.cli import _load_items_and_queries

MAIN = "adjudicate_local_gemma4-31b_final_plain_nonotes_keepfirst"
RERANKER = "learned_rerank_final"


def outcomes(items: pd.DataFrame, gold_by_part: dict[str, pd.Series],
             reranker: pd.DataFrame, final: pd.DataFrame) -> pd.DataFrame:
    """The table described above, from rank-1 rows of the two runs."""
    first = reranker[reranker["rank"].eq(1)].set_index("query_idx")["loinc"]
    answer = final[final["rank"].eq(1)].set_index("query_idx")
    rows = []
    for part, gold in gold_by_part.items():
        for q, g in gold.dropna().items():
            a = answer.loc[q]
            final_kind = ("abstained" if a["loinc"] == ABSTAIN
                          else "right" if a["loinc"] == g else "wrong")
            item = items.loc[q]
            rows.append({"itemid": int(item["itemid"]), "label": item["label"],
                         "fluid": item["fluid"], "category": item["category"], "part": part,
                         "reranker_right": bool(first.loc[q] == g), "final": final_kind,
                         "kept_first": a["outcome"] == "kept_first"})
    return pd.DataFrame(rows).sort_values("itemid").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--runs", type=Path, default=Path("results/dictionary_apply/ablation"),
                    help="folder written by tools/dictionary/ablation_runs.py")
    ap.add_argument("--out", type=Path, default=Path("results/final_outcomes.tsv"))
    args = ap.parse_args()
    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    parts = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))
    table = outcomes(items, parts, pd.read_parquet(args.runs / f"candidates_{RERANKER}.parquet"),
                     pd.read_parquet(args.runs / f"candidates_{MAIN}.parquet"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False)
    print(table.groupby("part")[["reranker_right"]].sum().join(
        table.pivot_table(index="part", columns="final", values="itemid", aggfunc="count")))
    print(f"wrote {args.out} ({len(table)} items)")


if __name__ == "__main__":
    main()
