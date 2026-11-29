"""Point 3: rerank the same dev lists with another cross-encoder's scores (scored in the VM).

Reads a scores TSV (query_idx, loinc, score) written by score_pairs.py inside
the Lima VM, applies it to the saved rerank_hybrid lists (the same 50 codes),
and compares with the saved MiniLM-L-6 order. Writes the reranked table
(usable by learned_rerank_experiment --candidates) and a one-row TSV.

    PYTHONPATH=src python tools/family_retrieval/reranker_scores_eval.py \
        --scores results/rerank_vm/scores_L12_dev.tsv --name rerank_L12 \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --out results/family_retrieval
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import evaluate
from lablink import family_eval as fe
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    saved = pd.read_parquet(args.runs_dir / "candidates_rerank_hybrid.parquet")
    saved = saved[saved["query_idx"].isin(dev.index)]
    new = pd.read_csv(args.scores, sep="\t", dtype={"loinc": str})
    t = saved.drop(columns=["score", "rank"]).merge(new, on=["query_idx", "loinc"], how="left")
    missing = int(t["score"].isna().sum())
    t = t.sort_values(["query_idx", "score", "retrieval_rank"], ascending=[True, False, True],
                      kind="mergesort")
    t["rank"] = t.groupby("query_idx").cumcount() + 1
    t.to_parquet(args.out / f"candidates_{args.name}_dev.parquet", index=False)

    idx = LoincIndex.from_release(args.release)
    rows = []
    for name, tab in (("rerank_hybrid (MiniLM-L-6)", saved), (args.name, t)):
        top1 = tab[tab["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
        tiers = [fe.tier(a, g, idx) for a, g in zip(top1, dev, strict=True)]
        rows.append({"table": name, **{f"recall_at_{k}": evaluate.precision_at_k(tab, dev, k)
                                      for k in (1, 5, 20)},
                     **{f"ladder: {k}": round(v, 3) for k, v in fe.ladder(tiers).items()
                        if k != "abstain"}})
    res = pd.DataFrame(rows).assign(missing_scores=missing)
    res.to_csv(args.out / f"{args.name}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
