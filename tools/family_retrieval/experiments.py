"""Concept-level recall of every saved dev run, and a concept-capped candidate pool.

Dev items only. Reads saved candidate tables (and any family-prep or new
adjudication tables in --extra-dir), the LOINC release and the catalog;
writes TSVs to --out (git-ignored: LOINC codes only, no names).

A. concept_recall.tsv: for each table, code recall@k and concept recall@k
   (the gold code's test concept among the top k); for LLM answers, the share
   right and the share in the gold's concept.
B. capped_pool.tsv: BM25 searched 200 deep (no model needed), fused by RRF
   with the saved 50-deep dense lists, then the first 50 codes kept with at
   most CAP codes per concept. Does the gold code, or its concept, get into
   the 50 more often? Reranking new codes needs the cross-encoder, which is
   not on this machine, so the pool is compared before reranking.

    PYTHONPATH=src python tools/family_retrieval/experiments.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --extra-dir results/family_retrieval \
        --out results/family_retrieval
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from lablink import evaluate, lexical
from lablink import family_retrieval as fr
from lablink import split as split_mod
from lablink.adjudicate import ABSTAIN
from lablink.cli import _load_items_and_queries

TABLES = [  # (name, file, kind): "list" = ranked candidates, "answer" = one LLM answer
    ("retrieval", "candidates_retrieval.parquet", "list"),
    ("hybrid", "candidates_hybrid.parquet", "list"),
    ("rerank", "candidates_rerank.parquet", "list"),
    ("rerank_hybrid", "candidates_rerank_hybrid.parquet", "list"),
    ("sonnet_adjudicate", "candidates_adjudicate_dev.parquet", "answer"),
    ("haiku_adjudicate", "candidates_adjudicate_haiku_dev.parquet", "answer"),
    ("haiku_cascade", "candidates_llm_cascade_haiku_dev.parquet", "list"),
    ("gemma4_12b_local", "candidates_adjudicate_local_gemma4-12b_dev.parquet", "answer"),
    ("qwen3_5_9b_local", "candidates_adjudicate_local_qwen3-5-9b_dev.parquet", "answer"),
]
EXTRA = [
    ("family_order", "candidates_family_order_dev.parquet", "list"),
    ("family_order_group", "candidates_family_order_group_dev.parquet", "list"),
    ("family_group", "candidates_family_group_dev.parquet", "list"),
    ("sonnet_family_order_group", "candidates_adjudicate_family_order_group_dev.parquet",
     "answer"),
]
CAPS = (1, 2, 3, 5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--extra-dir", type=Path, default=Path("results/family_retrieval"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    items, _, gold, queries = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    parts = fr.read_parts(args.release)
    concept_of = parts.set_index("loinc")["concept"].to_dict()

    # ---- A. concept-level recall of every table
    rows = []
    for name, fname, kind in [*((n, args.runs_dir / f, k) for n, f, k in TABLES),
                              *((n, args.extra_dir / f, k) for n, f, k in EXTRA)]:
        if not fname.exists():
            continue
        t = pd.read_parquet(fname, columns=None)
        t = t[t["query_idx"].isin(dev.index)]
        row = {"table": name, "kind": kind, "file": fname.name, "n_items": len(dev)}
        if kind == "list":
            for k in (1, 5, 20):
                row[f"recall_at_{k}"] = evaluate.precision_at_k(t, dev, k)
                row[f"concept_recall_at_{k}"] = fr.concept_recall(t, dev, concept_of, k)
        else:
            ans = t[t["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index) \
                .fillna(ABSTAIN)
            answered = ans.ne(ABSTAIN)
            row["recall_at_1"] = float(ans.eq(dev).mean())
            row["concept_recall_at_1"] = float(sum(
                concept_of.get(a) == concept_of.get(g) for a, g in zip(ans, dev, strict=True)
                if a != ABSTAIN) / len(dev))
            row["abstained"] = int((~answered).sum())
            row["wrong_in_gold_concept"] = int(sum(
                a != g and concept_of.get(a) == concept_of.get(g)
                for a, g in zip(ans, dev, strict=True) if a != ABSTAIN))
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.out / "concept_recall.tsv", sep="\t", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # ---- B. a deeper, concept-capped pool (before reranking)
    t0 = time.time()
    catalog = pd.read_parquet(args.data_dir / "processed" / "loinc_catalog.parquet",
                              columns=["loinc", "catalog_text"])
    dev_idx = list(dev.index)
    bm25 = lexical.BM25Index(catalog).search([queries[q] for q in dev_idx], k=200)
    bm25["query_idx"] = bm25["query_idx"].map(dict(enumerate(dev_idx)))
    dense = pd.read_parquet(args.runs_dir / "candidates_retrieval.parquet")
    dense = dense[dense["query_idx"].isin(dev.index)]
    fused = lexical.reciprocal_rank_fusion(dense, bm25, k=200)
    saved = pd.read_parquet(args.runs_dir / "candidates_hybrid.parquet")
    saved = saved[saved["query_idx"].isin(dev.index)]
    cached = pd.concat([pd.read_parquet(args.runs_dir / f,
                                        columns=["query_idx", "loinc", "score"])
                        for f in ("candidates_rerank.parquet",
                                  "candidates_rerank_hybrid.parquet")])
    cached = cached.drop_duplicates(["query_idx", "loinc"])
    scored = set(zip(cached["query_idx"], cached["loinc"], strict=True))
    pools = {"saved hybrid (50)": saved,
             "deeper fusion, first 50": fused[fused["rank"].le(50)]}
    for cap in CAPS:
        pools[f"deeper fusion, at most {cap} per concept"] = fr.capped_pool(
            fused, concept_of, cap=cap, depth=50)
    prow = []
    for name, p in pools.items():
        per_item = p.groupby("query_idx")
        prow.append({
            "pool": name,
            "gold_code_in_50": evaluate.precision_at_k(p, dev, 50),
            "gold_concept_in_50": fr.concept_recall(p, dev, concept_of, 50),
            "median_concepts_in_50": float(per_item["loinc"].agg(
                lambda s: len({concept_of.get(c, c) for c in s})).median()),
            "codes_with_a_saved_rerank_score": float(sum(
                (q, c) in scored for q, c in zip(p["query_idx"], p["loinc"], strict=True))
                / len(p)),
        })
        if prow[-1]["codes_with_a_saved_rerank_score"] == 1.0:
            # every pair was scored by the cross-encoder before: rerank exactly, no model
            r = p[["query_idx", "loinc", "rank"]].merge(cached, on=["query_idx", "loinc"])
            r = r.sort_values(["query_idx", "score", "rank"], ascending=[True, False, True],
                              kind="mergesort")
            r["rank"] = r.groupby("query_idx").cumcount() + 1
            for k in (1, 5, 20):
                prow[-1][f"reranked_recall_at_{k}"] = evaluate.precision_at_k(r, dev, k)
                prow[-1][f"reranked_concept_recall_at_{k}"] = fr.concept_recall(
                    r, dev, concept_of, k)
    pd.DataFrame(prow).to_csv(args.out / "capped_pool.tsv", sep="\t", index=False)
    print(pd.DataFrame(prow).round(3).to_string(index=False))
    print(f"pool experiment {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
