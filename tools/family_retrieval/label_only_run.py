"""Retrieve and rerank dev items from the label alone: no fluid, no category in the query.

For a hospital that sends lab labels only. Same models and settings as the
saved pipeline (MiniLM-L6 dense + BM25 fused by RRF, k=50, then the
ms-marco MiniLM-L-6 cross-encoder), on dev items only; the FAISS index and
catalog are only read. --queries label-rule adds Aram's default to the query
of a label that names no specimen: the words the usual query adds for fluid
"Blood" (blood serum plasma). --queries with-fluid rebuilds the usual
queries, to check that this script reproduces the saved candidate lists.

    PYTHONPATH=src python tools/family_retrieval/label_only_run.py \
        --data-dir /path/to/lablink/data --catalog /path/to/loinc_catalog.parquet \
        --faiss /path/to/retrieval.faiss --out results/label_only
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from lablink import evaluate, lexical, normalize, rerank, retrieve
from lablink import specimen as sp
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries


def recall(t: pd.DataFrame, gold: pd.Series) -> dict:
    return {f"recall_at_{k}": round(evaluate.precision_at_k(t, gold, k), 4) for k in (1, 5, 20, 50)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--catalog", type=Path, default=Path("data/processed/loinc_catalog.parquet"))
    ap.add_argument("--faiss", type=Path, default=Path("data/processed/retrieval.faiss"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--queries", choices=["label-only", "label-rule", "with-fluid"],
                    default="label-only")
    ap.add_argument("--no-rerank", action="store_true", help="stop after the hybrid lists")
    ap.add_argument("-k", type=int, default=50)
    ap.add_argument("--out", type=Path, default=Path("results/label_only"))
    args = ap.parse_args()

    items, _, gold, usual = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"]
    dev_idx = [int(q) for q in dev.index]
    if args.queries == "label-only":
        queries = [normalize.build_query(label) for label in items["label"]]
    elif args.queries == "label-rule":
        queries = [normalize.build_query(label, None if sp.names_specimen(label) else "Blood")
                   for label in items["label"]]
    else:
        queries = usual
    tag = args.queries.replace("-", "_")
    catalog = pd.read_parquet(args.catalog)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"queries": args.queries, "n_dev_items": len(dev_idx),
                     "n_scorable": int(dev.notna().sum()), "k": args.k,
                     "example_queries": [queries[q] for q in dev_idx[:5]]}

    def back(t: pd.DataFrame) -> pd.DataFrame:  # positions in the dev list -> item positions
        return t.assign(query_idx=t["query_idx"].map(dict(enumerate(dev_idx))))

    start = time.perf_counter()
    retriever = retrieve.Retriever(retrieve.DEFAULT_MODEL)
    retriever.load(catalog, args.faiss)
    dense = back(retriever.search([queries[q] for q in dev_idx], k=args.k))
    lex = back(lexical.BM25Index(catalog).search([queries[q] for q in dev_idx], k=args.k))
    fused = lexical.reciprocal_rank_fusion(dense, lex, k=args.k)
    metrics["retrieval"] = recall(dense, dev)
    metrics["hybrid"] = recall(fused, dev)
    metrics["retrieval_seconds"] = round(time.perf_counter() - start, 1)
    dense.to_parquet(args.out / f"candidates_retrieval_{tag}_dev.parquet", index=False)
    fused.to_parquet(args.out / f"candidates_hybrid_{tag}_dev.parquet", index=False)
    print(json.dumps(metrics, indent=2), flush=True)

    if not args.no_rerank:
        start = time.perf_counter()
        ranked = rerank.rerank(fused, queries, catalog, batch_size=64, progress=True)
        metrics["rerank_hybrid"] = recall(ranked, dev)
        metrics["rerank_seconds"] = round(time.perf_counter() - start, 1)
        ranked.to_parquet(args.out / f"candidates_rerank_hybrid_{tag}_dev.parquet", index=False)
    (args.out / f"metrics_{tag}_dev.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
