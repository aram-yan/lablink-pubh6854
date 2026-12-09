"""Point 2: retrieve on the analyte part as well as the full label, merge, rerank.

Dev items only. Dense search uses the embedding model and the saved FAISS
index; BM25 needs no model; new (item, code) pairs are scored with the
cross-encoder (saved scores reused). Writes parts_retrieval.tsv and the
merged, reranked table to --out.

    PYTHONPATH=src python tools/family_retrieval/parts_retrieval_experiment.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --out results/family_retrieval
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lablink import evaluate, lexical, query_parts, retrieve
from lablink import family_retrieval as fr
from lablink import split as split_mod
from lablink.cli import _load_items_and_queries
from lablink.rerank import load_scorer

DEPTH = 100  # per part list, before fusion


def remap(t: pd.DataFrame, dev_idx: list[int]) -> pd.DataFrame:
    return t.assign(query_idx=t["query_idx"].map(dict(enumerate(dev_idx))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, default=None, help="for concept recall")
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/family_retrieval"))
    args = ap.parse_args()
    t0 = time.time()

    items, _, gold, queries = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    dev_idx = [int(q) for q in dev.index]
    catalog = pd.read_parquet(args.data_dir / "processed" / "loinc_catalog.parquet")
    analyte_q = [query_parts.analyte_query(items.at[q, "label"]) for q in dev_idx]

    # the four lists: full label and analyte part, dense and BM25
    r = retrieve.Retriever()
    retrieve.build_or_load(r, catalog, args.data_dir / "processed" / "retrieval.faiss")
    dense_analyte = remap(r.search(analyte_q, k=DEPTH), dev_idx)
    bm25_comp = remap(lexical.BM25Index(query_parts.component_catalog(catalog))
                      .search(analyte_q, k=DEPTH), dev_idx)
    dense_full = pd.read_parquet(args.runs_dir / "candidates_retrieval.parquet")
    dense_full = dense_full[dense_full["query_idx"].isin(dev_idx)]
    bm25_full = remap(lexical.BM25Index(catalog).search([queries[q] for q in dev_idx], k=50),
                      dev_idx)
    print(f"lists built ({time.time() - t0:.0f}s)")

    def fuse(*tables, k=50):
        keys = ["query_idx", "loinc"]
        scores = pd.concat([t[[*keys, "rank"]] for t in tables])
        scores = scores.assign(s=1.0 / (lexical.RRF_C + scores["rank"]))
        fused = scores.groupby(keys, as_index=False)["s"].sum().rename(columns={"s": "score"})
        fused = fused.sort_values(["query_idx", "score"], ascending=[True, False],
                                  kind="mergesort")
        fused["rank"] = fused.groupby("query_idx").cumcount() + 1
        return fused[fused["rank"].le(k)].reset_index(drop=True)

    pools = {
        "saved hybrid (full label)": pd.read_parquet(
            args.runs_dir / "candidates_hybrid.parquet").query("query_idx in @dev_idx"),
        "full label, dense + BM25 (recomputed)": fuse(dense_full, bm25_full),
        "+ analyte part, dense": fuse(dense_full, bm25_full, dense_analyte),
        "+ analyte part, BM25 on components": fuse(dense_full, bm25_full, bm25_comp),
        "+ both analyte lists": fuse(dense_full, bm25_full, dense_analyte, bm25_comp),
    }
    concept_of = None
    if args.release:
        concept_of = fr.read_parts(args.release).set_index("loinc")["concept"].to_dict()

    # rerank each pool with the cross-encoder, reusing saved scores
    text = catalog.set_index("loinc")["catalog_text"]
    cached = pd.concat([pd.read_parquet(args.runs_dir / f, columns=["query_idx", "loinc", "score"])
                        for f in ("candidates_rerank.parquet", "candidates_rerank_hybrid.parquet")])
    cache = {(int(q), c): s for q, c, s in cached.drop_duplicates(["query_idx", "loinc"])
             .itertuples(index=False)}
    need = {(int(q), c) for p in pools.values() for q, c in zip(p["query_idx"], p["loinc"],
                                                                 strict=True)} - set(cache)
    if need:
        need = sorted(need)
        scorer = load_scorer()
        new = scorer.predict([(queries[q], text[c]) for q, c in need], batch_size=64,
                             show_progress_bar=False)
        cache.update({k: float(s) for k, s in zip(need, np.asarray(new).reshape(-1),
                                                  strict=True)})
    print(f"scored {len(need)} new pairs ({time.time() - t0:.0f}s)")

    rows = []
    for name, p in pools.items():
        p = p.assign(retrieval_rank=p["rank"], retrieval_score=p["score"])
        p["score"] = [cache[(int(q), c)] for q, c in zip(p["query_idx"], p["loinc"], strict=True)]
        rr = p.sort_values(["query_idx", "score", "retrieval_rank"],
                           ascending=[True, False, True], kind="mergesort")
        rr["rank"] = rr.groupby("query_idx").cumcount() + 1
        safe = name.split(" (")[0].replace("+ ", "").replace(" ", "_").replace(",", "")
        rr.to_parquet(args.out / f"candidates_parts_{safe}_dev.parquet", index=False)
        row = {"pool": name, "gold_code_in_50": evaluate.precision_at_k(p, dev, 50)}
        if concept_of:
            row["gold_concept_in_50"] = fr.concept_recall(p, dev, concept_of, 50)
        row.update({f"reranked_recall_at_{k}": evaluate.precision_at_k(rr, dev, k)
                    for k in (1, 5, 20)})
        row["file"] = f"candidates_parts_{safe}_dev.parquet"
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "parts_retrieval.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res.drop(columns="file").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
