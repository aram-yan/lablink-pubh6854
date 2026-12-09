"""After `reproduce.sh --full`: compare the rebuilt stage outputs with the committed ones.

For each stage table rebuilt from the LOINC release, prints recall@1, @5 and
@50 of the rebuilt and the committed table on the same scorable items, and how
many items have the same first code. A rebuilt table whose recall differs by
more than TOLERANCE (a share of the items) fails: small reorderings of near
ties can come from another CPU or library version, a larger change cannot.

    python tools/reproduction/compare_tables.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from lablink.cli import _load_items_and_queries

TABLES = (
    "candidates_retrieval.parquet", "candidates_hybrid.parquet", "candidates_rerank.parquet",
    "candidates_rerank_hybrid.parquet",
    "dictionary_apply/llm_prompt/candidates_final_dict_crossfit_dev.parquet",
    "dictionary_apply/llm_prompt/candidates_final_dict_test.parquet",
)
TOLERANCE = 0.005


def recall(table: pd.DataFrame, gold: pd.Series, k: int) -> float:
    top = table[table["rank"].le(k)]
    hit = top["loinc"].eq(gold.reindex(top["query_idx"]).to_numpy())
    return top.loc[hit.to_numpy(), "query_idx"].nunique() / len(gold)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--committed", type=Path, default=Path("reproduction/tables"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    args = ap.parse_args()

    _, _, gold, _ = _load_items_and_queries(args.data_dir)
    failed = 0
    for name in TABLES:
        new, old = args.results / name, args.committed / name
        if not new.exists():
            print(f"MISSING  {name} was not rebuilt")
            failed += 1
            continue
        a, b = pd.read_parquet(new), pd.read_parquet(old)
        items = sorted(set(b["query_idx"]) & set(gold.dropna().index))
        g = gold.loc[items]
        a, b = a[a["query_idx"].isin(items)], b[b["query_idx"].isin(items)]
        first = (a[a["rank"].eq(1)].set_index("query_idx")["loinc"]
                 .eq(b[b["rank"].eq(1)].set_index("query_idx")["loinc"]))
        line = []
        worst = 0.0
        for k in (1, 5, 50):
            ra, rb = recall(a, g, k), recall(b, g, k)
            worst = max(worst, abs(ra - rb))
            line.append(f"R@{k} {ra:.4f} vs {rb:.4f}")
        ok = worst <= TOLERANCE
        failed += not ok
        print(f"{'same' if worst == 0 else 'close' if ok else 'DIFFERS':>7}  {name}: "
              + ", ".join(line) + f"; same first code on {int(first.sum())} of {len(items)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
