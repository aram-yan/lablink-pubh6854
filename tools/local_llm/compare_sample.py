"""Compare local-model adjudication runs with the API runs on the same items.

For every `metrics_<run>.json` in the results folder whose backend is
"local", this scores the two API adjudicators and the reranker's top 1 on
exactly the items that run answered, using their saved dev tables, and writes
one table. No model is called and nothing is sent anywhere.

    python tools/local_llm/compare_sample.py [--results-dir results] [--data-dir data]

Output: RESULTS_DIR/local_sample_comparison.tsv, one row per run. The
reference rows are recomputed per item set, so a local run on other items
gets its own reference rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from lablink import adjudicate as adj
from lablink.cli import _load_items_and_queries

# saved dev runs of the API adjudicators, same prompt and same input table
API_RUNS = {
    "claude-sonnet-5-5": "candidates_adjudicate_dev.parquet",
    "claude-haiku-5-5": "candidates_adjudicate_haiku_dev.parquet",
}
RERANK_TABLE = "candidates_rerank_hybrid.parquet"
COLUMNS = [
    "run", "model", "where", "think", "n", "recall@1", "abstention_rate",
    "precision_answered", "chosen", "abstain", "out_of_set", "unparsed", "truncated",
    "error", "from_cache", "seconds_per_item", "prompt_tokens_per_second",
    "output_tokens_per_second", "max_prompt_tokens", "hours_for_dev",
]


def _row(run: str, model: str, where: str, summary: dict, **extra) -> dict:
    outcomes = summary.get("outcomes", {})
    return {
        "run": run, "model": model, "where": where, "n": summary["n_scorable_adjudicated"],
        "recall@1": summary["recall_at_1"], "abstention_rate": summary["abstention_rate"],
        "precision_answered": summary["precision_answered"],
        **{k: outcomes.get(k, 0) for k in
           ("chosen", "abstain", "out_of_set", "unparsed", "truncated", "error")},
        **extra,
    }


def compare(results_dir: Path, data_dir: Path, split_path: Path) -> pd.DataFrame:
    _, _, gold, _ = _load_items_and_queries(data_dir)
    n_dev = len(json.loads(split_path.read_text())["dev"])
    rerank = pd.read_parquet(results_dir / RERANK_TABLE)
    rerank_top1 = rerank[rerank["rank"].eq(1)].set_index("query_idx")["loinc"]

    rows, seen_item_sets = [], []
    for metrics_path in sorted(results_dir.glob("metrics_*.json")):
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("backend") != "local":
            continue
        run = metrics_path.stem.removeprefix("metrics_")
        table = pd.read_parquet(results_dir / f"candidates_{run}.parquet")
        local = metrics["local"]
        # Ollama's own clock per call it answered in this invocation, so the figure
        # stays right when part of a run came from the answer cache
        seconds = local["seconds_per_call"]
        rows.append(_row(
            run, metrics["model"], "local", adj.summarise(table, gold),
            think=local["think"], from_cache=metrics.get("answers_from_cache", 0),
            seconds_per_item=seconds,
            prompt_tokens_per_second=local["prompt_tokens_per_second"],
            output_tokens_per_second=local["output_tokens_per_second"],
            max_prompt_tokens=local["max_prompt_tokens"],
            hours_for_dev=round(seconds * n_dev / 3600, 1) if seconds else None,
        ))

        items = frozenset(table["query_idx"])
        if items in seen_item_sets:
            continue
        seen_item_sets.append(items)
        tag = f"same items as {run}"
        for model, filename in API_RUNS.items():
            api = pd.read_parquet(results_dir / filename)
            api = api[api["query_idx"].isin(items)]
            if set(api["query_idx"]) != set(items):
                raise SystemExit(f"{filename} lacks some items of {run}: not a dev sample?")
            rows.append(_row(tag, model, "API", adj.summarise(api, gold)))
        scorable = gold.dropna()
        scored = [q for q in items if q in scorable.index]
        hits = sum(rerank_top1.get(q) == scorable[q] for q in scored)
        rows.append({
            "run": tag, "model": "reranker top 1 (the LLM's input)", "where": "local",
            "n": len(scored), "recall@1": hits / len(scored) if scored else float("nan"),
            "abstention_rate": 0.0, "precision_answered": hits / len(scored) if scored else None,
            "chosen": len(scored), "abstain": 0, "out_of_set": 0, "unparsed": 0,
            "truncated": 0, "error": 0,
        })
    table = pd.DataFrame(rows, columns=COLUMNS)
    counts = [
        "n", "chosen", "abstain", "out_of_set", "unparsed", "truncated", "error", "from_cache",
    ]
    table[counts] = table[counts].astype("Int64")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    table = compare(args.results_dir, args.data_dir, args.split)
    out = args.out or args.results_dir / "local_sample_comparison.tsv"
    table.to_csv(out, sep="\t", index=False)
    print(table.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
