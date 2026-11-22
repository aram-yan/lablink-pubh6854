"""Compare local-model adjudication runs with the API runs on the same items.

For every `metrics_<run>.json` in the results folder whose backend is
"local", this scores the two API adjudicators and the reranker's top 1 on
exactly the items that run answered, using their saved dev tables, and writes
one table. No model is called and nothing is sent anywhere.

    python tools/local_llm/compare_sample.py [--results-dir results] [--data-dir data]

Output: RESULTS_DIR/local_sample_comparison.tsv, one row per run. The
reference rows are recomputed per item set, so a local run on other items
gets its own reference rows. RESULTS_DIR/local_sample_pairs.tsv compares
every two models item by item on each item set.
"""
from __future__ import annotations

import argparse
import json
import math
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


def _correct(table: pd.DataFrame, gold: pd.Series, items: frozenset) -> pd.Series:
    """Per item: is the rank-1 code the gold code? An abstention is a miss."""
    top1 = table[table["rank"].eq(1)].set_index("query_idx")["loinc"]
    return pd.Series({q: bool(top1.get(q) == gold[q]) for q in sorted(items)}, dtype=bool)


def _exact_p(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value: a binomial test on the discordant items."""
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def pairs(results_dir: Path, data_dir: Path) -> pd.DataFrame:
    """Every two models on the same items: where one is right and the other is not.

    Counts alone can hide that two models are right on different items, so
    the comparison is paired. `p_exact` is not adjusted for the number of
    pairs looked at; read it as a guide to which gaps a sample this size can
    see, not as a test result.
    """
    _, _, gold, _ = _load_items_and_queries(data_dir)
    gold = gold.dropna()
    by_items: dict[frozenset, dict[str, pd.Series]] = {}
    for metrics_path in sorted(results_dir.glob("metrics_*.json")):
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("backend") != "local":
            continue
        run = metrics_path.stem.removeprefix("metrics_")
        table = pd.read_parquet(results_dir / f"candidates_{run}.parquet")
        items = frozenset(q for q in table["query_idx"] if q in gold.index)
        models = by_items.setdefault(items, {})
        name = metrics["model"] if metrics["model"] not in models else f"{metrics['model']} ({run})"
        models[name] = _correct(table, gold, items)

    rows = []
    for items, models in by_items.items():
        for model, filename in API_RUNS.items():
            models[model] = _correct(pd.read_parquet(results_dir / filename), gold, items)
        models["reranker top 1"] = _correct(
            pd.read_parquet(results_dir / RERANK_TABLE), gold, items
        )
        names = sorted(models, key=lambda m: -int(models[m].sum()))
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                right_a, right_b = models[a], models[b]
                a_only = int((right_a & ~right_b).sum())
                b_only = int((~right_a & right_b).sum())
                rows.append({
                    "n": len(items), "model_a": a, "model_b": b,
                    "a_correct": int(right_a.sum()), "b_correct": int(right_b.sum()),
                    "both": int((right_a & right_b).sum()), "a_only": a_only,
                    "b_only": b_only, "neither": int((~right_a & ~right_b).sum()),
                    "p_exact": round(_exact_p(a_only, b_only), 4),
                })
    return pd.DataFrame(rows)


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
    paired = pairs(args.results_dir, args.data_dir)
    pairs_out = out.with_name(out.stem.replace("comparison", "pairs") + out.suffix)
    paired.to_csv(pairs_out, sep="\t", index=False)
    print(f"wrote {pairs_out}")


if __name__ == "__main__":
    main()
