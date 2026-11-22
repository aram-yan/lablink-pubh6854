"""Does a local model give the same answer when it is asked the same thing again?

Takes every two local runs of the same model with the same settings
(thinking, JSON schema, context size, Ollama version) that share items, for
example a 100-item sample and the full dev run, and compares their answers
item by item on the shared items. No model is called.

    python tools/local_llm/consistency.py [--results-dir results] [--data-dir data]

Output: RESULTS_DIR/local_consistency.tsv, one row per pair of runs (run_a is
the smaller one), and RESULTS_DIR/local_consistency_items.tsv, one row per
shared item. `prompts_in_both` counts the shared items whose request was
identical in both runs down to the last character (same answer-cache key:
model, settings, system prompt and prompt); it should equal `n_shared`, less
any call that failed. `b_recall_other` is run_b's recall@1 on the items that
are not in run_a: when run_a was used to pick the model, those are the items
the choice did not see.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from lablink.cli import _load_items_and_queries


class Run(NamedTuple):
    name: str
    settings: tuple
    answers: pd.DataFrame  # rank-1 rows indexed by query_idx
    keys: set[str] | None  # answer-cache keys, None when the cache file is gone


def load_runs(results_dir: Path) -> list[Run]:
    runs = []
    for metrics_path in sorted(results_dir.glob("metrics_*.json")):
        metrics = json.loads(metrics_path.read_text())
        if metrics.get("backend") != "local":
            continue
        name = metrics_path.stem.removeprefix("metrics_")
        local = metrics["local"]
        settings = (metrics["model"], local["think"], local["json_schema"], local["num_ctx"],
                    local["ollama_version"])
        answers = pd.read_parquet(results_dir / f"candidates_{name}.parquet")
        cache = results_dir / f"llm_cache_{name}.jsonl"
        keys = None
        if cache.exists():
            keys = {json.loads(line)["key"] for line in cache.read_text().splitlines() if line}
        runs.append(Run(name, settings, answers.set_index("query_idx"), keys))
    return runs


def compare(results_dir: Path, data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    items, _, gold, _ = _load_items_and_queries(data_dir)
    gold = gold.dropna()
    runs = load_runs(results_dir)
    summary, per_item = [], []
    for i, first in enumerate(runs):
        for second in runs[i + 1:]:
            if first.settings != second.settings:
                continue
            a, b = sorted((first, second), key=lambda run: len(run.answers))
            shared = sorted(set(a.answers.index) & set(b.answers.index) & set(gold.index))
            if not shared:
                continue
            ans_a, ans_b, truth = a.answers.loc[shared], b.answers.loc[shared], gold[shared]
            right_a, right_b = ans_a["loinc"].eq(truth), ans_b["loinc"].eq(truth)
            other = sorted((set(b.answers.index) & set(gold.index)) - set(shared))
            right_other = b.answers.loc[other, "loinc"].eq(gold[other])
            keys_known = a.keys is not None and b.keys is not None
            summary.append({
                "model": a.settings[0], "run_a": a.name, "run_b": b.name, "n_shared": len(shared),
                "prompts_in_both": len(a.keys & b.keys) if keys_known else None,
                "same_answer": int(ans_a["loinc"].eq(ans_b["loinc"]).sum()),
                "same_outcome": int(ans_a["outcome"].eq(ans_b["outcome"]).sum()),
                "same_text": int(ans_a["raw_response"].eq(ans_b["raw_response"]).sum()),
                "a_correct": int(right_a.sum()), "b_correct": int(right_b.sum()),
                "both": int((right_a & right_b).sum()), "a_only": int((right_a & ~right_b).sum()),
                "b_only": int((~right_a & right_b).sum()),
                "neither": int((~right_a & ~right_b).sum()),
                "n_other": len(other),
                "b_recall_other": round(float(right_other.mean()), 4) if other else None,
                "b_recall_all": round(float((right_b.sum() + right_other.sum())
                                            / (len(shared) + len(other))), 4),
            })
            for q in shared:
                row = items.iloc[int(q)]
                per_item.append({
                    "model": a.settings[0], "run_a": a.name, "run_b": b.name,
                    "itemid": int(row["itemid"]), "label": row["label"], "fluid": row["fluid"],
                    "gold": truth[q], "loinc_a": ans_a.at[q, "loinc"],
                    "loinc_b": ans_b.at[q, "loinc"], "outcome_a": ans_a.at[q, "outcome"],
                    "outcome_b": ans_b.at[q, "outcome"], "correct_a": bool(right_a[q]),
                    "correct_b": bool(right_b[q]),
                    "same_answer": ans_a.at[q, "loinc"] == ans_b.at[q, "loinc"],
                })
    table = pd.DataFrame(summary)
    if len(table):
        table["prompts_in_both"] = table["prompts_in_both"].astype("Int64")
    return table, pd.DataFrame(per_item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    summary, per_item = compare(args.results_dir, args.data_dir)
    out = args.results_dir / "local_consistency.tsv"
    summary.to_csv(out, sep="\t", index=False)
    per_item.to_csv(out.with_name("local_consistency_items.tsv"), sep="\t", index=False)
    print(summary.to_string(index=False))
    print(f"wrote {out} and {out.with_name('local_consistency_items.tsv')}")


if __name__ == "__main__":
    main()
