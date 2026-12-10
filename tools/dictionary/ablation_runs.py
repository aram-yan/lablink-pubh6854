"""Put the final lists and the gemma4:31b prompt runs in one folder for `lablink ablation-by-split`.

CLAUDE.md asks for test items to be reported through `lablink ablation-by-split`.
This joins each run's dev table and test table (the two parts share no item), so
the shared evaluator scores both parts; no model is asked again and nothing is
chosen here. Runs written (candidates_<run>.parquet + metrics_<run>.json):

- learned_rerank_final: the learned reranker followed by the label's result-type
  cues, top 50 (dev: held out by fold; test: trained on all dev items);
- adjudicate_local_gemma4-31b_final_<prompt>: each prompt run alone, top 20 shown
  (every prompt found in both runs/ and runs_test/);
- adjudicate_local_gemma4-31b_final_<prompt>_keepfirst: the reranker's first code
  where its score reaches a threshold, the run's answer elsewhere (outcome
  `kept_first`, as `lablink adjudicate --keep-first-from` writes it). On dev the
  threshold is the one chosen on the other folds (score_prompt_runs.py's fair
  estimate); on test it is the 0.4 fixed on dev before any test item was scored.

    PYTHONPATH=src python tools/dictionary/ablation_runs.py \
        --data-dir /path/to/lablink/data --out results/dictionary_apply/ablation
    lablink ablation-by-split --results-dir results/dictionary_apply/ablation \
        --data-dir /path/to/lablink/data
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from score_prompt_runs import FOLDS, keep_first_by_fold

from lablink import learned_rerank as lr
from lablink import split as split_mod
from lablink.adjudicate import ADJUDICATE_COLUMNS
from lablink.cli import _load_items_and_queries

PROMPTS = {  # run tag -> (prompt, notes shown)
    "plain_nonotes": ("plain", False), "plain_notes": ("plain", True),
    "pipeline": ("pipeline", True),
}


def _run_files(folder: Path) -> dict[str, tuple[Path, dict]]:
    """Run tag -> (candidate table, metrics) for the adjudicate runs in one folder."""
    out = {}
    for path in sorted(folder.glob("candidates_adjudicate_*.parquet")):
        mpath = path.with_name(path.name.replace("candidates_", "metrics_", 1)).with_suffix(".json")
        m = json.loads(mpath.read_text())
        notes = m.get("notes")
        notes = True if notes is None else notes  # runs from before --notes showed them
        tag = next(t for t, v in PROMPTS.items() if v == (m["prompt"], notes))
        if tag in out:
            raise SystemExit(f"two runs for {tag} in {folder}")
        out[tag] = (path, m)
    return out


def keep_first(run: pd.DataFrame, first: pd.DataFrame, threshold: pd.Series) -> pd.DataFrame:
    """The run's table with the first code kept where its score reaches the item's threshold."""
    out = run.set_index("query_idx")
    kept = first["score"].reindex(out.index).ge(threshold.reindex(out.index))
    out.loc[kept, "loinc"] = first.loc[kept[kept].index, "loinc"]
    out.loc[kept, "input_rank"] = 1.0
    out.loc[kept, ["outcome", "rationale", "raw"]] = ["kept_first", "", ""]
    return out.reset_index()[ADJUDICATE_COLUMNS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--lists", type=Path, default=Path("results/dictionary_apply/llm_prompt"),
                    help="folder with the final lists and the runs/ and runs_test/ folders")
    ap.add_argument("--keep-first-from", type=float, default=0.4,
                    help="test part: the threshold fixed on dev")
    ap.add_argument("--out", type=Path, default=Path("results/dictionary_apply/ablation"))
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    parts = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))
    dev_gold = parts["dev"].dropna()
    lists = {"dev": pd.read_parquet(args.lists / "candidates_final_dict_crossfit_dev.parquet"),
             "test": pd.read_parquet(args.lists / "candidates_final_dict_test.parquet")}
    if set(lists["dev"]["query_idx"]) & set(lists["test"]["query_idx"]):
        raise SystemExit("the dev and test lists share items")
    first = {p: t[t["rank"].eq(1)].set_index("query_idx") for p, t in lists.items()}
    runs = {"dev": _run_files(args.lists / "runs"), "test": _run_files(args.lists / "runs_test")}
    if set(runs["dev"]) != set(runs["test"]):
        raise SystemExit(f"runs differ by part: {sorted(runs['dev'])} vs {sorted(runs['test'])}")
    args.out.mkdir(parents=True, exist_ok=True)

    def write(name: str, table: pd.DataFrame, metrics: dict) -> None:
        table.to_parquet(args.out / f"candidates_{name}.parquet", index=False)
        (args.out / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2) + "\n")
        right = {p: int(table[table["rank"].eq(1)].set_index("query_idx")["loinc"]
                        .reindex(g.dropna().index).eq(g.dropna()).sum())
                 for p, g in parts.items()}
        print(f"{name}: right at rank 1, dev {right['dev']}, test {right['test']}")

    cols = ["query_idx", "rank", "loinc", "score"]
    write("learned_rerank_final", pd.concat([lists["dev"][cols], lists["test"][cols]]),
          {"stage": "learned_rerank", "model": "learned reranker + label cues", "k": 50,
           "dev": "held out by fold (grouped by gold code)", "test": "trained on all dev items"})

    fold_of = lr.grouped_folds(dev_gold, folds=FOLDS)
    # every prompt that was run on both parts (a rerun may cover only the main one)
    tags = [t for t in PROMPTS if t in runs["dev"]]
    if not tags:
        raise SystemExit(f"no prompt runs in {args.lists / 'runs'}")
    for tag in tags:
        tables = {p: pd.read_parquet(runs[p][tag][0]) for p in runs}
        meta = {p: runs[p][tag][1] for p in runs}
        base = {"stage": "adjudicate", "model": meta["test"]["model"], "k": 1,
                "prompt": PROMPTS[tag][0], "notes": PROMPTS[tag][1],
                "top_n": meta["test"].get("top_n"), "effort": meta["test"].get("effort"),
                "sources": {p: runs[p][tag][0].name for p in runs}}
        name = f"adjudicate_local_gemma4-31b_final_{tag}"
        write(name, pd.concat([tables["dev"], tables["test"]]), base)

        dev_pick = tables["dev"].set_index("query_idx")["loinc"]
        _, chosen = keep_first_by_fold(dev_pick, first["dev"].reindex(dev_gold.index),
                                       dev_gold, fold_of)
        th_dev = pd.Series({q: chosen[fold_of[int(q)]] for q in dev_gold.index}, dtype=float)
        th_test = pd.Series(args.keep_first_from, index=tables["test"]["query_idx"])
        kept = pd.concat([keep_first(tables["dev"], first["dev"], th_dev),
                          keep_first(tables["test"], first["test"], th_test)])
        write(f"{name}_keepfirst", kept, base | {
            "keep_first_from": {"dev": "chosen on the other folds: "
                                + ", ".join(f"{t:g}" for t in chosen.values()),
                                "test": args.keep_first_from}})


if __name__ == "__main__":
    main()
