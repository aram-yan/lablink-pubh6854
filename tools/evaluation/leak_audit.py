"""Leakage audit: could an answer reach a place it must not come from?

Reads files only; no model is called. It checks

  split    dev and test are disjoint and together are the scorable items
  runs     every saved adjudication run that names a split part asked only
           about items of that part; runs on the test part are listed
  prompts  the adjudication prompts of the dev part, rebuilt the way
           `lablink adjudicate` builds them: the itemid is not among the
           item's fields and the gold code appears nowhere outside the
           candidate list
  twins    test items whose input fields are identical to a dev item's, so
           that whatever was tuned on the dev item also fits the test item

    python tools/evaluation/leak_audit.py [--results-dir results] [--data-dir data]

Output: RESULTS_DIR/leak_audit.json. Exit status 1 when split, runs or
prompts fail. Twins are counted, not failed: the split is fixed, so they are
something to report next to the test numbers.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from lablink import adjudicate as adj
from lablink.cli import _load_items_and_queries, _restrict_items


def _prompt_check(results_dir: Path, items: pd.DataFrame, gold: pd.Series, queries: list[str],
                  split_path: Path, dev: set, names: pd.DataFrame) -> dict:
    """Rebuild the dev prompts and check they name no itemid and no gold code outside the list."""
    candidates = pd.read_parquet(results_dir / "candidates_rerank_hybrid.parquet")
    candidates, _, _ = _restrict_items(items, gold, candidates, split_path, "dev", None, 0)
    shown = candidates[candidates["rank"] <= adj.DEFAULT_TOP_N].sort_values(["query_idx", "rank"])
    asked, with_itemid, gold_outside, gold_listed = set(), 0, 0, 0
    for q, group in shown.groupby("query_idx", sort=True):
        row, codes = items.iloc[int(q)], group["loinc"].tolist()
        prompt = adj.build_prompt(
            row["label"], row.get("fluid"), row.get("category"), queries[int(q)],
            list(zip(codes, names.loc[codes, "LONG_COMMON_NAME"].tolist(), strict=True)),
        )
        fields, _, listed = prompt.partition("Candidates:")
        asked.add(int(row["itemid"]))
        with_itemid += bool(re.search(rf"\b{int(row['itemid'])}\b", fields))
        gold_outside += str(gold[int(q)]) in fields
        gold_listed += f" {gold[int(q)]}: " in listed
    return {
        "n": len(asked), "items_not_in_dev": len(asked - dev), "itemid_among_fields": with_itemid,
        "gold_outside_candidate_list": gold_outside, "gold_among_candidates": gold_listed,
        "system_prompt_names_a_code_or_itemid": bool(
            re.search(r"itemid|mimic|\d{3,5}-\d", adj.SYSTEM_PROMPT, re.IGNORECASE)),
    }


def audit(results_dir: Path, data_dir: Path, split_path: Path) -> dict:
    items, _, gold, queries = _load_items_and_queries(data_dir)
    split = json.loads(split_path.read_text())
    dev, test = set(split["dev"]), set(split["test"])
    scorable = set(items.loc[gold.dropna().index, "itemid"])
    report: dict = {"split": {
        "n_dev": len(dev), "n_test": len(test), "overlap": len(dev & test),
        "covers_scorable_exactly": dev | test == scorable,
    }}

    runs, on_test = [], []
    for metrics_path in sorted(results_dir.glob("metrics_*.json")):
        metrics = json.loads(metrics_path.read_text())
        part = metrics.get("part")
        run = metrics_path.stem.removeprefix("metrics_")
        table_path = results_dir / f"candidates_{run}.parquet"
        if part not in ("dev", "test") or not table_path.exists():
            continue
        asked = set(items["itemid"].to_numpy()[pd.read_parquet(table_path)["query_idx"].unique()])
        runs.append({"run": run, "part": part, "n_items": len(asked),
                     "outside_part": len(asked - set(split[part]))})
        if part == "test":
            on_test.append(runs[-1]["run"])
    report["runs"] = {"checked": len(runs), "runs_on_test": on_test,
                      "with_items_outside_their_part": [r for r in runs if r["outside_part"]]}

    catalog_path = data_dir / "processed/loinc_catalog.parquet"
    if catalog_path.exists():
        report["prompts"] = _prompt_check(results_dir, items, gold, queries, split_path, dev,
                                          pd.read_parquet(catalog_path).set_index("loinc"))
    else:  # reproduce.sh without the LOINC release: the prompts quote LOINC names
        report["prompts"] = {"skipped": f"needs {catalog_path}, built from the LOINC release"}

    frame = items.assign(gold=gold.to_numpy(), query=queries)
    frame["fields"] = (frame["label"].astype(str).str.strip().str.lower() + "|"
                       + frame["fluid"].astype(str).str.lower() + "|"
                       + frame["category"].astype(str).str.lower())
    in_dev, in_test = frame[frame["itemid"].isin(dev)], frame[frame["itemid"].isin(test)]
    twins = {}
    for key, name in (("fields", "same_label_fluid_category"), ("query", "same_normalised_query")):
        dev_gold = in_dev.groupby(key)["gold"].agg(set)
        matched = in_test[in_test[key].isin(dev_gold.index)]
        pairs = zip(matched[key], matched["gold"], strict=True)
        twins[name] = {
            "test_items_with_a_dev_twin": len(matched),
            "of_those_same_gold": sum(code in dev_gold[k] for k, code in pairs),
        }
    repeated = in_dev[in_dev.duplicated("fields", keep=False)].groupby("fields")["gold"].nunique()
    twins["inside_dev"] = {"groups_with_identical_fields": len(repeated),
                           "of_those_with_more_than_one_gold": int((repeated > 1).sum())}
    report["twins"] = twins

    report["ok"] = (
        report["split"]["overlap"] == 0 and report["split"]["covers_scorable_exactly"]
        and not report["runs"]["with_items_outside_their_part"]
        and not any(report["prompts"].get(k) for k in (
            "items_not_in_dev", "itemid_among_fields", "gold_outside_candidate_list",
            "system_prompt_names_a_code_or_itemid"))
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    args = parser.parse_args()
    report = audit(args.results_dir, args.data_dir, args.split)
    out = args.results_dir / "leak_audit.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
