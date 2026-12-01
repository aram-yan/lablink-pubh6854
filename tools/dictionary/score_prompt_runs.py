"""Score LLM runs on the improved lists: the usual prompt against the one that explains
the retrieval steps (dev items; --part test: the test items, once; no new calls).

Every run here was shown the same lists (tools/dictionary/llm_prompt_inputs.py, top
20), so the runs differ only in the prompt or the model. The learned reranker with
the label's cues, without an LLM, is scored on the same items as the baseline. Per
run: right, near code (equivalent, umbrella, mass vs moles, other specimen or
method), abstained, another code; overall and split by whether the right code was
among the 20 shown. Then every two runs paired: items only one of them gets right,
and an exact two-sided sign test on those. Last, every run by the learned reranker's
score for its first code, and what each run gets if that first code is kept wherever
its score reaches 0.5 or 0.75 (read off these dev runs), and with the threshold chosen
on the other folds of the learned reranker's folds (by gold code), which also joins the
pairs.

Writes prompt_runs.tsv, prompt_runs_pairs.tsv and prompt_runs_by_score.tsv to --out.

--part test scores the test items, once, by a protocol fixed on dev before any test
item was scored (2026-11-30):
- lists: llm_prompt_inputs.py --part test (dictionary queries with every approved term,
  learned reranker trained on all 961 dev items, then the label's cues); top 20 shown;
- runs: gemma4:31b without thinking, on every test item, with the three dev prompts:
  usual prompt without notes, usual prompt with notes, pipeline prompt with notes;
- the reranker's first code is kept where its score reaches --keep-first-from (0.4,
  the threshold every dev fold chose for the usual prompt without notes), the LLM's
  answer elsewhere; the same 0.4 for the other two prompts;
- main result: the usual prompt without notes with that rule. Everything else (the
  reranker alone, each run alone, the other two with the rule, the pairs) is
  secondary. Nothing is changed after these numbers are seen.
Writes the same three tables with a _test suffix; --runs defaults to runs_test.

    PYTHONPATH=src python tools/dictionary/score_prompt_runs.py \
        --data-dir /path/to/lablink/data --release /path/to/Loinc_2.83 \
        --runs results/dictionary_apply/llm_prompt/runs --out results/dictionary_apply/llm_prompt
"""
from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import pandas as pd

from lablink import family_eval as fe
from lablink import learned_rerank as lr
from lablink import split as split_mod
from lablink.adjudicate import ABSTAIN, DEFAULT_TOP_N
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex

NEAR = {"equivalent", "broader", "narrower", "convertible", "other_specimen_or_method"}
BASELINE = "learned reranker + cues, no LLM"
SCORE_BINS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0001]  # as in llm_prompt_inputs.py
KEEP_FIRST = (0.5, 0.75)
# thresholds the fold-wise choice may pick: 0 keeps every first code (no LLM), 1.01 none
GRID = [i / 20 for i in range(20)] + [1.01]
FOLDS = 5  # the learned reranker's folds (llm_prompt_inputs.py --folds)


def keep_first_by_fold(pick: pd.Series, first: pd.DataFrame, gold: pd.Series,
                       fold_of: dict[int, int]) -> tuple[pd.Series, dict[int, float]]:
    """Keep the learned reranker's first code where its score reaches a threshold, and
    the run's answer elsewhere. Each fold gets the threshold (of GRID) that gets the most
    items right on the other folds (ties: fewer wrong answers, then the higher one)."""
    fold = pd.Series({q: fold_of[int(q)] for q in gold.index})

    def combine(th: float, idx) -> pd.Series:
        return pick[idx].where(first.loc[idx, "score"].lt(th), first.loc[idx, "loinc"])

    def merit(th: float, idx) -> tuple:
        c = combine(th, idx)
        right = c.eq(gold[idx])
        answered = c.notna() & c.ne(ABSTAIN)
        return int(right.sum()), -int((answered & ~right).sum()), th

    out, chosen = pd.Series(index=gold.index, dtype=object), {}
    for k in sorted(set(fold)):
        train, test = fold.index[fold.ne(k)], fold.index[fold.eq(k)]
        chosen[k] = max(GRID, key=lambda th: merit(th, train))
        out[test] = combine(chosen[k], test)
    return out, chosen


def sign_test(a: int, b: int) -> float:
    """Exact two-sided p for a items one way and b the other (binomial, p = 0.5)."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--part", choices=["dev", "test"], default="dev")
    ap.add_argument("--lists", type=Path, default=None,
                    help="default: candidates_final_dict_crossfit_dev.parquet or "
                    "candidates_final_dict_test.parquet in --out")
    ap.add_argument("--runs", type=Path, default=None,
                    help="default: runs (dev) or runs_test (test) in --out")
    ap.add_argument("--out", type=Path, default=Path("results/dictionary_apply/llm_prompt"))
    ap.add_argument("--keep-first-from", type=float, default=0.4,
                    help="test only: the threshold fixed on dev")
    args = ap.parse_args()
    test = args.part == "test"
    lists_path = args.lists or args.out / ("candidates_final_dict_test.parquet" if test
                                           else "candidates_final_dict_crossfit_dev.parquet")
    runs_dir = args.runs or args.out / ("runs_test" if test else "runs")
    suffix = "_test" if test else ""

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    # `dev` is the gold of the part scored here: dev items, or the test items
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))[args.part] \
        .dropna()
    idx = LoincIndex.from_release(args.release)
    lists = pd.read_parquet(lists_path)
    lists = lists[lists["query_idx"].isin(dev.index)]
    shown = lists[lists["rank"].le(DEFAULT_TOP_N)].groupby("query_idx")["loinc"].agg(set)
    in20 = pd.Series([dev[q] in shown.get(q, set()) for q in dev.index], index=dev.index)

    picks = {BASELINE: lists[lists["rank"].eq(1)].set_index("query_idx")["loinc"]}
    meta = {BASELINE: {}}
    for path in sorted(runs_dir.glob("candidates_adjudicate_*.parquet")):
        mpath = path.with_name(path.name.replace("candidates_", "metrics_", 1)).with_suffix(".json")
        m = json.loads(mpath.read_text()) if mpath.exists() else {}
        # runs made before `--notes` existed showed the lists' notes whenever the table
        # carried them, as every table here does
        notes = m.get("notes", True)
        name = (f"{m.get('model', path.stem)}, {m.get('prompt', '?')} prompt, "
                f"{'with' if notes else 'no'} notes")
        t = pd.read_parquet(path)
        picks[name] = t[t["rank"].eq(1)].set_index("query_idx")["loinc"]
        meta[name] = m

    rows, right = [], {}
    for name, pick in picks.items():
        pick = pick.reindex(dev.index)
        tier = pd.Series([("abstain" if not isinstance(a, str) or a == ABSTAIN
                           else fe.tier(a, g, idx)) for a, g in zip(pick, dev, strict=True)],
                         index=dev.index)
        right[name] = tier.eq("exact")
        m = meta[name]
        for part, mask in (("all items", in20 | ~in20), (f"right code in the {DEFAULT_TOP_N} shown",
                                                          in20),
                           (f"right code not in the {DEFAULT_TOP_N} shown", ~in20)):
            t = tier[mask]
            answered = t.ne("abstain")
            rows.append({
                "run": name, "items": part, "n": int(mask.sum()),
                "right": int(t.eq("exact").sum()),
                "near code": int(t.isin(NEAR).sum()),
                "abstained": int(t.eq("abstain").sum()),
                "another code": int((answered & ~t.eq("exact") & ~t.isin(NEAR)).sum()),
                "right share": round(float(t.eq("exact").mean()), 4),
                "precision when answering": round(float(t[answered].eq("exact").mean()), 4)
                if answered.any() else float("nan"),
                "seconds": m.get("seconds"), "where": m.get("where", ""),
                "outcomes": json.dumps(m.get("outcomes", {})) if part == "all items" else "",
            })
    res = pd.DataFrame(rows)

    # by the learned reranker's score for its first code; and, per run, keeping that
    # first code wherever its score reaches a threshold (the LLM answers the rest)
    first = lists[lists["rank"].eq(1)].set_index("query_idx").reindex(dev.index)
    bins = pd.cut(first["score"], SCORE_BINS, right=False)
    fold_of = lr.grouped_folds(dev, folds=FOLDS)
    by_score, combined = [], {}
    for name, pick in picks.items():
        pick = pick.reindex(dev.index)
        ab = pick.isna() | pick.eq(ABSTAIN)
        for b, members in bins.groupby(bins, observed=True).groups.items():
            by_score.append({"run": name,
                             "first code's score": f"{b.left:.2f} to {min(b.right, 1):.2f}",
                             "n": len(members),
                             "right share": round(float(pick[members].eq(dev[members]).mean()), 4),
                             "abstained share": round(float(ab[members].mean()), 4)})
        if name == BASELINE:
            continue
        if test:  # the one rule fixed on dev
            th = args.keep_first_from
            comb = pick.where(first["score"].lt(th), first["loinc"])
            ab = comb.isna() | comb.eq(ABSTAIN)
            by_score.append({"run": name, "first code's score": f"keep the first code from {th}",
                             "n": len(dev), "right": int(comb.eq(dev).sum()),
                             "right share": round(float(comb.eq(dev).mean()), 4),
                             "abstained share": round(float(ab.mean()), 4),
                             "precision when answering": round(float(comb.eq(dev)[~ab].mean()), 4)})
            combined[f"{name}, reranker's first code from {th:g}"] = comb.eq(dev)
            continue
        comb, chosen = keep_first_by_fold(pick, first, dev, fold_of)
        ab = comb.isna() | comb.eq(ABSTAIN)
        by_score.append({"run": name, "first code's score": "keep the first code from a "
                         "threshold chosen on the other folds: "
                         + ", ".join(f"{th:g}" for th in chosen.values()),
                         "n": len(dev), "right": int(comb.eq(dev).sum()),
                         "right share": round(float(comb.eq(dev).mean()), 4),
                         "abstained share": round(float(ab.mean()), 4),
                         "precision when answering": round(float(comb.eq(dev)[~ab].mean()), 4)})
        combined[f"{name}, reranker's first code when confident (by fold)"] = comb.eq(dev)
        for th in KEEP_FIRST:
            comb = pick.where(first["score"].lt(th), first["loinc"])
            ab = comb.isna() | comb.eq(ABSTAIN)
            by_score.append({"run": name, "first code's score": f"keep the first code from {th}",
                             "n": len(dev), "right": int(comb.eq(dev).sum()),
                             "right share": round(float(comb.eq(dev).mean()), 4),
                             "abstained share": round(float(ab.mean()), 4),
                             "precision when answering": round(float(comb.eq(dev)[~ab].mean()), 4)})
    by_score = pd.DataFrame(by_score)
    right.update(combined)
    pairs = []
    for a, b in combinations(right, 2):
        only_a = int((right[a] & ~right[b]).sum())
        only_b = int((right[b] & ~right[a]).sum())
        pairs.append({"run A": a, "run B": b, "right A": int(right[a].sum()),
                      "right B": int(right[b].sum()), "only A right": only_a,
                      "only B right": only_b, "both right": int((right[a] & right[b]).sum()),
                      "p (exact sign test)": round(sign_test(only_a, only_b), 4)})
    args.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / f"prompt_runs{suffix}.tsv", sep="\t", index=False)
    pd.DataFrame(pairs).to_csv(args.out / f"prompt_runs_pairs{suffix}.tsv", sep="\t", index=False)
    by_score.to_csv(args.out / f"prompt_runs_by_score{suffix}.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(res.drop(columns=["outcomes"]).to_string(index=False))
    print()
    print(pd.DataFrame(pairs).to_string(index=False))
    print()
    print(by_score.to_string(index=False))


if __name__ == "__main__":
    main()
