"""Set an LLM rerun (tools/dictionary/run_llm.sh) beside the saved gemma4:31b runs.

For each part (dev, test) and each prompt the rerun covers, on the items the rerun
asked (all of them, or a SAMPLE):
  right_first   share of the items whose answer is the curated code, saved vs rerun
  abstained     share answered ABSTAIN, saved vs rerun
  same_answer   share where the rerun gave the saved answer (the same code, or ABSTAIN
                both times)
After a full rerun it also sets the rerun's dev/test table
(results/dictionary_apply/ablation_rerun/ablation_by_split.tsv) beside the saved one,
which adds the keep-first runs, the main result among them.

Writes results/llm_rerun_comparison.tsv. It informs and does not fail: an LLM run is
not repeated exactly by another run even at temperature 0 (docs/local_llm.md), so
close numbers, not identical ones, are what a successful rerun looks like.

    python tools/reproduction/compare_llm.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dictionary"))
from ablation_runs import _run_files  # noqa: E402  (tools/dictionary is not a package)

from lablink.adjudicate import ABSTAIN  # noqa: E402
from lablink.cli import _load_items_and_queries  # noqa: E402

PARTS = {"dev": "runs", "test": "runs_test"}
TABLE_COLUMNS = ["recall@1", "abstention_rate", "precision_answered"]


def first_answers(path: Path) -> pd.Series:
    """query_idx -> the run's rank-1 code (ABSTAIN included)."""
    table = pd.read_parquet(path)
    return table[table["rank"].eq(1)].set_index("query_idx")["loinc"].astype(str)


def compare_runs(saved: pd.Series, rerun: pd.Series, gold: pd.Series) -> dict:
    """Saved and rerun answers on the scorable items the rerun asked."""
    items = rerun.index.intersection(gold.dropna().index)
    s, r, g = saved.reindex(items), rerun.reindex(items), gold.reindex(items)
    return {
        "n_items": len(items),
        "right_first_saved": float(s.eq(g).mean()), "right_first_rerun": float(r.eq(g).mean()),
        "abstained_saved": float(s.eq(ABSTAIN).mean()),
        "abstained_rerun": float(r.eq(ABSTAIN).mean()),
        "same_answer": float(s.eq(r).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--saved", type=Path, default=Path("results/dictionary_apply/llm_prompt"))
    ap.add_argument("--rerun", type=Path, default=Path("results/dictionary_apply/llm_rerun"))
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/llm_rerun_comparison.tsv"))
    args = ap.parse_args()

    _, _, gold, _ = _load_items_and_queries(args.data_dir)
    rows = []
    for part, sub in PARTS.items():
        saved, rerun = _run_files(args.saved / sub), _run_files(args.rerun / sub)
        for tag, (path, record) in rerun.items():
            if tag not in saved:
                continue
            rows.append({"part": part, "prompt": tag, "model_saved": saved[tag][1]["model"],
                         "model_rerun": record["model"],
                         **compare_runs(first_answers(saved[tag][0]), first_answers(path), gold)})
    if not rows:
        raise SystemExit(f"no rerun to compare in {args.rerun}")
    table = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, sep="\t", index=False)
    pd.set_option("display.width", 200)
    print("\nLLM rerun beside the saved runs, on the items the rerun asked:")
    print(table.round(3).to_string(index=False))

    ablation = Path("results/dictionary_apply")
    new = ablation / "ablation_rerun/ablation_by_split.tsv"
    if new.exists():
        old = pd.read_csv(ablation / "ablation/ablation_by_split.tsv", sep="\t")
        both = old.merge(pd.read_csv(new, sep="\t"), on=["run", "part"],
                         suffixes=("_saved", "_rerun"))
        both = both[both["run"].str.startswith("adjudicate") & both["part"].isin(["dev", "test"])]
        cols = ["run", "part"] + [f"{c}_{w}" for c in TABLE_COLUMNS for w in ("saved", "rerun")]
        print("\nDev/test table, saved vs rerun (keep-first runs included; the main result is "
              "adjudicate_local_gemma4-31b_final_plain_nonotes_keepfirst):")
        print(both[cols].round(3).to_string(index=False))
    print(f"\nwrote {args.out}. LLM runs repeat closely, not exactly (docs/local_llm.md).")


if __name__ == "__main__":
    main()
