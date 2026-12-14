"""Write the committed reproduction package from a full results folder.

Run once by the authors, with the LOINC release and every run in results/.
It writes reproduction/, which lets someone without a LOINC licence or a GPU
recompute every reported number (see reproduction/README.md):

  tables/    per-item outputs of each stage, as saved by the runs:
             candidates_<run>.parquet (query_idx, rank, LOINC code, score; for
             LLM runs the chosen code and outcome) with its metrics_<run>.json.
             No LOINC names; the LLM's free-text rationale and raw reply are
             blanked (they can quote LOINC names); absolute paths in the run
             records are cut to the file name.
  catalog_codes_<release>.parquet
             the LOINC codes of the lab catalog, codes only, for the recall
             ceiling and the "gold in catalog" column of the error tables; the
             file name records the LOINC release (the report cites it).
  expected/  the result files the reported numbers were read from, as the
             original runs wrote them (LOINC name columns dropped). The
             reproduction rebuilds these and compares (compare.py).

Paths inside tables/ and expected/ mirror results/, so restoring is a copy.

    python tools/reproduction/export_tables.py \\
        --results results --final-results results --loinc-release Loinc_2.83 \\
        --out reproduction
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

# LLM free text: can quote LOINC long names, and no score reads it
TEXT_COLUMNS = ("rationale", "raw_response", "raw")
NAME_COLUMNS = ("gold_name", "top1_name")
FINAL_LISTS = ("candidates_final_dict_crossfit_dev.parquet", "candidates_final_dict_test.parquet")

# result files that reported numbers are read from (report, class page, notebooks)
EXPECTED_MAIN = (
    "coverage.json", "ablation.tsv", "ablation_by_split.tsv", "recall_ceiling.json",
    "rerank_movement.json", "confidence_rerank.tsv", "confidence_rerank_hybrid.tsv",
    "errors_retrieval.tsv", "errors_rerank.tsv", "annotation_check.json",
    "checkpoint_routing_dev.tsv", "local_sample_comparison.tsv", "local_sample_pairs.tsv",
    "threshold_curve.tsv", "threshold_rerank_hybrid.json", "error_categories_by_stage.tsv",
    "leak_audit.json",
)
EXPECTED_FINAL_DIR = "dictionary_apply/ablation"
# report inputs that need the LOINC release to recompute: restored without it
REPORT_TABLES = [f"dictionary_apply/llm_prompt/prompt_runs{kind}{part}.tsv"
                 for kind in ("", "_pairs", "_by_score") for part in ("", "_test")]
DICTIONARY = "dictionary/approved.tsv"  # only its `kind` column: the rows quote LOINC


def _scrub(value):
    """Absolute paths in a run record -> file name (they name the authors' machines)."""
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, str) and value.startswith("/"):
        return Path(value).name
    return value


def copy_record(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(src.read_text())
    dest.write_text(json.dumps(_scrub(record), indent=2) + "\n")


def copy_table(src: Path, dest: Path) -> None:
    table = pd.read_parquet(src)
    for col in TEXT_COLUMNS:
        if col in table:
            table[col] = ""
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(dest, index=False)


def copy_runs(src_dir: Path, dest_dir: Path) -> int:
    """Every candidates_<run>.parquet in src_dir with its metrics_<run>.json."""
    n = 0
    for table in sorted(src_dir.glob("candidates_*.parquet")):
        run = table.stem.removeprefix("candidates_")
        copy_table(table, dest_dir / table.name)
        record = src_dir / f"metrics_{run}.json"
        if record.exists():
            copy_record(record, dest_dir / record.name)
        n += 1
    return n


def copy_expected(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".json":
        copy_record(src, dest)
    elif src.suffix == ".tsv":
        table = pd.read_csv(src, sep="\t", dtype=str, keep_default_na=False)
        table.drop(columns=[c for c in NAME_COLUMNS if c in table]).to_csv(
            dest, sep="\t", index=False)
    else:
        shutil.copyfile(src, dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"),
                    help="results folder of the main pipeline runs")
    ap.add_argument("--final-results", type=Path, default=Path("results"),
                    help="results folder holding dictionary_apply/ (the final lists and LLM runs)")
    ap.add_argument("--catalog", type=Path, default=Path("data/processed/loinc_catalog.parquet"))
    ap.add_argument("--loinc-release", required=True,
                    help="name of the LOINC release the catalog was built from, e.g. Loinc_2.83")
    ap.add_argument("--out", type=Path, default=Path("reproduction"))
    args = ap.parse_args()

    tables, expected = args.out / "tables", args.out / "expected"
    for folder in (tables, expected):
        if folder.exists():
            shutil.rmtree(folder)

    n = copy_runs(args.results, tables)
    prompt = args.final_results / "dictionary_apply/llm_prompt"
    for name in FINAL_LISTS:
        copy_table(prompt / name, tables / "dictionary_apply/llm_prompt" / name)
    for sub in ("runs", "runs_test"):
        n += copy_runs(prompt / sub, tables / "dictionary_apply/llm_prompt" / sub)
    print(f"{n} runs and {len(FINAL_LISTS)} final lists -> {tables}")

    codes = pd.read_parquet(args.catalog, columns=["loinc"]).sort_values("loinc")
    codes_path = args.out / f"catalog_codes_{args.loinc_release}.parquet"
    codes.to_parquet(codes_path, index=False)
    print(f"{len(codes)} catalog codes -> {codes_path}")

    for name in EXPECTED_MAIN:
        copy_expected(args.results / name, expected / name)
    final = args.final_results / EXPECTED_FINAL_DIR
    copy_expected(final / "ablation_by_split.tsv", expected / EXPECTED_FINAL_DIR /
                  "ablation_by_split.tsv")
    for record in sorted(final.glob("metrics_*.json")):
        copy_expected(record, expected / EXPECTED_FINAL_DIR / record.name)
    for name in REPORT_TABLES:
        copy_expected(args.final_results / name, expected / name)
        copy_expected(args.final_results / name, tables / name)
    kinds = pd.read_csv(args.final_results / DICTIONARY, sep="\t", usecols=["kind"])
    for folder in (expected, tables):
        (folder / DICTIONARY).parent.mkdir(parents=True, exist_ok=True)
        kinds.to_csv(folder / DICTIONARY, sep="\t", index=False)
    print(f"reference results -> {expected}")


if __name__ == "__main__":
    main()
