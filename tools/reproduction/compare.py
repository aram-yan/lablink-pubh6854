"""Compare the rebuilt result files with the reference copies in reproduction/expected/.

Every file under reproduction/expected/ is looked up at the same path under
results/. JSON values are compared key by key, TSV files cell by cell on the
columns both files have (rows matched in order, or after sorting when the
order differs). Numbers must agree to a relative 1e-6 or an absolute 1e-5:
model scores are float32 and move in the sixth or seventh digit with another
torch version, while one item of the 1,373 moves a rate by about 7e-4. Run
times (`seconds`) are not compared. Writes
results/reproduction_check.json and exits with status 1 when a file differs
or is missing.

Some parts need the LOINC release and are left out of the check when the run
had no LOINC zip (`--no-loinc`): the prompt check of leak_audit.json (it rebuilds
the LLM prompts, which quote LOINC names), the recall ceiling's breakdown of
absent codes by LOINC status, the approved dictionary and the tables of the LLM
runs that the report reads (restored from saved copies in that mode).

    python tools/reproduction/compare.py [--no-loinc]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

REL_TOL = 1e-6
ABS_TOL = 1e-5
# recomputed only with the LOINC release (near codes come from LOINC's hierarchy, the
# dictionary rows from its names); without it reproduce.sh restores saved copies
NEEDS_LOINC_FILES = {"dictionary/approved.tsv"} | {
    f"dictionary_apply/llm_prompt/prompt_runs{kind}{part}.tsv"
    for kind in ("", "_pairs", "_by_score") for part in ("", "_test")}
NEEDS_LOINC_KEYS = {"absent_by_status_classtype", "n_absent_not_in_loinc_release", "prompts"}
# where the run looked things up on the authors' machines, not a result
IGNORED_KEYS = {"catalog", "loinc_table", "input", "split", "candidates", "sources"}
IGNORED_COLUMNS = {"seconds"}  # run time, not a result


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)
    return a == b


def compare_json(expected: dict, got: dict, skip: set[str], path: str = "") -> list[str]:
    diffs = []
    for key, want in expected.items():
        where = f"{path}{key}"
        if key in skip or key in IGNORED_KEYS:
            continue
        if key not in got:
            diffs.append(f"{where}: missing")
        elif isinstance(want, dict) and isinstance(got[key], dict):
            diffs += compare_json(want, got[key], skip, where + ".")
        elif isinstance(want, list) and isinstance(got[key], list):
            if len(want) != len(got[key]) or not all(
                    (compare_json(w, g, skip, where + ".") == [] if isinstance(w, dict)
                     else _same(w, g)) for w, g in zip(want, got[key], strict=True)):
                diffs.append(f"{where}: {want!r} != {got[key]!r}")
        elif not _same(want, got[key]):
            diffs.append(f"{where}: expected {want!r}, got {got[key]!r}")
    return diffs


def _column_diffs(want: pd.Series, got: pd.Series) -> int:
    """Cells that differ: numbers to REL_TOL, everything else as text (blank == NaN)."""
    w_num, g_num = pd.to_numeric(want, errors="coerce"), pd.to_numeric(got, errors="coerce")
    numeric = want.ne("") & w_num.notna()
    both_blank = want.isin(["", "nan", "NaN", "<NA>"]) & got.isin(["", "nan", "NaN", "<NA>"])
    close = (w_num - g_num).abs() <= (REL_TOL * w_num.abs()).clip(lower=ABS_TOL)
    same = both_blank | (numeric & close) | (~numeric & want.eq(got))
    return int((~same).sum())


def compare_tsv(expected: Path, got: Path) -> list[str]:
    want = pd.read_csv(expected, sep="\t", dtype=str, keep_default_na=False)
    have = pd.read_csv(got, sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in want.columns if c not in have.columns]
    if missing:
        return [f"columns missing: {missing}"]
    keep = [c for c in want.columns if c not in IGNORED_COLUMNS]
    want, have = want[keep], have[keep]
    if len(want) != len(have):
        return [f"{len(have)} rows, expected {len(want)}"]

    def diffs(w: pd.DataFrame, h: pd.DataFrame) -> dict[str, int]:
        w, h = w.reset_index(drop=True), h.reset_index(drop=True)
        out = {c: _column_diffs(w[c], h[c]) for c in w.columns}
        return {c: n for c, n in out.items() if n}

    found = diffs(want, have)
    if found:  # same rows in another order?
        keys = list(want.columns)
        found = diffs(want.sort_values(keys), have.sort_values(keys))
    return [f"column {c}: {n} cells differ" for c, n in found.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--expected", type=Path, default=Path("reproduction/expected"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--no-loinc", action="store_true",
                    help="the run had no LOINC release: skip the parts that need it")
    args = ap.parse_args()

    report, failed = {}, 0
    for ref in sorted(p for p in args.expected.rglob("*") if p.is_file()):
        rel = ref.relative_to(args.expected).as_posix()
        got = args.results / rel
        if args.no_loinc and rel in NEEDS_LOINC_FILES:
            status, notes = "skipped (needs the LOINC release)", []
        elif not got.exists():
            status, notes = "MISSING", [f"{got} was not written"]
        else:
            if ref.suffix == ".json":
                skip = NEEDS_LOINC_KEYS if args.no_loinc else set()
                notes = compare_json(json.loads(ref.read_text()), json.loads(got.read_text()),
                                     skip)
            else:
                notes = compare_tsv(ref, got)
            status = "DIFFERS" if notes else "same"
        failed += status in ("MISSING", "DIFFERS")
        report[rel] = {"status": status, "notes": notes}
        print(f"{status:>34}  {rel}")
        for note in notes[:5]:
            print(f"{'':>36}{note}")

    out = args.results / "reproduction_check.json"
    out.write_text(json.dumps({"files": report, "n_failed": failed}, indent=2) + "\n")
    print(f"\n{len(report) - failed} of {len(report)} reference files reproduced; wrote {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
