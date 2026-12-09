"""Exceptions to the blood default: analytes industry measures mostly, or often, outside blood.

From the LOINC table only (COMMON_TEST_RANK), see lablink.specimen.usage_profile.
Writes specimen_exceptions.tsv (LOINC-derived, git-ignored) to --out and
prints the most used "not blood" and "split" analytes. With --data-dir, also
checks the verdicts on dev items whose label names no specimen: does the
gold code's specimen agree with its analyte's verdict? (Dev items only.)
With --review-out, also writes specimen_defaults.tsv there: the rows the
"Specimen defaults" tab of `lablink dictionary-review` shows (LOINC-derived,
git-ignored too).

    PYTHONPATH=src python tools/loinc_families/specimen_exceptions.py \
        --index results/loinc_families/loinc_index.parquet --out results/loinc_families \
        --data-dir /path/to/lablink/data --review-out results/dictionary
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import specimen as sp


def write_review(rows: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_csv(folder / "specimen_defaults.tsv", sep="\t", index=False)
    print(f"\nreview rows -> {folder / 'specimen_defaults.tsv'}:",
          rows["priority"].value_counts().to_dict())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--index", type=Path,
                    default=Path("results/loinc_families/loinc_index.parquet"))
    ap.add_argument("--out", type=Path, default=Path("results/loinc_families"))
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--show", type=int, default=40)
    ap.add_argument("--review-out", type=Path, default=None,
                    help="folder of the dictionary review; writes specimen_defaults.tsv")
    args = ap.parse_args()

    table = pd.read_parquet(args.index)
    prof = sp.usage_profile(table)
    prof["usage_weight"] = 1.0 / prof["best_rank"]
    prof = prof.sort_values("best_rank")
    prof.to_csv(args.out / "specimen_exceptions.tsv", sep="\t")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    cols = ["best_rank", "best_system", "usage_non_blood", "codes_any_role",
            "code_share_non_blood", "usual_non_blood"]
    ranked = prof[prof["best_rank"].notna()]
    print("verdicts among analytes with a ranked code:", ranked["default"].value_counts().to_dict())
    print("verdicts among the 300 most used analytes:",
          ranked.head(300)["default"].value_counts().to_dict())
    for verdict in ("not blood", "split"):
        print(f"\n== {verdict}: most used first")
        print(ranked[ranked["default"].eq(verdict)][cols].head(args.show).round(2).to_string())
    print("\ncreatinine:", prof.loc["creatinine", cols].to_dict())

    if args.data_dir is None:
        if args.review_out:
            write_review(sp.review_rows(prof), args.review_out)
        return
    from lablink import split as split_mod
    from lablink.cli import _load_items_and_queries

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    ix = table.set_index("LOINC_NUM")
    d = items.loc[dev.index, ["label", "fluid"]].assign(gold=dev)
    d = d[[not sp.names_specimen(lab) for lab in d["label"]]]
    d["gold_class"] = d["gold"].map(ix["SYSTEM"]).map(sp.specimen_class)
    d["verdict"] = d["gold"].map(ix["COMPONENT"]).map(sp.analyte_root) \
        .map(prof["default"]).fillna("unknown").replace("", "unknown")
    d["gold_in_blood"] = d["gold_class"].eq("blood")
    if args.review_out:
        d["root"] = d["gold"].map(ix["COMPONENT"]).map(sp.analyte_root)
        d["gold_system"] = d["gold"].map(ix["SYSTEM"])
        write_review(sp.review_rows(prof, sp.dev_summary(d)), args.review_out)
    check = d.groupby("verdict").agg(items=("gold", "size"),
                                     gold_in_blood=("gold_in_blood", "mean"))
    check.to_csv(args.out / "specimen_exceptions_dev_check.tsv", sep="\t")
    print("\ndev items whose label names no specimen, by the verdict for their gold analyte:")
    print(check.round(3).to_string())
    print("\nfluid of those items, by verdict:")
    print(pd.crosstab(d["verdict"], d["fluid"]).to_string())


if __name__ == "__main__":
    main()
