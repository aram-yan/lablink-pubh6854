"""Top-1 accuracy by kind of item, for the three query settings of the specimen-rule runs.

Reads the specimen_rule_by_item.tsv files that specimen_rule_experiment.py
wrote for each candidate set (dev items only) and splits the items:

- blood, label silent: fluid Blood (or the generic "Fluid") and no specimen
  in the label; Aram's rule says blood, serum or plasma, which is right here;
- label names a specimen ("Sodium, Urine", "Glucose, Whole Blood");
- other fluid, label silent: the specimen is only in MIMIC's fluid column,
  so a label-only query cannot know it and the rule's blood default is wrong.

    PYTHONPATH=src python tools/family_retrieval/label_only_breakdown.py \
        --with-fluid results/family_retrieval --label-only results/label_only/plain \
        --label-rule results/label_only/rule_query --out results/label_only
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import specimen as sp

# (setting, by-item column) pairs worth comparing; columns are "top1 ok: <variant>"
_LABEL_ONLY = ["no within-concept reorder", "label only: learned (no groups)",
               "label only: rule", "label only: rule with exceptions",
               "learned, label only: without the rule", "learned, label only: with the rule",
               "learned, label only: with the rule and exceptions"]
SHOWN = {
    "with fluid": ["no within-concept reorder", "learned (fluid|category)",
                   "rule (label, fluid)", "rule with exceptions (label, fluid)",
                   "learned, label, fluid, category: without the rule",
                   "learned, label, fluid, category: with the rule and exceptions"],
    "label only": _LABEL_ONLY,
    "label + rule in query": _LABEL_ONLY,
}


def kind(label: str, fluid: str) -> str:
    if sp.names_specimen(label):
        return "label names a specimen"
    if str(fluid).strip().lower() in ("blood", "fluid"):
        return "blood, label silent"
    return "other fluid, label silent"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--with-fluid", type=Path, required=True)
    ap.add_argument("--label-only", type=Path, required=True)
    ap.add_argument("--label-rule", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/label_only"))
    args = ap.parse_args()

    folders = {"with fluid": args.with_fluid, "label only": args.label_only,
               "label + rule in query": args.label_rule}
    rows = []
    for setting, folder in folders.items():
        b = pd.read_csv(folder / "specimen_rule_by_item.tsv", sep="\t", index_col=0)
        b["kind"] = [kind(lab, fl) for lab, fl in zip(b["label"], b["fluid"], strict=True)]
        for variant in SHOWN[setting]:
            ok = b[f"top1 ok: {variant}"].astype(bool)
            row = {"setting": setting, "variant": variant, "all": round(ok.mean(), 3)}
            for k, g in ok.groupby(b["kind"]):
                row[f"{k} (n={len(g)})"] = round(g.mean(), 3)
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(args.out / "label_only_breakdown.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
