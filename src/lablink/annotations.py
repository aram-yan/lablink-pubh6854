"""Checks for the hand-made error labels in annotations/ (issue #1).

The labels are made in the browser labelling tool (tools/labeling/) and
synced from its database into two TSV files: the main labels, one row per
queue item, and the calibration labels, one row per calibration item and
reviewer. These checks run before either file is committed and before any
count from them goes into the report.
"""
from __future__ import annotations

import itertools
import json
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from lablink.evaluate import ERROR_REPORT_COLUMNS

ERROR_CATEGORIES = (
    "cryptic", "specimen", "synonym", "axis", "not_in_catalog", "gold_doubtful", "unclear",
)
LABEL_COLUMNS = ERROR_REPORT_COLUMNS + ["error_category", "note", "reviewer", "labelled_at"]
CALIBRATION_COLUMNS = ["itemid", "reviewer", "error_category", "note", "labelled_at"]


def read_tsv(path: Path) -> pd.DataFrame:
    """An annotation TSV as text, so blank cells stay blank and nothing is coerced."""
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def queue_itemids(path: Path) -> list[int]:
    """itemids of the labelling queue, from labeling_queue.json or the errors TSV behind it."""
    if path.suffix == ".json":
        return [int(r["itemid"]) for r in json.loads(path.read_text(encoding="utf-8"))["items"]]
    return pd.read_csv(path, sep="\t", usecols=["itemid"])["itemid"].astype(int).tolist()


def _head(values: list, n: int = 5) -> str:
    return ", ".join(map(str, values[:n])) + (", ..." if len(values) > n else "")


def _categories(table: pd.DataFrame) -> pd.Series:
    return table["error_category"].str.strip()


def _structure(table: pd.DataFrame, columns: list[str]) -> tuple[list[str], pd.Series | None]:
    """Missing columns, non-numeric itemids and unknown categories; plus the itemids.

    The itemids are None when columns are missing, since nothing else can be checked.
    """
    missing = [c for c in columns if c not in table.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"], None
    problems = []
    ids = pd.to_numeric(table["itemid"], errors="coerce")
    if ids.isna().any():
        problems.append(f"{int(ids.isna().sum())} rows have no numeric itemid")
    cats = _categories(table)
    unknown = sorted(set(cats[cats.ne("")]) - set(ERROR_CATEGORIES))
    if unknown:
        problems.append(f"error_category outside the allowed set: {', '.join(unknown)}")
    return problems, ids


def check_labels(labels: pd.DataFrame, expected: Iterable[int]) -> list[str]:
    """Problems that make the main label file unusable; an empty list when it is fine.

    The file needs LABEL_COLUMNS, exactly one row per queue itemid, and an
    error_category that is blank (not labelled yet) or one of ERROR_CATEGORIES.
    """
    problems, ids = _structure(labels, LABEL_COLUMNS)
    if ids is None:
        return problems
    ids = ids.dropna().astype(int)
    dup = sorted(ids[ids.duplicated()].unique().tolist())
    if dup:
        problems.append(f"{len(dup)} itemids appear more than once: {_head(dup)}")
    expected = set(expected)
    absent = sorted(expected - set(ids))
    if absent:
        problems.append(f"{len(absent)} queue itemids have no row: {_head(absent)}")
    extra = sorted(set(ids) - expected)
    if extra:
        problems.append(f"{len(extra)} rows are not in the queue: {_head(extra)}")
    return problems


def check_calibration(calib: pd.DataFrame, calibration_ids: Iterable[int]) -> list[str]:
    """Problems in the calibration file: one row per (itemid, reviewer), calibration items only."""
    problems, ids = _structure(calib, CALIBRATION_COLUMNS)
    if ids is None:
        return problems
    pairs = calib.assign(itemid=ids)[["itemid", "reviewer"]].dropna()
    dup = pairs[pairs.duplicated()]
    if len(dup):
        shown = [f"{int(r.itemid)}/{r.reviewer}" for r in dup.itertuples(index=False)]
        problems.append(
            f"{len(dup)} (itemid, reviewer) pairs appear more than once: {_head(shown)}"
        )
    outside = sorted(set(ids.dropna().astype(int)) - set(calibration_ids))
    if outside:
        problems.append(f"{len(outside)} itemids are not calibration items: {_head(outside)}")
    return problems


def category_counts(labels: pd.DataFrame) -> pd.DataFrame:
    """category, n and share of the labelled rows, every allowed category in a fixed order."""
    cats = _categories(labels)
    labelled = cats[cats.ne("")]
    n = labelled.value_counts().reindex(list(ERROR_CATEGORIES), fill_value=0)
    out = n.rename_axis("category").reset_index(name="n")
    out["share"] = out["n"] / len(labelled) if len(labelled) else float("nan")
    return out


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for two raters' labels on the same items (aligned Series)."""
    observed = float((a.to_numpy() == b.to_numpy()).mean())
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    expected = float((pa * pb.reindex(pa.index, fill_value=0)).sum())
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def agreement(calib: pd.DataFrame, calibration_ids: Iterable[int]) -> list[dict]:
    """Agreement between each pair of reviewers on the calibration items both labelled.

    One dict per reviewer pair with n (items both labelled), n_agree, the
    agreement rate and Cohen's kappa; empty with fewer than two reviewers.
    Blank categories and items outside the calibration set are ignored.
    """
    rows = calib.assign(itemid=pd.to_numeric(calib["itemid"], errors="coerce"),
                        error_category=_categories(calib))
    rows = rows[
        rows["error_category"].ne("")
        & rows["reviewer"].str.strip().ne("")
        & rows["itemid"].isin(set(calibration_ids))
    ]
    if rows.empty:
        return []
    wide = rows.pivot_table(
        index="itemid", columns="reviewer", values="error_category", aggfunc="first"
    )
    out = []
    for a, b in itertools.combinations(sorted(wide.columns), 2):
        both = wide[[a, b]].dropna()
        n_agree = int((both[a] == both[b]).sum())
        out.append({
            "reviewer_a": a,
            "reviewer_b": b,
            "n": int(len(both)),
            "n_agree": n_agree,
            "agreement": n_agree / len(both) if len(both) else float("nan"),
            "kappa": cohen_kappa(both[a], both[b]) if len(both) else float("nan"),
        })
    return out
