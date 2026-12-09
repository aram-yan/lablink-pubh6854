"""Fetch and load the two public inputs: MIMIC-IV demo d_labitems and the
curated MIMIC -> LOINC mapping (gold standard). The LOINC table itself is
licensed and is handled in catalog.py from a user-supplied local file.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import requests

DEMO_LABITEMS_URL = "https://physionet.org/files/mimic-iv-demo/2.2/hosp/d_labitems.csv.gz"
# Every reported result was scored against the gold file as it was at this
# mimic-code commit (2023-12-18). Upstream commit 33b7cf4 (2026-11-23) later
# corrected three spreadsheet-mangled codes; fetching from `main` would give
# a different gold file, so the URL is pinned and the download hash-checked.
MIMIC_CODE_COMMIT = "9d2d4dc6cbd40cf353de6e4dee6dfaae084b31a8"
GOLD_URL = (
    f"https://raw.githubusercontent.com/MIT-LCP/mimic-code/{MIMIC_CODE_COMMIT}/"
    "mimic-iv/mapping/d_labitems_to_loinc.csv"
)
SHA256 = {
    "d_labitems.csv.gz": "72ea5f020469fd24543bd98ab3bd0a4f645a5a4b7802d9d52af20d736f9d76db",
    "d_labitems_to_loinc.csv": "f7ef583bb2669cbf8f450e1b629dd83161c1d3f2f3ebe6abd2ff8111570e86b8",
}
GOLD_ITEMID_COL = "itemid (omop_source_code)"  # yes, that is the real header


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha256(path: Path, expected: str | None) -> None:
    """Raise ValueError when *path* is not the pinned version of the file."""
    if expected is None:
        return
    got = sha256(path)
    if got != expected:
        raise ValueError(
            f"{path} is not the version the results were computed on "
            f"(sha256 {got}, expected {expected}); delete it and run `lablink fetch` again"
        )


def download(url: str, dest: Path, overwrite: bool = False, expected_sha256: str | None = None
             ) -> Path:
    """Stream *url* to *dest*; skip if it already exists unless overwrite.

    With *expected_sha256*, an existing file and a new download are both
    checked; a download that does not match is removed before raising.
    """
    dest = Path(dest)
    if dest.exists() and not overwrite:
        check_sha256(dest, expected_sha256)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
    try:
        check_sha256(part, expected_sha256)
    except ValueError:
        part.unlink()
        raise
    part.replace(dest)
    return dest


def fetch_all(raw_dir: Path) -> dict[str, Path]:
    """Download d_labitems.csv.gz and the pinned gold mapping into raw_dir, hash-checked."""
    raw_dir = Path(raw_dir)
    return {
        "labitems": download(DEMO_LABITEMS_URL, raw_dir / "d_labitems.csv.gz",
                             expected_sha256=SHA256["d_labitems.csv.gz"]),
        "gold": download(GOLD_URL, raw_dir / "d_labitems_to_loinc.csv",
                         expected_sha256=SHA256["d_labitems_to_loinc.csv"]),
    }


def load_labitems(path: Path) -> pd.DataFrame:
    """One row per lab item: itemid, label, fluid, category."""
    df = pd.read_csv(path)
    expected = {"itemid", "label", "fluid", "category"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"d_labitems is missing columns {sorted(missing)}")
    if not df["itemid"].is_unique:
        raise ValueError("itemid must be unique in d_labitems")
    return df


def load_gold(path: Path) -> pd.DataFrame:
    """Gold mapping reduced to itemid, loinc (NaN when the curators left it blank).

    Only LOINC-vocabulary rows are kept; the file is all LOINC today but the
    filter protects against future additions.
    """
    g = pd.read_csv(path)
    if GOLD_ITEMID_COL not in g.columns:
        raise ValueError(f"gold file lacks column {GOLD_ITEMID_COL!r}")
    g = g.rename(columns={GOLD_ITEMID_COL: "itemid"})
    g = g[g["omop_vocabulary_id"].eq("LOINC") | g["omop_vocabulary_id"].isna()]
    out = g[["itemid", "omop_concept_code", "omop_concept_name"]].rename(
        columns={"omop_concept_code": "loinc", "omop_concept_name": "loinc_name"}
    )
    if not out["itemid"].is_unique:
        raise ValueError("gold mapping has duplicate itemids")
    return out.reset_index(drop=True)


def coverage(labitems: pd.DataFrame, gold: pd.DataFrame) -> dict[str, int]:
    """How many demo items can be scored: present in gold with a LOINC code."""
    m = labitems.merge(gold, on="itemid", how="left", indicator=True, validate="one_to_one")
    in_gold = m["_merge"].eq("both")
    has_code = in_gold & m["loinc"].notna()
    return {
        "n_items": int(len(m)),
        "n_in_gold": int(in_gold.sum()),
        "n_with_loinc": int(has_code.sum()),
        "n_in_gold_without_loinc": int((in_gold & ~has_code).sum()),
        "n_absent_from_gold": int((~in_gold).sum()),
    }


def gold_series(labitems: pd.DataFrame, gold: pd.DataFrame) -> pd.Series:
    """Gold LOINC per query_idx (= row position in *labitems*); NaN when unscorable.

    This is the Series `evaluate.precision_at_k` expects: the candidate tables
    number queries by their position in d_labitems, not by itemid.
    """
    m = labitems[["itemid"]].merge(
        gold[["itemid", "loinc"]], on="itemid", how="left", validate="one_to_one"
    )
    return pd.Series(
        m["loinc"].to_numpy(), index=pd.RangeIndex(len(m), name="query_idx"), name="gold"
    )
