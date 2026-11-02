"""Fetch and load the two public inputs: MIMIC-IV demo d_labitems and the
curated MIMIC -> LOINC mapping (gold standard). The LOINC table itself is
licensed and is handled in catalog.py from a user-supplied local file.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

DEMO_LABITEMS_URL = "https://physionet.org/files/mimic-iv-demo/2.2/hosp/d_labitems.csv.gz"
GOLD_URL = (
    "https://raw.githubusercontent.com/MIT-LCP/mimic-code/main/"
    "mimic-iv/mapping/d_labitems_to_loinc.csv"
)
GOLD_ITEMID_COL = "itemid (omop_source_code)"  # yes, that is the real header


def download(url: str, dest: Path, overwrite: bool = False) -> Path:
    """Stream *url* to *dest*; skip if it already exists unless overwrite."""
    dest = Path(dest)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
    return dest


def fetch_all(raw_dir: Path) -> dict[str, Path]:
    """Download d_labitems.csv.gz and the gold mapping into raw_dir."""
    raw_dir = Path(raw_dir)
    return {
        "labitems": download(DEMO_LABITEMS_URL, raw_dir / "d_labitems.csv.gz"),
        "gold": download(GOLD_URL, raw_dir / "d_labitems_to_loinc.csv"),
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
