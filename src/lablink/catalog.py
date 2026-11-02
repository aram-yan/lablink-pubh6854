"""Stage 2: build the local LOINC catalog from the user-downloaded LOINC table.

LOINC is free with registration but may not be redistributed, so this module
reads `Loinc.csv` from the LOINC zip the user places in data/raw/ and writes a
reduced Parquet catalog to data/processed/. Nothing LOINC-derived is committed.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

# Columns of Loinc.csv that the pipeline uses (LOINC table release format).
KEEP = [
    "LOINC_NUM", "COMPONENT", "PROPERTY", "TIME_ASPCT", "SYSTEM", "SCALE_TYP",
    "METHOD_TYP", "CLASS", "CLASSTYPE", "LONG_COMMON_NAME", "SHORTNAME", "STATUS",
]
LAB_CLASSTYPE = "1"  # 1 = laboratory class, 2 = clinical, 3 = claims, 4 = surveys


def find_loinc_member(names: list[str]) -> str:
    """Pick the main table inside a LOINC release zip.

    A release contains more than one file called Loinc.csv (for example
    AccessoryFiles/PanelsAndForms/Loinc.csv), so the match is on the
    LoincTable/ folder, not on the file name alone.
    """
    preferred = [n for n in names if n.lower().replace("\\", "/").endswith("loinctable/loinc.csv")]
    if preferred:
        return preferred[0]
    fallback = [n for n in names if n.lower().endswith("loinc.csv")]
    if len(fallback) == 1:
        return fallback[0]
    raise ValueError(f"cannot identify LoincTable/Loinc.csv in zip; candidates: {fallback}")


def read_loinc_table(source: Path) -> pd.DataFrame:
    """Read Loinc.csv from a .zip release or a bare .csv path."""
    source = Path(source)
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            member = find_loinc_member(zf.namelist())
            with zf.open(member) as fh:
                df = pd.read_csv(fh, dtype=str, low_memory=False)
    else:
        df = pd.read_csv(source, dtype=str, low_memory=False)
    missing = set(KEEP) - set(df.columns)
    if missing:
        raise ValueError(f"Loinc.csv lacks expected columns {sorted(missing)}")
    return df[KEEP]


def build_catalog(loinc: pd.DataFrame, active_only: bool = True) -> pd.DataFrame:
    """Lab-class LOINC codes with one text field for embedding."""
    cat = loinc[loinc["CLASSTYPE"].astype(str).eq(LAB_CLASSTYPE)].copy()
    if active_only:
        cat = cat[cat["STATUS"].eq("ACTIVE")]
    cat["catalog_text"] = (
        cat["LONG_COMMON_NAME"].fillna("")
        + " | " + cat["COMPONENT"].fillna("")
        + " | " + cat["SYSTEM"].fillna("")
        + " | " + cat["PROPERTY"].fillna("")
    ).str.strip()
    cat = cat.rename(columns={"LOINC_NUM": "loinc"}).reset_index(drop=True)
    if not cat["loinc"].is_unique:
        raise ValueError("duplicate LOINC_NUM in catalog")
    return cat


def write_catalog(cat: pd.DataFrame, dest: Path) -> Path:
    """Write the catalog as Parquet (needs pyarrow)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(dest, index=False)
    return dest
