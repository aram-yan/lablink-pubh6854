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
    "RELATEDNAMES2",
]
LAB_CLASSTYPE = "1"  # 1 = laboratory class, 2 = clinical, 3 = claims, 4 = surveys
# Upper bound on the embedded text. MiniLM truncates at 256 word pieces anyway;
# the synonym list (RELATEDNAMES2) is cut at a "; " boundary to fit.
MAX_TEXT_CHARS = 400
_SYNONYM_SEP = "; "


def _truncate_at_separator(text: str, limit: int, sep: str = _SYNONYM_SEP) -> str:
    """Shorten *text* to at most *limit* chars, cutting at the last *sep* before it."""
    if len(text) <= limit:
        return text
    cut = text.rfind(sep, 0, limit)
    return text[:cut] if cut > 0 else text[:limit]


def make_catalog_text(
    long_name: str, component: str, system: str, related: str, max_chars: int = MAX_TEXT_CHARS
) -> str:
    """One embedding string per code: name | component | specimen | synonyms (trimmed)."""
    head = f"{long_name} | {component} | {system}".strip()
    budget = max_chars - len(head) - 3
    if related and budget > 0:
        related = _truncate_at_separator(related, budget)
        if related:
            head = f"{head} | {related}"
    return head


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
    cols = ["LONG_COMMON_NAME", "COMPONENT", "SYSTEM", "RELATEDNAMES2"]
    cat["catalog_text"] = [
        make_catalog_text(*row) for row in cat[cols].fillna("").itertuples(index=False)
    ]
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
