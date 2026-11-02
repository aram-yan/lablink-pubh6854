"""Stage 1: normalise free-text lab labels before retrieval.

Lab dictionaries abbreviate heavily ("Hgb", "WBC", "pCO2"). Embedding models
do better on the expanded form, so labels are lower-cased, de-punctuated and
whole-token abbreviations are expanded from a small curated table. The table is
deliberately conservative: only unambiguous clinical lab abbreviations.
"""
from __future__ import annotations

import re

# whole-token abbreviation -> expansion. Keys are lower-case.
ABBREVIATIONS: dict[str, str] = {
    "hgb": "hemoglobin",
    "hct": "hematocrit",
    "wbc": "white blood cells",
    "rbc": "red blood cells",
    "plt": "platelets",
    "mcv": "mean corpuscular volume",
    "mch": "mean corpuscular hemoglobin",
    "mchc": "mean corpuscular hemoglobin concentration",
    "rdw": "red cell distribution width",
    "bun": "urea nitrogen",
    "creat": "creatinine",
    "ast": "aspartate aminotransferase",
    "alt": "alanine aminotransferase",
    "ldh": "lactate dehydrogenase",
    "alk phos": "alkaline phosphatase",
    "ptt": "partial thromboplastin time",
    "inr": "international normalized ratio",
    "pco2": "carbon dioxide partial pressure",
    "po2": "oxygen partial pressure",
    "hco3": "bicarbonate",
    "tsh": "thyrotropin",
    "hba1c": "hemoglobin a1c",
    "ck": "creatine kinase",
    "crp": "c reactive protein",
    "esr": "erythrocyte sedimentation rate",
}

_PUNCT = re.compile(r"[^\w%\s]+")
_WS = re.compile(r"\s+")


def _is_missing(value) -> bool:
    """None, NaN (pandas missing) or blank text count as absent."""
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN
        return True
    return not str(value).strip()


def normalize_label(label: str | None) -> str:
    """Lower-case, strip punctuation (keep %), collapse spaces, expand abbreviations.

    >>> normalize_label("Hgb, Blood (POC)")
    'hemoglobin blood poc'
    """
    if _is_missing(label):
        return ""
    text = str(label).lower().strip()
    text = _PUNCT.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    # multi-word abbreviations first, then single tokens
    for abbr in sorted(ABBREVIATIONS, key=len, reverse=True):
        if " " in abbr:
            text = re.sub(rf"\b{re.escape(abbr)}\b", ABBREVIATIONS[abbr], text)
    tokens = [ABBREVIATIONS.get(tok, tok) for tok in text.split(" ") if tok]
    return " ".join(tokens)


def build_query(label: str, fluid: str | None = None, category: str | None = None) -> str:
    """Text handed to the embedding model: normalised label plus specimen context.

    LOINC distinguishes the same analyte in blood, urine, CSF etc., so the
    fluid is part of the query, not an afterthought.
    """
    parts = [normalize_label(label)]
    if not _is_missing(fluid):
        parts.append(str(fluid).lower().strip())
    if not _is_missing(category):
        parts.append(str(category).lower().strip())
    return " | ".join(p for p in parts if p)
