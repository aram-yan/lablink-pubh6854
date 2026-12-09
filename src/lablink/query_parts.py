"""Split a lab label into its parts for retrieval: the analyte, the specimen, the result type.

Point 2 of Aram's list: search on the parts as well as the full label, then
merge. The analyte query is the normalised label without words that name a
specimen, a kind of result or a method (they would pull the search towards
codes that share those words, not the analyte). The specimen comes from the
item's fluid; the result type from the label's cues (result_type.py).
Experimental, kept out of the assignment for now.
"""
from __future__ import annotations

import pandas as pd

from lablink import lab_dictionary as ld
from lablink import normalize

DROP = ld.RESULT_CUES | ld.SPECIMEN_WORDS | ld.METHOD_CUES | {"%", "#"}


def analyte_query(label: str) -> str:
    """The normalised label minus specimen, result-type and method words; the full
    normalised label when nothing would be left."""
    full = normalize.normalize_label(label)
    kept = [w for w in full.split() if w not in DROP]
    return " ".join(kept) or full


def component_catalog(catalog: pd.DataFrame) -> pd.DataFrame:
    """loinc + catalog_text built from the component and its synonyms only, for a
    BM25 search on the analyte (catalog needs COMPONENT and RELATEDNAMES2)."""
    text = catalog["COMPONENT"].fillna("") + " | " + catalog["RELATEDNAMES2"].fillna("")
    return pd.DataFrame({"loinc": catalog["loinc"], "catalog_text": text})
