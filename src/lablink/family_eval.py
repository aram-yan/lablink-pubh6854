"""Family-aware assessment: where each gold code sits in its LOINC family, and how
close an answer is to it on the relation ladder.

The curated gold gives one LOINC code per item, but LOINC often has
near-equivalent codes for the same test (loinc_families). So an answer is
placed on a ladder of tiers, closest first, and accuracy is reported
cumulatively: strict (the gold code itself), then adding each rung. The
strict score stays the reference; the other rungs are a sensitivity view.

Experimental, on branch claude/near-codes-71df70, kept out of the assignment.
"""
from __future__ import annotations

import math
from collections.abc import Iterable

import pandas as pd

from lablink import loinc_families as lf
from lablink.adjudicate import ABSTAIN
from lablink.loinc_index import LIVE, LoincIndex, concept_key

TIERS = (
    "exact",                     # the gold code
    "equivalent",                # MapTo partner, or all six parts equal
    "broader",                   # the answer covers the gold (an umbrella of it)
    "narrower",                  # the gold covers the answer
    "convertible",               # the same quantity in mass vs moles (or % vs decimal)
    "other_specimen_or_method",  # same test concept, another specimen and/or method
    "related",                   # same analyte: other result type, timing, or a variant
    "unrelated",
    "abstain",
)
# Cumulative rungs: each counts its tiers and every tier above it.
RUNGS = (
    ("strict", ("exact",)),
    ("+ equivalent (MapTo)", ("equivalent",)),
    ("+ broader or narrower (umbrella)", ("broader", "narrower")),
    ("+ mass vs moles", ("convertible",)),
    ("+ other specimen or method", ("other_specimen_or_method",)),
    ("+ related analyte", ("related",)),
)


def tier(answer: str, gold: str, index: LoincIndex, curated: bool = True) -> str:
    """Where *answer* sits relative to *gold* (TIERS)."""
    if not isinstance(answer, str) or answer in ("", ABSTAIN):
        return "abstain"
    if answer == gold:
        return "exact"
    a, g = index.recs.get(answer), index.recs.get(gold)
    if a is None or g is None:
        return "unrelated"
    if frozenset((answer, gold)) in index.replaced:
        return "equivalent"
    if not lf.differing(a, g):
        return "equivalent"
    if lf.subsumes(a, g, curated):
        return "broader"
    if lf.subsumes(g, a, curated):
        return "narrower"
    rel = lf.relate(a, g, index.replaced, curated)
    return {
        "convertible": "convertible",
        "specimen_or_method": "other_specimen_or_method",
        "result_type": "related", "timing": "related", "analyte_variant": "related",
    }.get(rel, "unrelated")


def ladder(tiers: Iterable[str]) -> dict[str, float]:
    """Cumulative share of items at each rung, over all items (abstentions count as misses)."""
    t = pd.Series(list(tiers))
    n = len(t)
    out, counted = {}, set()
    for name, members in RUNGS:
        counted |= set(members)
        out[name] = float(t.isin(counted).sum() / n) if n else float("nan")
    out["abstain"] = float(t.eq("abstain").sum() / n) if n else float("nan")
    return out


def near_codes_of(gold: str, index: LoincIndex, allowed: set[str] | None = None,
                  curated: bool = True) -> dict[str, list[str]]:
    """Codes (within *allowed*, e.g. the catalog) at each tier from exact to
    other_specimen_or_method relative to *gold*: the answers a near-equivalent view accepts."""
    g = index.recs.get(gold)
    out: dict[str, list[str]] = {t: [] for t in TIERS[1:6]}
    if g is None:
        return out
    pool = set(index.by_component.get(g["COMPONENT"], [])) | index.mapto.get(gold, set())
    for c in pool:
        if c == gold or (allowed is not None and c not in allowed):
            continue
        t = tier(c, gold, index, curated)
        if t in out:
            out[t].append(c)
    return out


def gold_profile(gold: pd.Series, index: LoincIndex, catalog: set[str],
                 curated: bool = True) -> pd.DataFrame:
    """One row per item: the gold code's status, reachability and place in its family."""
    rows = []
    for q, code in gold.dropna().items():
        rec = index.recs.get(code)
        row = {"query_idx": int(q), "gold": code, "in_loinc": rec is not None,
               "in_catalog": code in catalog}
        if rec is None:
            rows.append({**row, "status": "not a LOINC code", "gold_kind": "not a LOINC code"})
            continue
        live = rec["STATUS"] in LIVE
        replacement = sorted(c for c in index.mapto.get(code, ()) if c in catalog)
        above = below = 0
        if live:
            e = index.edges(rec["COMPONENT"], curated)
            above = int(e["member"].eq(code).sum())
            below = int(e["umbrella"].eq(code).sum())
        members = [c for c in index.by_concept.get(concept_key(rec), []) if c in catalog]
        concept = index.concept(code, curated) if live else None
        near = near_codes_of(code, index, catalog, curated)
        rank = index.rank(code)
        if not row["in_catalog"]:
            kind = "outside the catalog"
        elif len(members) <= 1 and above == 0 and below == 0:
            kind = "only code of its kind"
        elif above == 0:
            kind = "top code (nothing above it)"
        else:
            kind = "under an umbrella"
        rows.append({
            **row, "status": rec["STATUS"], "classtype": rec["CLASSTYPE"],
            "gold_kind": kind,
            "replacement_in_catalog": ";".join(replacement),
            "system": rec["SYSTEM"], "method": rec["METHOD_TYP"],
            "method_less": rec["METHOD_TYP"] == "",
            "system_unspecified": lf.split_system(rec["SYSTEM"])[0] in lf.GENERIC_SYSTEMS,
            "concept_size_in_catalog": len(members),
            "umbrellas_above": above, "codes_below": below,
            "is_concept_representative": bool(concept and concept["representative"] == code),
            "common_test_rank": None if math.isinf(rank) else int(rank),
            **{f"n_{t}": len(v) for t, v in near.items()},
            "n_near_equivalent_in_catalog": sum(len(v) for v in near.values()),
        })
    return pd.DataFrame(rows)
