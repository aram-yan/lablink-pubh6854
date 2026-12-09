"""Which kind of result an item reports: count or fraction, mass or moles, presence or amount.

Hospitals rarely send units, so the result type is read from the label
("%", "#", "absolute", "ratio", "titer", "screen"...). When the label says
nothing, a default is used: LOINC's COMMON_TEST_RANK (how often labs use a
code, the closest offline stand-in for industry practice), or a result-type
prior learned on other dev items.

`reorder_result_type` works inside each candidate list on result-type
siblings: candidates with the same analyte core and the same specimen that
differ in property, scale or divisor. The likeliest sibling takes the
siblings' best slot; nothing else moves, and no code is added.
Experimental, kept out of the assignment for now; tune on dev only.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping
from functools import partial

import pandas as pd

CLASSES = ("fraction", "count", "mass", "moles", "activity", "units", "titer", "ratio",
           "presence", "interpretation", "time", "other")
_TOKEN = re.compile(r"[a-z0-9]+|[#%]")

# label cue -> result classes it asks for
CUES: dict[str, set[str]] = {
    "%": {"fraction"}, "percent": {"fraction"}, "pct": {"fraction"},
    "#": {"count"}, "count": {"count"},
    "cnt": {"count"},
    "ratio": {"ratio", "fraction"}, "index": {"ratio", "fraction"},
    "titer": {"titer"}, "titre": {"titer"},
    "screen": {"presence"}, "qualitative": {"presence"}, "presence": {"presence"},
    "interpreted": {"interpretation", "presence"}, "interp": {"interpretation", "presence"},
}
# label words that rule a class out
ANTI_CUES: dict[str, set[str]] = {
    # "absolute" rules out a fraction; it is a count for cells but a mass for "Absolute A1c"
    "absolute": {"fraction"}, "abs": {"fraction"},
    "quantitative": {"presence", "interpretation"}, "quant": {"presence", "interpretation"},
    "level": {"presence", "interpretation"}, "value": {"presence", "interpretation"},
    "numerical": {"presence", "interpretation"},
}


def result_class(prop: str, scale: str = "", divisor: str = "") -> str:
    """A code's kind of result from its property, scale and divisor."""
    prop = str(prop or "")
    if divisor or re.search(r"Fr(\.DF)?$", prop):
        return "fraction"
    table = {
        "NCnc": "count", "NCnt": "count", "Num": "count", "NRat": "count",
        "MCnc": "mass", "MCnt": "mass", "MRat": "mass", "Mass": "mass", "MSCnc": "mass",
        "SCnc": "moles", "SCnt": "moles", "SRat": "moles", "Sub": "moles",
        "CCnc": "activity", "CAct": "activity", "CCnt": "activity", "CRat": "activity",
        "ACnc": "units", "ACnt": "units", "Arb": "units", "RelACnc": "units",
        "Titr": "titer", "PrThr": "presence", "Pr": "presence",
        "Imp": "interpretation", "Find": "interpretation", "Time": "time",
    }
    if prop in table:
        return table[prop]
    if prop.endswith("Rto") or prop == "Ratio":
        return "ratio"
    if str(scale) in ("Ord", "Nom") and prop in ("Type", "Prid"):
        return "presence"
    return "other"


def label_cues(label: str, drop: Collection[str] = ()) -> tuple[set[str], set[str]]:
    """(classes the label asks for, classes it rules out); *drop*: cue words not to use."""
    toks = [t for t in _TOKEN.findall(str(label or "").lower()) if t not in drop]
    want: set[str] = set()
    avoid: set[str] = set()
    for t in toks:
        want |= CUES.get(t, set())
        avoid |= ANTI_CUES.get(t, set())
    return want, avoid


def learn_prior(gold: pd.Series, groups: pd.Series, class_of: Mapping[str, str],
                labels: Mapping[int, str]) -> dict[str, Counter]:
    """Share of gold result classes per group (fluid|category), from items with no cue."""
    prior: dict[str, Counter] = {}
    for q, code in gold.dropna().items():
        if label_cues(labels[q])[0]:
            continue
        prior.setdefault(groups[q], Counter())[class_of.get(code, "other")] += 1
    return prior


def _sort_key(c: str, *, q: int, want: set[str], avoid: set[str], codes: list[str],
              cls: Mapping[str, str], crank: Mapping[str, float],
              default: Callable[[int, str], float] | None, use_rank: bool) -> tuple:
    """Cue match first, then the default's prior, then common use, then the input order."""
    k = cls.get(c, "other")
    cue = (k in want) - (k in avoid) if (want or avoid) else 0
    prior = default(q, k) if (default and not want) else 0.0
    use = crank.get(c, math.inf) if use_rank else 0
    return (-cue, -prior, use, codes.index(c))


def reorder_result_type(candidates: pd.DataFrame, parts: pd.DataFrame,
                        labels: Mapping[int, str],
                        default: Callable[[int, str], float] | None = None,
                        use_rank: bool = True, drop_cues: Collection[str] = ()) -> pd.DataFrame:
    """Within result-type siblings, the code matching the label's cue first; with no
    cue, by *default*(query_idx, class) (higher first), then COMMON_TEST_RANK.
    drop_cues: cue words not to use (rejected in the dictionary review).

    parts: loinc, SYSTEM, analyte_core, result_class, common_rank.
    """
    info = parts.set_index("loinc")
    core, system = info["analyte_core"], info["SYSTEM"]
    cls, crank = info["result_class"], info["common_rank"]
    rows = []
    for q, g in candidates.sort_values(["query_idx", "rank"]).groupby("query_idx", sort=True):
        codes = g["loinc"].tolist()
        want, avoid = label_cues(labels.get(int(q), ""), drop_cues)
        slots: dict[tuple, list[int]] = {}
        for i, c in enumerate(codes):
            slots.setdefault((core.get(c, c), system.get(c, "")), []).append(i)
        new = list(codes)
        for pos in slots.values():
            if len(pos) < 2:
                continue

            key = partial(_sort_key, q=int(q), want=want, avoid=avoid, codes=codes, cls=cls,
                          crank=crank, default=default, use_rank=use_rank)
            for i, c in zip(pos, sorted((codes[i] for i in pos), key=key), strict=True):
                new[i] = c
        by_code = g.set_index("loinc")
        for r, c in enumerate(new, start=1):
            rows.append({**by_code.loc[c].to_dict(), "query_idx": int(q), "loinc": c,
                         "rank": r})
    return pd.DataFrame(rows)
