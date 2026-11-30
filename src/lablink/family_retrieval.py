"""Use LOINC families in retrieval: reorder within a test concept, group for the LLM.

Experimental, on branch claude/near-codes-71df70, kept out of the course
assignment for now. A test concept is component + property + time + scale
(loinc_index.concept_key): its codes differ only in specimen and/or method.

- `reorder_within_concepts`: inside each concept present in a candidate
  list, the member most likely to be the gold code takes the concept's best
  slot. Likelihood: optionally Aram's specimen rule first (the specimen the
  label or fluid names, else blood, serum or plasma: lablink.specimen), then
  the share of the item's fluid and category whose gold code has that
  specimen (learned on training items), then LOINC's COMMON_TEST_RANK, then
  the input order. Each concept keeps its slots, so
  which concepts are shown, and where, does not change.
- `group_for_display`: concepts made contiguous (ordered by their best
  slot), and a `display` text that names the group and each member's
  specimen and method. `lablink adjudicate` shows `display` when present.
- `concept_recall`: share of items whose gold code's concept is in the top k.
- `capped_pool`: a candidate pool that keeps at most *cap* codes per concept.

Every function only reorders, annotates or drops retrieved codes: no code
is ever added, so the adjudication invariant holds. Tune on dev items only.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from lablink import loinc_families as lf
from lablink.loinc_index import CONCEPT_AXES

PART_COLUMNS = ["LOINC_NUM", *lf.AXES, "COMMON_TEST_RANK"]


def read_parts(release: Path) -> pd.DataFrame:
    """loinc, the six parts, concept key and common test rank, from the LOINC release."""
    t = lf.read_member(release, lf.LOINC_MEMBER, usecols=PART_COLUMNS).fillna("")
    t = t.rename(columns={"LOINC_NUM": "loinc"})
    t["concept"] = t[list(CONCEPT_AXES)].agg(" | ".join, axis=1)
    rank = pd.to_numeric(t["COMMON_TEST_RANK"], errors="coerce").fillna(0)
    t["common_rank"] = rank.where(rank > 0, math.inf)
    return t[["loinc", *lf.AXES, "concept", "common_rank"]]


def item_groups(items: pd.DataFrame) -> pd.Series:
    """fluid|category per query_idx (the row position of d_labitems)."""
    return (items["fluid"].astype(str) + "|" + items["category"].astype(str)) \
        .set_axis(range(len(items)))


def learn_specimen_prefs(gold: pd.Series, groups: pd.Series,
                         system_of: Mapping[str, str]) -> dict[str, dict[str, float]]:
    """For each fluid|category (and each fluid alone, as a fallback keyed 'fluid|*'):
    the share of training items whose gold code has each specimen (SYSTEM)."""
    prefs: dict[str, Counter] = {}
    for q, code in gold.dropna().items():
        system = system_of.get(code, "")
        g = groups[q]
        for key in (g, g.split("|")[0] + "|*"):
            prefs.setdefault(key, Counter())[system] += 1
    return {k: {s: n / sum(c.values()) for s, n in c.items()} for k, c in prefs.items()}


def prefs_for(group: str, prefs: Mapping[str, Mapping[str, float]]) -> Mapping[str, float]:
    """The item's specimen shares: its fluid|category, else its fluid, else none."""
    return prefs.get(group) or prefs.get(group.split("|")[0] + "|*") or {}


def cross_fitted_prefs(gold: pd.Series, groups: pd.Series, system_of: Mapping[str, str],
                       folds: int = 5, seed: int = 6854) -> dict[int, dict]:
    """Preferences for each item learned without it: k folds, each from the others."""
    idx = gold.dropna().index
    fold = pd.Series(np.random.default_rng(seed).integers(0, folds, len(idx)), index=idx)
    out = {}
    for f in range(folds):
        learned = learn_specimen_prefs(gold[fold.index[fold.ne(f)]], groups, system_of)
        for q in fold.index[fold.eq(f)]:
            out[int(q)] = learned
    return out


def reorder_within_concepts(
    candidates: pd.DataFrame, parts: pd.DataFrame, item_prefs: Callable[[int], Mapping],
    rule: Callable[[int], Mapping] | None = None,
) -> pd.DataFrame:
    """Within each concept of each list, put the likeliest member in the concept's best slot.

    item_prefs(query_idx) -> {SYSTEM: share}; rule(query_idx) -> {SYSTEM: weight}, ranked
    before the shares (lablink.specimen.rule_prefs). Adds `input_rank`; `rank` is the new
    order.
    """
    info = parts.set_index("loinc")
    concept, system, crank = info["concept"], info["SYSTEM"], info["common_rank"]
    component = info["COMPONENT"] if "COMPONENT" in info else pd.Series(dtype=str)

    def rule_weight(weight, c: str) -> float:  # analyte exceptions when the rule has them
        if hasattr(weight, "weight"):
            return weight.weight(system.get(c, ""), component.get(c))
        return weight.get(system.get(c, ""), 0.0)

    rows = []
    for q, g in candidates.sort_values(["query_idx", "rank"]).groupby("query_idx", sort=True):
        codes = g["loinc"].tolist()
        prefs = item_prefs(int(q))
        weight = rule(int(q)) if rule else {}
        slots: dict[str, list[int]] = {}
        for i, c in enumerate(codes):
            slots.setdefault(concept.get(c, c), []).append(i)
        new = list(codes)
        for _, pos in slots.items():
            if len(pos) < 2:
                continue
            members = sorted((codes[i] for i in pos), key=lambda c: (
                -rule_weight(weight, c), -prefs.get(system.get(c, ""), 0.0),
                crank.get(c, math.inf), codes.index(c)))
            for i, c in zip(pos, members, strict=True):
                new[i] = c
        by_code = g.set_index("loinc")
        for r, c in enumerate(new, start=1):
            row = by_code.loc[c].to_dict()
            rows.append({**row, "query_idx": int(q), "loinc": c, "rank": r,
                         "input_rank": int(by_code.at[c, "rank"])})
    out = pd.DataFrame(rows)
    cols = list(dict.fromkeys(["query_idx", "rank", "loinc", "score", "input_rank",
                               *candidates.columns]))
    return out[[c for c in cols if c in out.columns]]


def group_for_display(candidates: pd.DataFrame, parts: pd.DataFrame, names: Mapping[str, str],
                      top_n: int = 20) -> pd.DataFrame:
    """The top_n codes per item with each concept's codes together (concepts in order of
    their best slot) and a `display` text naming the group, specimen and method."""
    info = parts.set_index("loinc")
    concept, system, method = info["concept"], info["SYSTEM"], info["METHOD_TYP"]
    rows = []
    shown = candidates[candidates["rank"].le(top_n)].sort_values(["query_idx", "rank"])
    for q, g in shown.groupby("query_idx", sort=True):
        codes = g["loinc"].tolist()
        order: dict[str, list[str]] = {}
        for c in codes:
            order.setdefault(concept.get(c, c), []).append(c)
        letters = {}
        for k, members in order.items():
            if len(members) > 1:
                letters[k] = chr(65 + len(letters)) if len(letters) < 26 else f"Z{len(letters)}"
        by_code = g.set_index("loinc")
        r = 0
        for k, members in order.items():
            for c in members:
                r += 1
                text = names.get(c, c)
                if k in letters:
                    text = (f"{text} [group {letters[k]}: same test, specimen "
                            f"{system.get(c, '') or 'unspecified'}, method "
                            f"{method.get(c, '') or 'none'}]")
                row = by_code.loc[c].to_dict()
                rows.append({**row, "query_idx": int(q), "loinc": c, "rank": r,
                             "display": text, "group": letters.get(k, "")})
    return pd.DataFrame(rows)


def concept_recall(candidates: pd.DataFrame, gold: pd.Series, concept_of: Mapping[str, str],
                   k: int) -> float:
    """Share of scorable items whose gold code's concept is among the top k codes."""
    scorable = gold.dropna()
    top = candidates[candidates["rank"].le(k) & candidates["query_idx"].isin(scorable.index)]
    have = top.assign(concept=top["loinc"].map(concept_of)).groupby("query_idx")["concept"] \
        .agg(set)
    hits = sum(concept_of.get(g) in have.get(q, set()) for q, g in scorable.items())
    return hits / len(scorable) if len(scorable) else float("nan")


def capped_pool(candidates: pd.DataFrame, concept_of: Mapping[str, str], cap: int,
                depth: int = 50) -> pd.DataFrame:
    """The first *depth* codes of each list, keeping at most *cap* codes per concept."""
    rows = []
    for _, g in candidates.sort_values(["query_idx", "rank"]).groupby("query_idx", sort=True):
        seen: Counter = Counter()
        kept = 0
        for row in g.to_dict("records"):
            k = concept_of.get(row["loinc"], row["loinc"])
            if seen[k] >= cap:
                continue
            seen[k] += 1
            kept += 1
            rows.append({**row, "input_rank": row["rank"], "rank": kept})
            if kept >= depth:
                break
    return pd.DataFrame(rows)
