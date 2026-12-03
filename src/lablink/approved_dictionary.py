"""The label dictionary Aram approved in `lablink dictionary-review`, ready for retrieval.

Reads approved.tsv (and abbreviations.tsv, to see which proposed cue words
were rejected) from the review folder and offers four uses:

- terms: abbreviations, spellings and phrase synonyms rewrite the label
  before it becomes a query (normalize_label / build_query; the approved
  meaning wins over normalize.ABBREVIATIONS);
- guards: (label's analyte, code's analyte) -> relation (different, narrower,
  broader, same). guard_flags marks a candidate whose analyte holds another
  candidate's analyte words plus extra words the label does not name;
  apply_guards demotes it;
- specimen defaults: the reviewed verdict per analyte replaces the one from
  LOINC usage (specimen_defaults);
- rejected cue words: result-type cues Aram turned down (drop_cues).

The folder holds LOINC text and stays out of git. It is rebuilt from the LOINC
release and the committed decisions (tools/dictionary/decisions.json):
build_proposals.py, specimen_exceptions.py --review-out, then
`lablink dictionary-review --write-approved` (see README).
"""
from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from lablink import lab_dictionary as ld
from lablink import normalize

TERM_KINDS = ("abbreviation", "spelling", "synonym")
GUARD_KINDS = {"not a synonym": "different", "narrower analyte": "narrower",
               "broader analyte": "broader", "synonym": "same"}
# how far apply_guards pushes a flagged candidate: different the furthest
DEMOTE = {"different": 2, "narrower": 1, "broader": 1}


@dataclass
class ApprovedDictionary:
    terms: dict[str, str] = field(default_factory=dict)  # token or phrase -> meaning
    guards: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    specimens: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    cues: dict[str, set[str]] = field(default_factory=dict)  # kind -> accepted cue words
    rejected_cues: set[str] = field(default_factory=set)


def load(folder: Path) -> ApprovedDictionary:
    """The approved entries of a dictionary-review folder."""
    folder = Path(folder)
    a = pd.read_csv(folder / "approved.tsv", sep="\t", dtype=str, keep_default_na=False)
    out = ApprovedDictionary()
    for r in a.itertuples(index=False):
        term = str(r.term).strip().lower()
        if r.kind in TERM_KINDS and not r.other and str(r.meaning).strip():
            out.terms[term] = str(r.meaning).strip().lower()
        elif r.kind in GUARD_KINDS and r.other:
            out.guards[(term, str(r.other).strip().lower())] = (
                GUARD_KINDS[r.kind], tuple(str(r.extra).split()))
        elif r.kind == "specimen default":
            out.specimens[term] = (str(r.meaning), tuple(
                x.strip() for x in str(r.other).split(",") if x.strip()))
        elif r.kind.endswith("cue") or r.kind == "specimen word":
            out.cues.setdefault(r.kind, set()).add(term)
    proposed = folder / "abbreviations.tsv"
    if proposed.exists():
        p = pd.read_csv(proposed, sep="\t", dtype=str, keep_default_na=False)
        cue_rows = p[p["kind"].eq("result-type cue")]
        out.rejected_cues = set(cue_rows["token"].str.lower()) - out.cues.get(
            "result-type cue", set())
    return out


def normalize_label(label, terms: Mapping[str, str]) -> str:
    """normalize.normalize_label with the approved terms first, then normalize.ABBREVIATIONS."""
    if normalize._is_missing(label):
        return ""
    text = normalize._PUNCT.sub(" ", str(label).lower().strip())
    text = normalize._WS.sub(" ", text).strip()
    phrases = {k: v for k, v in normalize.ABBREVIATIONS.items() if " " in k}
    phrases.update({k: v for k, v in terms.items() if " " in k})
    for p in sorted(phrases, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(p)}\b", phrases[p], text)
    words: list[str] = []
    for t in (t for t in text.split(" ") if t):
        if t not in terms:
            words.extend(normalize.ABBREVIATIONS.get(t, t).split(" "))
            continue
        # "carcinoembryonic antigen (cea)": skip the meaning's words the label just said
        mean = terms[t].split(" ")
        k = max((k for k in range(1, min(len(mean), len(words)) + 1)
                 if words[-k:] == mean[:k]), default=0)
        words.extend(mean[k:])
    return " ".join(words)


def build_query(label: str, fluid: str | None = None, category: str | None = None,
                terms: Mapping[str, str] | None = None) -> str:
    """normalize.build_query with the approved terms."""
    parts = [normalize_label(label, terms or {}), normalize.specimen_words(fluid)]
    if not normalize._is_missing(category):
        parts.append(str(category).lower().strip())
    return " | ".join(p for p in parts if p)


def terms_in(label: str, terms: Mapping[str, str]) -> set[str]:
    """The approved terms a label uses (tokens, and phrases as whole words)."""
    text = normalize._WS.sub(" ", normalize._PUNCT.sub(" ", str(label or "").lower())).strip()
    toks = set(text.split(" "))
    return {t for t in terms if (t in toks if " " not in t
                                 else re.search(rf"\b{re.escape(t)}\b", text))}


def held_out_terms(labels: Mapping[int, str], terms: Mapping[str, str],
                   fold_of: Mapping[int, int]) -> dict[int, dict[str, str]]:
    """Per item, only the approved terms that labels of other folds use (the fair estimate).

    labels: every item of the part (dev), scorable or not. An item without a fold
    (no gold code) counts as another fold for every item, and may itself use any
    term another item's label uses.
    """
    used = {q: terms_in(label, terms) for q, label in labels.items()}
    out: dict[int, dict[str, str]] = {}
    for q in labels:
        seen = set().union(*(u for k, u in used.items()
                             if k != q and fold_of.get(k) != fold_of.get(q, -1)))
        out[q] = {t: m for t, m in terms.items() if t in seen}
    return out


def label_words(label: str, terms: Mapping[str, str] | None = None) -> set[str]:
    """Words a label names, raw and after the dictionary, for the guards' extra-word test."""
    words = set(ld.tokens(label)) | set(ld.tokens(normalize_label(label, terms or {})))
    if words & {"anti", "antibody", "antibodies"}:
        words.add("ab")  # "Anti-HBs" names the antibody, as in propose_guards
    return words


def guard_flags(label: str, codes: list[str], core_of: Mapping[str, str],
                guards: Mapping[tuple[str, str], tuple[str, tuple[str, ...]]],
                terms: Mapping[str, str] | None = None) -> list[str]:
    """Per candidate: the guard relation that applies ("" when none, "same" never demotes).

    A candidate is flagged when another candidate in the list has the guard's
    base analyte and the label names none of the guard's extra words. With
    several guards, the strongest relation wins (different > narrower/broader).
    """
    cores = [str(core_of.get(c, "") or "").lower() for c in codes]
    present = set(cores)
    words = label_words(label, terms)
    flags = []
    for o in cores:
        best = ""
        for b in present - {o}:
            hit = guards.get((b, o))
            if not hit or set(hit[1]) & words:
                continue
            rel = hit[0]
            if DEMOTE.get(rel, 0) > DEMOTE.get(best, 0) or (not best and rel == "same"):
                best = rel
        flags.append(best)
    return flags


def apply_guards(candidates: pd.DataFrame, labels: Mapping[int, str],
                 core_of: Mapping[str, str], guards: Mapping, terms: Mapping | None = None,
                 relations: Iterable[str] = ("different",)) -> pd.DataFrame:
    """Demote flagged candidates (never promote): "different" below every other candidate;
    "narrower" and "broader" (when in *relations*) below the first code of their base analyte.
    """
    relations = set(relations) - {"same"}
    rows = []
    for q, g in candidates.sort_values(["query_idx", "rank"]).groupby("query_idx", sort=True):
        codes = g["loinc"].tolist()
        flags = guard_flags(labels.get(int(q), ""), codes, core_of, guards, terms)
        cores = [str(core_of.get(c, "") or "").lower() for c in codes]
        first_of: dict[str, int] = {}
        for i, c in enumerate(cores):
            first_of.setdefault(c, i)
        keys = []
        for i, f in enumerate(flags):
            if f not in relations:
                keys.append((i, 0, i))
            elif f == "different":
                keys.append((math.inf, 0, i))
            else:
                anchors = [k for b, k in first_of.items()
                           if guards.get((b, cores[i]), ("",))[0] == f]
                keys.append((max([i, *anchors]), 1, i))
        by_pos = g.reset_index(drop=True)
        for r, (_, _, i) in enumerate(sorted(keys), start=1):
            rows.append({**by_pos.iloc[i].to_dict(), "query_idx": int(q), "rank": r})
    return pd.DataFrame(rows)


def specimen_defaults(defaults: Mapping[str, tuple[str, tuple[str, ...]]],
                      reviewed: Mapping[str, tuple[str, tuple[str, ...]]]) -> dict:
    """LOINC-usage defaults with the reviewed verdicts on top ("blood" drops an exception)."""
    out = dict(defaults)
    for analyte, (verdict, usual) in reviewed.items():
        if verdict == "blood":
            out.pop(analyte, None)
        else:
            out[analyte] = (verdict, usual or defaults.get(analyte, ("", ()))[1])
    return out
