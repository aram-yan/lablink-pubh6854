"""Proposals for the label dictionary: abbreviations, spellings, synonyms and guards.

Built for review (Aram reviews before retrieval uses any of it). Sources:
LOINC's own synonym fields (RELATEDNAMES2, SHORTNAME) mapped to the analyte
core of each code, the words of LOINC's long names, the dev labels only
(CLAUDE.md: abbreviations are developed on dev), and a short list of
clinical abbreviations written by Claude where LOINC gives no evidence.

- abbreviation: a label token that LOINC's names never use, which LOINC's
  synonym fields tie to one analyte ("hgb" -> hemoglobin)
- spelling: a label token one or two letters away from a LOINC word
  ("hemogloblin" -> hemoglobin)
- synonym: a label phrase LOINC lists as a synonym of an analyte whose name
  uses other words ("uric acid" -> urate)
- not a synonym (guard): a different analyte whose name holds the label's
  analyte words plus more ("hemoglobin" is not "hemoglobin a1c"); retrieval
  would demote such a candidate unless the label says the extra words.

The outputs quote LOINC text: keep them out of git.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping

import pandas as pd

TOKEN = re.compile(r"[a-z0-9%]+|#")
# Clinical abbreviations seen in lab labels, written by Claude from general
# laboratory usage. Used only where LOINC's synonym fields give no answer;
# every entry is marked "clinical knowledge" in the proposal for review.
CLINICAL = {
    "polys": "neutrophils", "segs": "neutrophils segmented", "bands": "neutrophils band",
    "monos": "monocytes", "eos": "eosinophils", "basos": "basophils",
    "lymphs": "lymphocytes", "atyps": "lymphocytes variant (atypical)",
    "myelos": "myelocytes", "metas": "metamyelocytes", "promyelo": "promyelocytes",
    "histio": "histiocytes", "hyperseg": "neutrophils hypersegmented",
    "leuks": "leukocytes", "nrbc": "erythrocytes nucleated", "ld": "lactate dehydrogenase",
    "ldh": "lactate dehydrogenase", "bili": "bilirubin", "bil": "bilirubin",
    "conj": "conjugated (direct)", "uncon": "unconjugated (indirect)",
    "pep": "protein electrophoresis", "tdt": "terminal deoxynucleotidyl transferase",
    "hbs": "hepatitis b virus surface", "hav": "hepatitis a virus",
    "vzv": "varicella zoster virus", "cea": "carcinoembryonic antigen",
    "ebna": "epstein barr virus nuclear antigen", "vca": "epstein barr virus capsid antigen",
    "dgp": "deamidated gliadin peptide", "monospot": "heterophile antibody",
    "eag": "estimated average glucose", "ue3": "estriol unconjugated",
    "tco2": "carbon dioxide total", "rubeola": "measles virus",
    "hit": "heparin induced thrombocytopenia", "mom": "multiple of the median",
    "wb": "whole blood", "peep": "positive end expiratory pressure",
    "fk": "tacrolimus", "glyco": "glycated", "clostrid": "clostridioides",
    "cryptococ": "cryptococcus", "tacrofk": "tacrolimus", "lipo": "lipoprotein",
    "qnthbsab": "hepatitis b virus surface ab quantitative",
    "rfxhcv": "hepatitis c virus (reflex test)", "rfxldlm": "cholesterol in ldl measured (reflex)",
    "mdrdgfr": "glomerular filtration rate (mdrd)", "rubiggv": "rubella virus igg value",
    "dlta": "delta", "bleed": "bleeding", "glutamyltransferase": "glutamyl transferase",
    "reptilase": "coagulation reptilase induced", "down": "trisomy 21 (down syndrome)",
    "cd": "cells cd (cluster of differentiation)", "o2": "oxygen",
    "marijuana": "cannabinoids", "pku": "phenylalanine", "nuc": "nucleated",
    "hiaa": "5-hydroxyindoleacetate", "fetalfn": "fibronectin.fetal",
    "trap": "acid phosphatase tartrate resistant", "chloroac": "chloroacetate esterase",
    "antiplatelet": "platelet antibodies", "hyphenated": "hyphae",
    "crenated": "crenated cells (echinocytes)", "macroovalocytes": "macroovalocytes",
    "asa": "aspirin", "biurate": "urate", "coproporphyrins": "coproporphyrin",
    # analyzer flags and smear remarks in MIMIC's hematology labels
    "flg": "flag", "basoflg": "basophil flag", "blasflg": "blast flag",
    "eosflg": "eosinophil flag", "erytflg": "erythrocyte flag", "lymflg": "lymphocyte flag",
    "retflg": "reticulocyte flag", "leftshf": "left shift", "pltclmp": "platelet clumps",
    "pltdist": "platelet distribution", "pltscat": "platelet scattergram",
    "turbhbi": "turbidity hemoglobin interference",
}
# Phrase synonyms from general laboratory usage, used where LOINC's split evidence
# falls under the share threshold. Marked "clinical knowledge" for review.
CLINICAL_PHRASES = {
    "uric acid": "urate", "rbcs": "erythrocytes", "anti hav": "hepatitis a virus ab",
    "anti hbs": "hepatitis b virus surface ab", "anti hbc": "hepatitis b virus core ab",
    "anti gbm": "glomerular basement membrane ab", "absolute neutrophil": "neutrophils",
}
# Where LOINC's synonym fields point the wrong way for lab labels, Claude's reading wins.
OVERRIDES = {
    "cd": "cells cd (cluster of differentiation)",  # LOINC: cadmium
    "hsap": "",  # LOINC: a gene; the MIMIC label's meaning is unknown
}
# Words that say what kind of result, not which analyte (for the result-type job).
RESULT_CUES = {
    "absolute", "abs", "#", "%", "percent", "pct", "count", "ratio", "index", "value",
    "titer", "quantitative", "qualitative", "qnt", "screen", "interpreted", "numerical",
    "calculated", "measured", "level", "rate", "mom", "multiples", "median",
}
# Words that say how it was measured (method), not which analyte.
METHOD_CUES = {"confirmation", "confirm", "pcr", "rapid", "manual", "automated", "spec",
               "stain", "culture", "smear"}
# Words that name a specimen, not an analyte.
SPECIMEN_WORDS = {
    "blood", "serum", "plasma", "whole", "wb", "urine", "csf", "cerebrospinal", "fluid",
    "body", "ascites", "ascitic", "pleural", "peritoneal", "joint", "synovial", "stool",
    "marrow", "bone", "arterial", "venous", "capillary", "cord",
}
# Words that change the result type or specimen, not the analyte: never a guard's extra word.
NOT_ANALYTE_WORDS = {
    "total", "measured", "calculated", "panel", "level", "screen", "quantitative", "qn",
    "presence", "and", "or", "in", "of", "by", "the", "with", "w", "fraction",
}


def tokens(text) -> list[str]:
    return TOKEN.findall(str(text or "").lower())


def name_vocabulary(terms: pd.DataFrame) -> Counter:
    """Words used in LOINC's long common names and components."""
    words: Counter = Counter()
    for col in ("LONG_COMMON_NAME", "COMPONENT"):
        for text in terms[col].dropna():
            words.update(tokens(text))
    return words


def synonym_index(terms: pd.DataFrame, core_of: Mapping[str, str]) -> dict[str, Counter]:
    """Lower-cased RELATEDNAMES2 items and the first SHORTNAME word -> Counter of analyte cores."""
    index: dict[str, Counter] = defaultdict(Counter)
    for code, related, short in terms[["LOINC_NUM", "RELATEDNAMES2", "SHORTNAME"]] \
            .itertuples(index=False):
        core = core_of.get(code)
        if not core:
            continue
        items = [s.strip().lower() for s in str(related or "").split(";") if s.strip()]
        if isinstance(short, str) and short.strip():
            items.append(short.split()[0].lower())
        for item in set(items):
            index[item][core] += 1
    return index


def best_core(counter: Counter | None) -> tuple[str, float, int]:
    """(most common analyte core, its share, codes seen); ('', 0, 0) when none."""
    if not counter:
        return "", 0.0, 0
    core, n = counter.most_common(1)[0]
    total = sum(counter.values())
    return core, n / total, total


def propose_abbreviations(labels: Iterable[str], vocabulary: Counter,
                          index: Mapping[str, Counter], existing: Mapping[str, str],
                          min_share: float = 0.6, min_codes: int = 3) -> pd.DataFrame:
    """Label tokens LOINC's names never use (or already in the table), with a proposal."""
    labels = list(labels)
    seen: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        for t in set(tokens(label)):
            seen[t].append(label)
    long_words = [w for w, n in vocabulary.items() if len(w) >= 5 and n >= 3]
    rows = []
    for t, examples in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        # LOINC lists protein and test names as synonyms of gene tests ("PEP" for a PTPN22
        # variant); a lab label means the protein or the test, so gene evidence does not count
        evidence = Counter({c: n for c, n in (index.get(t) or Counter()).items()
                            if not re.search(r"\bgene\b", c.lower())})
        cue = t in RESULT_CUES or t in SPECIMEN_WORDS or t in METHOD_CUES
        if (t in vocabulary and t not in existing and not cue) or t.isdigit() or \
                (len(t) < 2 and t not in RESULT_CUES):
            continue
        core, share, n = best_core(evidence)
        spelling = ""
        if len(t) >= 6 and not core:
            close = difflib.get_close_matches(t, long_words, n=1, cutoff=0.85)
            spelling = close[0] if close else ""
        if t in RESULT_CUES:
            kind, proposal, source = "result-type cue", "", "for the result-type job, not a synonym"
        elif t in SPECIMEN_WORDS:
            kind, proposal, source = "specimen word", "", "the item's specimen, not its analyte"
        elif t in METHOD_CUES:
            kind, proposal, source = "method cue", "", "how it was measured, not the analyte"
        elif t in OVERRIDES:
            kind = "abbreviation" if OVERRIDES[t] else "unresolved"
            proposal, source = OVERRIDES[t], "Claude's reading (LOINC synonyms point elsewhere)"
        elif t in existing:
            kind, proposal, source = "abbreviation", existing[t], "already in normalize.py"
        elif core and share >= min_share and (n >= min_codes or share == 1.0):
            kind, proposal, source = "abbreviation", core.lower(), "LOINC RELATEDNAMES2/SHORTNAME"
        elif spelling:
            kind, proposal, source = "spelling", spelling, "LOINC long-name words"
        elif t in CLINICAL:
            kind, proposal, source = "abbreviation", CLINICAL[t], "clinical knowledge (Claude)"
        elif core:
            kind, proposal, source = "ambiguous", "", "LOINC synonyms split across analytes"
        else:
            kind, proposal, source = "unresolved", "", ""
        confidence = ("high" if source.startswith(("LOINC RELATED", "already")) and share >= 0.8
                      else "check" if kind in ("abbreviation", "spelling") else "")
        clinical = CLINICAL.get(t, "")
        rows.append({"token": t, "kind": kind, "proposal": proposal, "source": source,
                     "confidence": confidence,
                     "clinical_reading": clinical if clinical and clinical != proposal else "",
                     "loinc_core": core, "loinc_share": round(share, 2), "loinc_codes": n,
                     "alternatives": "; ".join(f"{c} {k}" for c, k in
                                               evidence.most_common(4)[1:]),
                     "dev_labels": len(examples), "examples": "; ".join(sorted(set(examples))[:4])})
    return pd.DataFrame(rows)


def propose_synonyms(labels: Iterable[str], vocabulary: Counter,
                     index: Mapping[str, Counter], min_share: float = 0.6,
                     clinical: Mapping[str, str] = CLINICAL_PHRASES) -> pd.DataFrame:
    """Two- and three-word label phrases that LOINC lists as an analyte's synonym,
    when the analyte's own name does not use those words."""
    seen: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        toks = tokens(label)
        for n in (2, 3):
            for i in range(len(toks) - n + 1):
                seen[" ".join(toks[i:i + n])].append(label)
    rows = []
    for phrase, examples in seen.items():
        core, share, n = best_core(index.get(phrase))
        named = bool(core) and set(phrase.split()) <= set(tokens(core))
        gene = core.lower().endswith(" gene") and "gene" not in phrase
        loinc_ok = bool(core) and share >= min_share and not named and not gene
        if not loinc_ok and phrase not in clinical:
            continue  # no reading, the analyte's name already says it, or a gene test
        base = {"loinc_share": round(share, 2), "loinc_codes": n,
                "dev_labels": len(set(examples)), "examples": "; ".join(sorted(set(examples))[:4])}
        if loinc_ok:
            rows.append({"phrase": phrase, "proposal": core.lower(),
                         "confidence": "high" if share >= 0.8 and "panel" not in core.lower()
                         else "check", "source": "LOINC RELATEDNAMES2", **base})
        else:
            rows.append({"phrase": phrase, "proposal": clinical[phrase], "confidence": "check",
                         "source": "clinical knowledge (Claude)", **base})
    return pd.DataFrame(rows).sort_values("dev_labels", ascending=False) if rows else \
        pd.DataFrame(columns=["phrase", "proposal"])


def extra_words(base_core: str, other_core: str) -> tuple[str, ...] | None:
    """Analyte words *other* adds to *base* (None unless other holds all of base's words)."""
    b, o = tokens(base_core), tokens(other_core)
    if not b or set(b) - set(o) or b == o:
        return None
    extra = tuple(w for w in o if w not in b and w not in NOT_ANALYTE_WORDS)
    return extra or None


def item_guards(label: str, base: str, codes: Iterable[str], core_of: Mapping[str, str]):
    """(code, (base, other), extra words) for each candidate of one item whose analyte holds
    *base*'s words plus extra words the label does not name; base is the gold's analyte."""
    if not base:
        return
    label_words = set(tokens(label))
    if label_words & {"anti", "antibody", "antibodies"}:
        label_words.add("ab")  # "Anti-HBs" names the antibody
    for c in codes:
        other = core_of.get(c, "")
        if not other or other == base:
            continue
        extra = extra_words(base, other)
        if not extra or set(extra) & label_words:
            continue  # the label names the extra words: not a guard here
        yield c, (base.lower(), other.lower()), extra


def propose_guards(dev: pd.DataFrame, lists: Mapping[int, list[str]],
                   core_of: Mapping[str, str], first_picks: Mapping[str, Mapping[int, str]],
                   top_n: int = 20) -> pd.DataFrame:
    """Different analytes whose names hold the gold analyte's words plus more.

    dev: query_idx, label, gold. lists: the candidate codes shown per item.
    first_picks: {run: {query_idx: code}}, to count how often a run picked one.
    """
    agg: dict[tuple[str, str], dict] = {}
    for q, label, gold in dev[["query_idx", "label", "gold"]].itertuples(index=False):
        for c, key, extra in item_guards(label, core_of.get(gold, ""),
                                         lists.get(int(q), [])[:top_n], core_of):
            a = agg.setdefault(key, {"base": key[0], "not": key[1], "extra": " ".join(extra),
                                     "items_shown": set(), "examples": set(),
                                     **{f"picked_by_{r}": 0 for r in first_picks}})
            a["items_shown"].add(int(q))
            a["examples"].add(label)
            for run, picks in first_picks.items():
                a[f"picked_by_{run}"] += picks.get(int(q)) == c
    rows = []
    for a in agg.values():
        picked = sum(v for k, v in a.items() if k.startswith("picked_by_"))
        rows.append({**a, "items_shown": len(a["items_shown"]),
                     "examples": "; ".join(sorted(a["examples"])[:4]),
                     "priority": "picked" if picked else
                     "shown often" if len(a["items_shown"]) >= 3 else "rare"})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    picked = [c for c in out.columns if c.startswith("picked_by_")]
    return out.sort_values([*picked, "items_shown"], ascending=False).reset_index(drop=True)


# How a guard's two analytes relate, as the review page asks for it.
RELATIONS = ("different", "narrower", "broader", "same")
# LOINC's specimen words as they appear in a component (e.g. "creatinine.plr fld")
_SPECIMEN_TOKENS = SPECIMEN_WORDS | {"fld", "dial", "plr", "bld", "ser", "plas", "ur",
                                     "periton", "synv", "pericard", "amn", "gast", "bal"}


def _cell_markers(text: str) -> dict[str, str] | None:
    """{marker: sign} of a "cells.cd3-cd56+" component; a bare marker means +."""
    if not text.startswith("cells."):
        return None
    found = re.findall(r"[^+-]+[+-]?", text[len("cells."):])
    return {m.rstrip("+-").strip(): "-" if m.endswith("-") else "+" for m in found}


def suggest_relation(base: str, other: str,
                     nested: Callable[[str, str], bool] | None = None) -> tuple[str, str]:
    """(relation of *other* to *base*, reason): a first guess for the reviewer.

    nested(a, b) says whether LOINC's component tree files analyte b under analyte a.
    """
    b, o = base.lower().strip(), other.lower().strip()
    if " & " in o or re.search(r"\b(panel|pattern)$", o):
        return "broader", "a panel or combination that includes it"
    bm, om = _cell_markers(b), _cell_markers(o)
    if bm and om and len(om) > len(bm):
        if all(om.get(k) == sign for k, sign in bm.items()):
            return "narrower", "cells with this marker and others: a subset"
        return "different", "cells with other markers, or without this one"
    if o.startswith(b + "+") and om is None:
        return "broader", "it plus another analyte"
    if o == "cells." + b:
        return "same", "the cells that carry it, what a marker label usually means"
    if nested and nested(b, o):
        return "narrower", "LOINC's component tree files it under the label's analyte"
    if o.startswith(b + "."):
        return "narrower", "a specific kind, part or specimen of it"
    if o.startswith(b + " "):
        if set(tokens(o[len(b):])) <= _SPECIMEN_TOKENS:
            return "narrower", "the same analyte in a named specimen"
        return "different", "a longer name that starts with it: another analyte or a kind of it"
    return "different", "another analyte that shares a word"
