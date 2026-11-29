"""Which specimen a lab item asks for, with a default when nothing names one.

Aram's rule (2026-11-29): when a hospital lab test does not say its
specimen, take blood, serum or plasma. A specimen counts as stated when the
label names one ("Sodium, Urine", "Chloride, Whole Blood") or, failing that,
the item's fluid does (MIMIC's `fluid` column); a stated specimen wins over
the default. A label word wins over the fluid, so "Creatinine, Whole Blood"
asks for whole blood although its fluid only says Blood.

`rule_prefs` turns that into a SYSTEM -> weight lookup: 1.0 for the specimen
asked for; 0.5 for a broader specimen that still fits (Body fld for pleural
fluid, XXX "specimen given elsewhere", an or-list such as Bld/Bone mar that
includes the asked one, a specific body fluid when the item says only "body
fluid"); 0 for the rest. Codes with a super system (^Fetus,
^Control, ^Patient) are not the patient's specimen and get 0.
Experimental, on branch claude/near-codes-71df70; tuned on dev items only.
"""
from __future__ import annotations

import re

from lablink import lab_dictionary as ld

# blood, serum or plasma (Aram's default), including the blood sub-specimens LOINC splits out
BLOOD = (
    "Ser/Plas", "Ser", "Plas", "Bld", "Ser/Plas/Bld", "Ser/Bld", "Plas/Bld", "PPP", "PRP",
    "BldA", "BldV", "BldC", "BldMV", "BldCo", "BldCoA", "BldCoV", "BldCoMV", "BldCV", "BldP",
    "BldCRRT",
)
# blood cells: from a blood specimen, a narrower part of it
BLOOD_FITS = ("RBC", "WBC")
_BODY = ("Body fld",)  # a specific body fluid also fits LOINC's "Body fld"
# words of a label or fluid -> (specimens asked for, broader specimens that still fit);
# phrases before single words, more specific before less
STATED: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("whole blood", ("Bld",), ("BldA", "BldV", "BldC")),
    ("wb", ("Bld",), ("BldA", "BldV", "BldC")),
    ("cord blood", ("BldCo", "BldCoA", "BldCoV"), ("Bld",)),
    ("arterial", ("BldA",), ("Bld",)),
    ("venous", ("BldV",), ("Bld",)),
    ("capillary", ("BldC",), ("Bld",)),
    ("serum", ("Ser", "Ser/Plas"), ("Ser/Plas/Bld", "Ser/Bld")),
    ("plasma", ("Plas", "Ser/Plas", "PPP", "PRP"), ("Ser/Plas/Bld", "Plas/Bld")),
    ("blood", BLOOD, BLOOD_FITS),
    ("urine", ("Urine", "Urine sed"), ()),
    ("cerebrospinal", ("CSF",), _BODY),
    ("csf", ("CSF",), _BODY),
    ("pleural", ("Plr fld",), _BODY),
    ("ascites", ("Periton fld",), _BODY),
    ("ascitic", ("Periton fld",), _BODY),
    ("peritoneal", ("Periton fld",), _BODY),
    ("synovial", ("Synv fld",), _BODY),
    ("joint", ("Synv fld",), _BODY),
    ("amniotic", ("Amnio fld",), _BODY),
    ("dialysate", ("Dial fld",), ()),
    ("stool", ("Stool",), ()),
    ("feces", ("Stool",), ()),
    ("fecal", ("Stool",), ()),
    ("marrow", ("Bone mar", "Bld/Bone mar"), ()),
    ("body fluid", _BODY, ("any fld",)),
)
# a specimen word that is part of an analyte's name, not the specimen
_NOT_SPECIMEN = re.compile(r"\bplasma cells?\b|\bplasma reagin\b|\bplasma renin\b|\boccult blood\b"
                           r"|\b(?:red|white) blood cells?\b|\bblood (?:culture|group|type)\b")
# MIMIC fluids that name no specimen beyond the default
_UNINFORMATIVE_FLUIDS = {"", "nan", "none", "blood", "fluid", "i", "q", "?"}


def _match(text: str, whole: bool = False) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """The first STATED entry the text names. A label that is nothing but the specimen
    word ("Blood" in urine, "Plasma#" for plasma cells) names the analyte instead, unless
    *whole* (a fluid value) allows it."""
    toks = ld.tokens(_NOT_SPECIMEN.sub(" ", str(text).lower()))
    words = " " + " ".join(toks) + " "
    rest = set(toks) - ld.RESULT_CUES
    for phrase, asked, fits in STATED:
        if f" {phrase} " in words:
            if not whole and rest <= set(phrase.split()):
                return None
            return asked, fits
    return None


def stated(label: str, fluid: str | None = None) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """(specimens asked for, broader ones that fit) named by the label, else by the fluid;
    None when neither names one beyond blood."""
    found = _match(label)
    if found:
        return found
    f = str(fluid or "").strip().lower()
    if f in _UNINFORMATIVE_FLUIDS:
        return None
    if f == "other body fluid":
        return _BODY, ("any fld",)
    return _match(f, whole=True)


class SpecimenRule:
    """SYSTEM -> weight for one item; `get` like a dict, 0.0 for any other specimen."""

    def __init__(self, asked: tuple[str, ...], fits: tuple[str, ...] = ()) -> None:
        self.asked, self.fits = frozenset(asked), frozenset(fits)

    def get(self, system, default: float = 0.0) -> float:
        s = str(system or "")
        if not s or "^" in s:
            return default
        if s in self.asked:
            return 1.0
        if s in self.fits or s == "XXX":
            return 0.5
        if "any fld" in self.fits and (s.endswith(" fld") and s != "Dial fld" or s == "CSF"):
            return 0.5  # a specific body fluid, when the item only says "body fluid"
        parts = s.split("/")
        if "+" not in s and len(parts) > 1 and any(p in self.asked for p in parts):
            return 0.5  # an or-list that includes the asked specimen: broader, still fits
        return default

    __getitem__ = get

    def __repr__(self) -> str:
        return f"SpecimenRule(asked={sorted(self.asked)}, fits={sorted(self.fits)})"


def rule_prefs(label: str, fluid: str | None = None) -> SpecimenRule:
    """The stated specimen, else blood, serum or plasma (Aram's default)."""
    found = stated(label, fluid)
    return SpecimenRule(*(found if found else (BLOOD, BLOOD_FITS)))


def names_specimen(label: str, fluid: str | None = None) -> bool:
    """Whether the label or the fluid names a specimen (blood counts as one when named)."""
    return stated(label, fluid) is not None
