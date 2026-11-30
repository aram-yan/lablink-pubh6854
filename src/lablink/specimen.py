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

Exceptions (Aram, same day: "creatinine is a great example of an exception,
where in the majority of cases industry is measuring creatinine in urine").
`usage_profile` reads how often LOINC's common codes measure each analyte
outside blood, from COMMON_TEST_RANK (usage weight 1/rank) and from the
number of ranked codes that involve the analyte in any role (creatinine is
mostly the divisor of urine ratios). An analyte measured mostly outside
blood ("not blood": ketones, nitrite, drug screens, swab microbiology) gets
its usual specimen as the default; a "split" analyte (creatinine, protein,
albumin, urate) keeps blood first but its usual other specimen is not pushed
down. Exceptions apply only when nothing states the specimen.
Experimental, on branch claude/near-codes-71df70; tuned on dev items only.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

import pandas as pd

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
# MIMIC fluids that name no specimen ("Fluid" is generic: its dev items are arterial blood)
_UNINFORMATIVE_FLUIDS = {"", "nan", "none", "fluid", "i", "q", "?"}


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


def analyte_root(component) -> str:
    """The analyte a component starts with: 'Albumin/Creatinine' -> 'albumin',
    'Epithelial cells.squamous' -> 'epithelial cells'."""
    return re.split(r"[./^]", str(component or ""))[0].strip().lower()


class SpecimenRule:
    """SYSTEM -> weight for one item; `get` like a dict, 0.0 for any other specimen.

    defaults: analyte root -> (verdict, usual non-blood systems) from `analyte_defaults`,
    given only when nothing states the specimen; `weight` applies them.
    """

    def __init__(self, asked: tuple[str, ...], fits: tuple[str, ...] = (),
                 defaults: Mapping[str, tuple[str, tuple[str, ...]]] | None = None) -> None:
        self.asked, self.fits = frozenset(asked), frozenset(fits)
        self.defaults = defaults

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

    def weight(self, system, component=None) -> float:
        """`get`, with the analyte's own default when nothing stated the specimen."""
        base = self.get(system)
        d = self.defaults.get(analyte_root(component)) if self.defaults and component else None
        if not d:
            return base
        verdict, usual = d
        s = str(system or "")
        if "^" in s:
            return 0.0
        if verdict == "not blood":
            return 1.0 if s in usual else (0.5 if base >= 0.5 else 0.0)
        return max(base, 0.5 if s in usual else 0.0)  # split: blood first, usual one close

    def __repr__(self) -> str:
        return (f"SpecimenRule(asked={sorted(self.asked)}, fits={sorted(self.fits)}, "
                f"defaults={'yes' if self.defaults else 'no'})")


def rule_prefs(label: str, fluid: str | None = None,
               defaults: Mapping[str, tuple[str, tuple[str, ...]]] | None = None) -> SpecimenRule:
    """The stated specimen, else blood, serum or plasma (Aram's default), with the analyte
    exceptions in *defaults* when given."""
    found = stated(label, fluid)
    if found:
        return SpecimenRule(*found)
    return SpecimenRule(BLOOD, BLOOD_FITS, defaults)


def names_specimen(label: str, fluid: str | None = None) -> bool:
    """Whether the label or the fluid names a specimen (blood counts as one when named)."""
    return stated(label, fluid) is not None


# ---- exceptions to the blood default, from LOINC's usage ranks
NOT_BLOOD_SHARE = 0.75  # usage share outside blood for "not blood"
SPLIT_SHARE = 0.25  # usage share outside blood for "split"
SPLIT_CODE_SHARE = 0.75  # share of ranked codes outside blood, any role, for "split"
MIN_CODES = 4  # ranked codes in any role before a code-count verdict counts
USUAL_SHARE = 0.1  # a non-blood system with this share of the analyte's non-blood usage


def specimen_class(system) -> str:
    """blood, urine, csf, body fluid, stool, unspecified (XXX), other person (^...), other."""
    s = str(system or "")
    if "^" in s:
        return "other person"
    if s == "XXX":
        return "unspecified"
    if s in BLOOD or s in BLOOD_FITS or any(p in BLOOD for p in s.split("/")) and "+" not in s:
        return "blood"
    if s.startswith("Urine"):
        return "urine"
    if s == "CSF":
        return "csf"
    if s.endswith(" fld"):
        return "body fluid"
    if s.startswith("Stool"):
        return "stool"
    return "other"


def usage_profile(table: pd.DataFrame) -> pd.DataFrame:
    """Per analyte (root of COMPONENT): how often industry measures it outside blood.

    table: LOINC codes with COMPONENT, SYSTEM and common_test_rank (or common_rank);
    CLASSTYPE and STATUS, when present, keep active lab codes. Only ranked codes count.
    usage weight of a code = 1 / COMMON_TEST_RANK, a Zipf-like stand-in for test volume.
    XXX and other-person codes count toward neither side.
    """
    t = table.copy()
    rank = t["common_test_rank"] if "common_test_rank" in t else t["common_rank"]
    t["rank"] = pd.to_numeric(rank, errors="coerce")
    keep = t["rank"].gt(0) & t["rank"].lt(float("inf"))
    if "CLASSTYPE" in t:
        keep &= t["CLASSTYPE"].astype(str).eq("1")
    if "STATUS" in t:
        keep &= t["STATUS"].eq("ACTIVE")
    t = t[keep].assign(klass=lambda d: d["SYSTEM"].map(specimen_class),
                       w=lambda d: 1.0 / d["rank"], root=lambda d: d["COMPONENT"].map(analyte_root))
    sided = t[~t["klass"].isin(["unspecified", "other person"])]
    blood_w = sided[sided["klass"].eq("blood")].groupby("root")["w"].sum()
    other = sided[~sided["klass"].eq("blood")]
    other_w = other.groupby("root")["w"].sum()
    best = t.sort_values("rank").groupby("root").first()
    # any role: every analyte a component names ('Albumin/Creatinine' counts for both)
    roles = sided.assign(any_root=sided["COMPONENT"].map(
        lambda c: sorted({analyte_root(p) for p in str(c).split("/") if p.strip()})))
    roles = roles.explode("any_root")
    n_any = roles.groupby("any_root").size()
    n_any_other = roles[~roles["klass"].eq("blood")].groupby("any_root").size()
    by_sys = other.groupby(["root", "SYSTEM"])["w"].sum()
    roots = sorted(set(t["root"]) | set(n_any.index))
    out = pd.DataFrame(index=pd.Index(roots, name="analyte"))
    out["n_codes"] = t.groupby("root").size().reindex(roots).fillna(0).astype(int)
    out["best_code"] = best["LOINC_NUM"].reindex(roots) if "LOINC_NUM" in best else ""
    out["best_rank"] = best["rank"].reindex(roots)
    out["best_system"] = best["SYSTEM"].reindex(roots)
    bw, ow = blood_w.reindex(roots).fillna(0), other_w.reindex(roots).fillna(0)
    out["usage_non_blood"] = (ow / (bw + ow)).where(bw + ow > 0)
    out["codes_any_role"] = n_any.reindex(roots).fillna(0).astype(int)
    out["code_share_non_blood"] = (n_any_other.reindex(roots).fillna(0)
                                   / n_any.reindex(roots)).where(n_any.reindex(roots) > 0)
    usual = {}
    for root, g in by_sys.groupby(level=0):
        g = g.droplevel(0)
        usual[root] = tuple(g[g / g.sum() >= USUAL_SHARE].sort_values(ascending=False).index)
    out["usual_non_blood"] = [", ".join(usual.get(r, ())) for r in roots]
    best_other = out["best_system"].map(lambda x: specimen_class(x) not in ("blood",))
    not_blood = out["usage_non_blood"].ge(NOT_BLOOD_SHARE) & best_other
    split = ~not_blood & (out["usage_non_blood"].ge(SPLIT_SHARE)
                          | (out["code_share_non_blood"].ge(SPLIT_CODE_SHARE)
                             & out["codes_any_role"].ge(MIN_CODES)))
    out["default"] = "blood"
    out.loc[split, "default"] = "split"
    out.loc[not_blood, "default"] = "not blood"
    out.loc[out["usage_non_blood"].isna() & out["code_share_non_blood"].isna(), "default"] = ""
    return out


def analyte_defaults(profile: pd.DataFrame) -> dict[str, tuple[str, tuple[str, ...]]]:
    """analyte root -> (verdict, usual non-blood systems), for "not blood" and "split" rows."""
    rows = profile[profile["default"].isin(["not blood", "split"])]
    return {a: (r["default"], tuple(x for x in r["usual_non_blood"].split(", ") if x))
            for a, r in rows.iterrows()}
