"""Families of related LOINC codes, from the LOINC release alone.

Every LOINC term is named by six parts: component, property, time, system,
scale and method. LOINC writes generality into those parts, so a more
general term can be recognised from its parts:

- system "XXX" or "{Specimen}" is an unspecified specimen ("in Specimen");
  "/" means or ("Ser/Plas" = serum or plasma; "Ser/Plas/Bld"); a dot narrows
  ("Bld.dot", "Plr fld.spun"); "+" means two specimens used together and is
  never an umbrella; "^Fetus", "^Donor"... (super system) name whose specimen
- an empty method is the method-less term; a dot narrows a method
  ("IA" -> "IA.rapid", "Microscopy.light" -> "Microscopy.light.HPF")
- scale "OrdQn" covers "Ord" and "Qn"; property "MSCnc" covers "MCnc" and
  "SCnc" ("MSRat": "MRat", "SRat"); time "XXX" is an unspecified duration
  (covers "24H", "12H"...), "*" any time
- property "{Measurement}" with time and scale "-" is LOINC's collating term
  (2.83, status TRIAL): one code per analyte and specimen that "collates
  similar measurements" for orders and may not carry a result; "-" on time or
  scale leaves that part open

A few specimen rules are not LOINC notation but domain knowledge, and are
kept apart (CURATED_SYSTEMS) so they can be switched off: whole blood covers
its arterial, venous, capillary... forms, plasma covers platelet-poor and
platelet-rich plasma, "Body fld" covers the named body fluids.

`subsumes(a, b)` says whether term a is an umbrella of term b: same
component, and on every other part a's value equals or covers b's.
`relate(a, b)` places any two terms on a ladder from the same concept to
unrelated. The release may not be redistributed: keep every table built
from it out of git.
"""
from __future__ import annotations

import re
import zipfile
from collections.abc import Mapping
from functools import cache
from pathlib import Path

import pandas as pd

AXES = ("COMPONENT", "PROPERTY", "TIME_ASPCT", "SYSTEM", "SCALE_TYP", "METHOD_TYP")
SHORT = dict(zip(AXES, ("component", "property", "time", "system", "scale", "method"),
                 strict=True))
LOINC_COLUMNS = ["LOINC_NUM", *AXES, "STATUS", "CLASS", "CLASSTYPE", "LONG_COMMON_NAME",
                 "ORDER_OBS", "COMMON_TEST_RANK"]

GENERIC_SYSTEMS = frozenset({"XXX", "{Specimen}"})
# Domain knowledge, not LOINC notation: specimen -> narrower specimens LOINC writes apart.
CURATED_SYSTEMS = {
    "Bld": frozenset({"BldA", "BldV", "BldC", "BldMV", "BldP", "BldCV", "BldCRRT", "BldCo"}),
    "BldCo": frozenset({"BldCoA", "BldCoV", "BldCoMV"}),
    "Plas": frozenset({"PPP", "PRP"}),
}
BODY_FLUID = "Body fld"  # curated: covers every "... fld" and CSF, not dialysis fluid
NOT_BODY_FLUIDS = ("Dial fld",)
SCALE_UMBRELLAS = {"OrdQn": frozenset({"Ord", "Qn"})}
PROPERTY_UMBRELLAS = {"MSCnc": frozenset({"MCnc", "SCnc"}), "MSRat": frozenset({"MRat", "SRat"})}
DURATION = re.compile(r"^\d+(\.\d+)?[HDMW]$")
# mass <-> substance (moles) forms of one quantity; ".DF" is the same fraction as a decimal
_MASS_FORM = re.compile(r"^(Ent|Tm|Rel)?M(?=Cnc|Cnt|Rat|Rto|Fr|Crto)")

# The relation ladder, closest first.
RELATIONS = (
    "same",                  # one code
    "replaced_by",           # MapTo: a deprecated code and its replacement
    "duplicate",             # all six parts equal (only among deprecated codes)
    "umbrella",              # one covers the other: same component, more general elsewhere
    "specimen_or_method",    # same test, only specimen and/or method differ, no cover
    "convertible",           # only property differs, mass vs moles (or % vs decimal)
    "result_type",           # same component, property and/or scale differ
    "timing",                # same component, time differs (and maybe more)
    "analyte_variant",       # same analyte core: divisor, suffix, challenge, adjustment...
    "unrelated",
)


def _v(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip()


def split_system(system: str) -> tuple[str, str]:
    """("Bld", "Fetus") from "Bld^Fetus"; a missing super system is the patient."""
    core, _, sup = _v(system).partition("^")
    sup = sup or "Patient"
    return core, sup


@cache
def _specimen_covers(general: str, specific: str, curated: bool) -> bool:
    """One specimen (no "/" or "+") covers another."""
    if general == specific:
        return True
    if "." in specific and _specimen_covers(general, specific.rsplit(".", 1)[0], curated):
        return True
    if curated:
        narrower = CURATED_SYSTEMS.get(general, frozenset())
        if specific in narrower or any(_specimen_covers(n, specific, True) for n in narrower):
            return True
        if general == BODY_FLUID and (specific.endswith(" fld") or specific == "CSF") \
                and not specific.startswith(NOT_BODY_FLUIDS):
            return True
    return False


@cache
def system_covers(general: str, specific: str, curated: bool = True) -> bool:
    """System *general* covers *specific*: equal, unspecified, an "or" list, or narrower."""
    g_core, g_sup = split_system(general)
    s_core, s_sup = split_system(specific)
    if g_sup != s_sup:
        return False
    if g_core == s_core:
        return True
    if "+" in g_core or "+" in s_core or not s_core:
        return False
    if g_core in GENERIC_SYSTEMS:
        return True
    g_alts, s_alts = g_core.split("/"), s_core.split("/")
    return all(any(_specimen_covers(g, s, curated) for g in g_alts) for s in s_alts)


def method_covers(general: str, specific: str) -> bool:
    general, specific = _v(general), _v(specific)
    return general == specific or general == "" or specific.startswith(general + ".")


COLLATING_PROPERTY = "{Measurement}"
OPEN = "-"  # time or scale left open (collating terms, panels)


def time_covers(general: str, specific: str) -> bool:
    general, specific = _v(general), _v(specific)
    if general == specific or general in ("*", OPEN):
        return True
    return general == "XXX" and bool(DURATION.match(specific))


def scale_covers(general: str, specific: str) -> bool:
    general, specific = _v(general), _v(specific)
    return general in (specific, OPEN) or specific in SCALE_UMBRELLAS.get(general, ())


def property_covers(general: str, specific: str) -> bool:
    general, specific = _v(general), _v(specific)
    return (general in (specific, COLLATING_PROPERTY)
            or specific in PROPERTY_UMBRELLAS.get(general, ()))


def convertible(p: str, q: str) -> bool:
    """Mass vs substance form of one quantity (MCnc/SCnc, MRat/SRat...), or % vs decimal."""
    def norm(x: str) -> str:
        return _MASS_FORM.sub(lambda m: (m.group(1) or "") + "S", _v(x).removesuffix(".DF"))
    return _v(p) != _v(q) and norm(p) == norm(q)


def covered_axes(a: Mapping, b: Mapping, curated: bool = True) -> list[str] | None:
    """Axes on which *a* is more general than *b*, or None when *a* does not cover *b*.

    Same component required. An empty list means the six parts are equal.
    """
    if _v(a["COMPONENT"]) != _v(b["COMPONENT"]):
        return None
    checks = (("PROPERTY", property_covers), ("TIME_ASPCT", time_covers),
              ("SYSTEM", lambda g, s: system_covers(_v(g), _v(s), curated)),
              ("SCALE_TYP", scale_covers), ("METHOD_TYP", method_covers))
    wider = []
    for axis, covers in checks:
        g, s = _v(a[axis]), _v(b[axis])
        if g == s:
            continue
        if not covers(g, s):
            return None
        wider.append(SHORT[axis])
    return wider


def subsumes(a: Mapping, b: Mapping, curated: bool = True) -> bool:
    """*a* is an umbrella of *b*: it covers b and is more general on at least one part."""
    return bool(covered_axes(a, b, curated))


def differing(a: Mapping, b: Mapping) -> tuple[str, ...]:
    return tuple(SHORT[ax] for ax in AXES if _v(a[ax]) != _v(b[ax]))


def analyte_variant_kind(a: Mapping, b: Mapping) -> str:
    """Which component sub-part tells two same-core analytes apart (Part file names)."""
    for part in ("analyte-divisor", "challenge", "adjustment", "analyte-suffix", "count",
                 "analyte-numerator"):
        if _v(a.get(part)) != _v(b.get(part)):
            return {"analyte-divisor": "divisor", "analyte-suffix": "suffix",
                    "analyte-numerator": "numerator"}.get(part, part)
    return "other"


def relate(a: Mapping, b: Mapping, replaced: set[frozenset] | None = None,
           curated: bool = True) -> str:
    """Where two terms sit on RELATIONS. Rows carry LOINC_NUM, AXES and, for the
    analyte level, the Part-file columns analyte-core, analyte-divisor, ..."""
    if a["LOINC_NUM"] == b["LOINC_NUM"]:
        return "same"
    if replaced and frozenset((a["LOINC_NUM"], b["LOINC_NUM"])) in replaced:
        return "replaced_by"
    diff = differing(a, b)
    if not diff:
        return "duplicate"
    if "component" in diff:
        core_a, core_b = _v(a.get("analyte-core")), _v(b.get("analyte-core"))
        return "analyte_variant" if core_a and core_a == core_b else "unrelated"
    if subsumes(a, b, curated) or subsumes(b, a, curated):
        return "umbrella"
    if set(diff) <= {"system", "method"}:
        return "specimen_or_method"
    if diff == ("property",) and convertible(a["PROPERTY"], b["PROPERTY"]):
        return "convertible"
    if "time" in diff:
        return "timing"
    return "result_type"


# ---- reading the release (an extracted folder or the zip)
LOINC_MEMBER = "LoincTable/Loinc.csv"
MAPTO_MEMBER = "LoincTable/MapTo.csv"
SUPPLEMENTARY_MEMBER = "AccessoryFiles/PartFile/LoincPartLink_Supplementary.csv"
PART_MEMBER = "AccessoryFiles/PartFile/Part.csv"
GROUP_MEMBER = "AccessoryFiles/GroupFile/Group.csv"
GROUP_TERMS_MEMBER = "AccessoryFiles/GroupFile/GroupLoincTerms.csv"
PARENT_GROUP_MEMBER = "AccessoryFiles/GroupFile/ParentGroup.csv"
PANELS_MEMBER = "AccessoryFiles/PanelsAndForms/PanelsAndForms.csv"
HIERARCHY_MEMBER = "AccessoryFiles/ComponentHierarchyBySystem/ComponentHierarchyBySystem.csv"
SUBPARTS = ("analyte", "analyte-core", "analyte-divisor", "analyte-suffix", "analyte-numerator",
            "challenge", "adjustment", "count", "system-core", "super-system", "time-core",
            "time-modifier")


def read_member(release: Path, member: str, **kwargs) -> pd.DataFrame:
    """A CSV of the release, from an extracted folder or the zip."""
    release = Path(release)
    kwargs.setdefault("dtype", str)
    kwargs.setdefault("low_memory", False)
    if release.is_dir():
        return pd.read_csv(release / member, **kwargs)
    with zipfile.ZipFile(release) as zf, zf.open(member) as fh:
        return pd.read_csv(fh, **kwargs)


def read_terms(release: Path) -> pd.DataFrame:
    """Loinc.csv (LOINC_COLUMNS) with the component and system sub-parts from the Part file."""
    terms = read_member(release, LOINC_MEMBER, usecols=LOINC_COLUMNS)
    links = read_member(release, SUPPLEMENTARY_MEMBER,
                        usecols=["LoincNumber", "PartName", "LinkTypeName", "Property"])
    links = links[links["LinkTypeName"].isin(["DetailedModel", "SyntaxEnhancement"])]
    links = links.assign(part=links["Property"].str.rsplit("/", n=1).str[-1])
    links = links[links["part"].isin(SUBPARTS)]
    wide = links.groupby(["LoincNumber", "part"])["PartName"].agg("|".join).unstack()
    wide = wide.reindex(columns=list(SUBPARTS))
    return terms.merge(wide, left_on="LOINC_NUM", right_index=True, how="left")


def read_replacements(release: Path) -> set[frozenset]:
    mapto = read_member(release, MAPTO_MEMBER)
    return {frozenset((a, b)) for a, b in mapto[["LOINC", "MAP_TO"]].dropna()
            .itertuples(index=False) if a != b}


def umbrella_edges(terms: pd.DataFrame, curated: bool = True) -> pd.DataFrame:
    """Every (umbrella, member) pair within each component, with the axes widened.

    terms: one row per code with LOINC_NUM and AXES (pass the codes to compare,
    e.g. the non-deprecated ones).
    """
    rows = []
    cols = ["LOINC_NUM", *AXES]
    for _, group in terms[cols].fillna("").groupby("COMPONENT", sort=False):
        if len(group) < 2:
            continue
        recs = group.to_dict("records")
        for a in recs:
            for b in recs:
                if a is b:
                    continue
                wider = covered_axes(a, b, curated)
                if wider:
                    rows.append((a["LOINC_NUM"], b["LOINC_NUM"], ",".join(wider)))
    return pd.DataFrame(rows, columns=["umbrella", "member", "wider_axes"])


def direct_umbrellas(edges: pd.DataFrame) -> pd.DataFrame:
    """Keep the closest umbrellas of each member: drop u when u covers another umbrella of it."""
    ups = edges.groupby("member")["umbrella"].agg(set).to_dict()
    covers = set(zip(edges["umbrella"], edges["member"], strict=True))
    keep = [not any((u, v) in covers for v in ups[m] if v != u)
            for u, m in zip(edges["umbrella"], edges["member"], strict=True)]
    return edges[keep].reset_index(drop=True)


def roots_of(edges: pd.DataFrame) -> dict[str, set[str]]:
    """For each member, its umbrellas that have no umbrella themselves (the tops)."""
    ups = edges.groupby("member")["umbrella"].agg(set).to_dict()
    return {m: {u for u in us if u not in ups} for m, us in ups.items()}


def component_tree(hierarchy: pd.DataFrame) -> tuple[dict[str, str], dict[str, list[str]]]:
    """(code -> its component node, component node -> component nodes above it).

    From ComponentHierarchyBySystem: a code hangs under a "component | system"
    node, which hangs under its component node. Codes LOINC has not placed
    (straight under a class node) get none. Only nodes that are some code's
    component node count as components above, so class headings are left out.
    """
    is_part = hierarchy["CODE"].str.startswith("LP")
    texts = hierarchy[is_part].drop_duplicates("CODE").set_index("CODE")["CODE_TEXT"]
    system_nodes = set(texts[texts.fillna("").str.contains(" | ", regex=False)].index)
    terms = hierarchy[~is_part].dropna(subset=["PATH_TO_ROOT"])
    comp_of: dict[str, str] = {}
    paths: dict[str, list[str]] = {}
    for code, path, parent in terms[["CODE", "PATH_TO_ROOT", "IMMEDIATE_PARENT"]] \
            .itertuples(index=False):
        nodes = path.split(".")
        if parent in system_nodes and len(nodes) >= 2 and code not in comp_of:
            comp_of[code] = nodes[-2]
            paths.setdefault(nodes[-2], nodes[:-2])
    components = set(comp_of.values())
    above = {node: [n for n in path if n in components] for node, path in paths.items()}
    return comp_of, above
