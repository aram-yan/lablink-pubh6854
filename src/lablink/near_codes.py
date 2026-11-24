"""Near-equivalent LOINC codes: how close a predicted code is to the gold code.

Analysis support, not a pipeline stage. Two codes are compared on the six
LOINC axes (component, property, time, system, scale, method) and on three
accessory files of the LOINC release zip: MapTo (deprecated code ->
replacement), the LOINC Group file (value sets that roll codes up) and
ComponentHierarchyBySystem (component tree with one node per system).

The LOINC release may not be redistributed, so callers keep every table
built from it in git-ignored outputs.
"""
from __future__ import annotations

import zipfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

AXES = ("COMPONENT", "PROPERTY", "TIME_ASPCT", "SYSTEM", "SCALE_TYP", "METHOD_TYP")
AXIS_NAMES = dict(zip(AXES, ("component", "property", "time", "system", "scale", "method"),
                      strict=True))
ONE_AXIS_KINDS = ("method", "property", "scale", "system", "time")
# Mutually exclusive, in the order classify() tests them.
KINDS = (
    "identical", "replacement", "same_axes", *ONE_AXIS_KINDS,
    "same_component", "divisor", "nested_component", "unrelated", "unknown",
)

# Systems that the LOINC "ANYBldSerPl" groups (parent group LG100-4) roll up
# together in release 2.83: whole blood of any site, serum, plasma.
BLOOD_SYSTEMS = frozenset({
    "Bld", "BldA", "BldC", "BldMV", "BldP", "BldV",
    "Plas", "Ser", "Ser/Bld", "Ser/Plas", "Ser/Plas/Bld",
})
# The two properties that parent group LG55-6 (MassMolConc) rolls up.
MASS_MOLAR = frozenset({"MCnc", "SCnc"})
# Parent groups that roll up more than method, blood/serum/plasma or mass/molar:
# time (24 h vs spot urine), property, urine vs sediment, or "everything else"
# (every test for one organism). Sharing one of these is a weak relation.
BROAD_PARENT_GROUPS = frozenset({
    "LG74-7", "LG78-8", "LG80-4", "LG97-8", "LG99-4",       # urine, drugs, susceptibility
    "LG103-8", "LG105-3", "LG106-1",                         # reportable microbiology
    "LG51014-5", "LG51015-2", "LG51016-0", "LG50140-9",      # SARS-CoV-2, pregnancy tests
})

MAPTO_MEMBER = "LoincTable/MapTo.csv"
GROUP_MEMBER = "AccessoryFiles/GroupFile/Group.csv"
GROUP_TERMS_MEMBER = "AccessoryFiles/GroupFile/GroupLoincTerms.csv"
PARENT_GROUP_MEMBER = "AccessoryFiles/GroupFile/ParentGroup.csv"
HIERARCHY_MEMBER = "AccessoryFiles/ComponentHierarchyBySystem/ComponentHierarchyBySystem.csv"

_NESTING_MARKS = (".", "^", "/", " ")
_ACTUAL_NORMAL = " actual/normal"


def _value(v) -> str:
    """An axis value as text; a missing value (no method, say) is the empty string."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return str(v).strip()


def differing_axes(a: Mapping[str, object], b: Mapping[str, object]) -> tuple[str, ...]:
    """Short names of the axes on which two codes differ, in AXES order."""
    return tuple(AXIS_NAMES[ax] for ax in AXES if _value(a.get(ax)) != _value(b.get(ax)))


def nested_components(a: str, b: str) -> bool:
    """True when one component is the other plus a suffix (Calcium / Calcium.ionized).

    The suffix has to start at a LOINC subpart mark (".", "^", "/" or a
    space), so "Iron" does not nest "Ironwood".
    """
    a, b = _value(a), _value(b)
    if not a or not b or a == b:
        return False
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return long_.startswith(short) and long_[len(short)] in _NESTING_MARKS


def split_divisor(component: str) -> tuple[str, str]:
    """(analyte, divisor) of a component: "LDH 1/LDH.total" -> ("LDH 1", "LDH.total").

    LOINC writes a percent-of-normal result as "<analyte> actual/Normal", so
    that suffix is the divisor there.
    """
    component = _value(component)
    if component.lower().endswith(_ACTUAL_NORMAL):
        return component[: -len(_ACTUAL_NORMAL)], "actual/Normal"
    analyte, _, divisor = component.partition("/")
    return analyte, divisor


def classify_axes(a: Mapping[str, object], b: Mapping[str, object],
                  nested: bool = False) -> str:
    """Kind of difference between two codes from their axes alone.

    One of: same_axes, method, property, scale, system, time (only that axis
    differs), same_component (two or more of the other axes differ), divisor
    (same analyte, different or no divisor: a fraction of a total against an
    amount, whatever the other axes), nested_component (one component nests
    the other, by name or because *nested* says the component hierarchy
    does), unrelated.
    """
    diff = differing_axes(a, b)
    if not diff:
        return "same_axes"
    if "component" not in diff:
        return diff[0] if len(diff) == 1 else "same_component"
    if split_divisor(a.get("COMPONENT"))[0] == split_divisor(b.get("COMPONENT"))[0]:
        return "divisor"
    if nested or nested_components(a.get("COMPONENT"), b.get("COMPONENT")):
        return "nested_component"
    return "unrelated"


@dataclass
class LoincRelations:
    """Lookup tables for comparing two LOINC codes; build with `from_zip`."""

    axes: dict[str, dict[str, str]]
    replacements: set[frozenset[str]] = field(default_factory=set)
    groups: dict[str, frozenset[str]] = field(default_factory=dict)
    group_parent: dict[str, str] = field(default_factory=dict)
    parents: dict[str, frozenset[str]] = field(default_factory=dict)
    ancestors: dict[str, frozenset[str]] = field(default_factory=dict)
    component_nodes: dict[str, frozenset[str]] = field(default_factory=dict)

    @classmethod
    def from_tables(
        cls, loinc: pd.DataFrame, mapto: pd.DataFrame | None = None,
        group_terms: pd.DataFrame | None = None, hierarchy: pd.DataFrame | None = None,
    ) -> LoincRelations:
        """loinc: LOINC_NUM + AXES. mapto: LOINC, MAP_TO. group_terms: LoincNumber,
        GroupId, optionally ParentGroupId (active groups only). hierarchy: CODE,
        PATH_TO_ROOT, IMMEDIATE_PARENT, CODE_TEXT.

        A code's component node is the node above its "component | system"
        node. Codes LOINC has not placed yet hang straight under a class node
        (no " | " in its text) and get no component node.
        """
        ax = loinc.set_index("LOINC_NUM")[list(AXES)]
        axes = {code: {k: _value(v) for k, v in row.items()} for code, row in
                ax.to_dict(orient="index").items()}
        rel = cls(axes=axes)
        if mapto is not None:
            rel.replacements = {frozenset((a, b)) for a, b in
                                mapto[["LOINC", "MAP_TO"]].dropna().itertuples(index=False)
                                if a != b}
        if group_terms is not None:
            rel.groups = {code: frozenset(ids) for code, ids in
                          group_terms.groupby("LoincNumber")["GroupId"]}
            if "ParentGroupId" in group_terms.columns:
                rel.group_parent = dict(group_terms[["GroupId", "ParentGroupId"]]
                                        .drop_duplicates().itertuples(index=False))
        if hierarchy is not None:
            is_part = hierarchy["CODE"].str.startswith("LP")
            texts = hierarchy[is_part].drop_duplicates("CODE").set_index("CODE")["CODE_TEXT"]
            system_nodes = set(texts[texts.fillna("").str.contains(" | ", regex=False)].index)
            terms = hierarchy[~is_part].dropna(subset=["PATH_TO_ROOT"])
            parents: dict[str, set[str]] = {}
            ancestors: dict[str, set[str]] = {}
            comp_nodes: dict[str, set[str]] = {}
            for code, path, parent in terms[["CODE", "PATH_TO_ROOT", "IMMEDIATE_PARENT"]] \
                    .itertuples(index=False):
                nodes = path.split(".")
                parents.setdefault(code, set()).add(parent)
                ancestors.setdefault(code, set()).update(nodes[:-1])
                if parent in system_nodes and len(nodes) >= 2:
                    comp_nodes.setdefault(code, set()).add(nodes[-2])
            rel.parents = {k: frozenset(v) for k, v in parents.items()}
            rel.ancestors = {k: frozenset(v) for k, v in ancestors.items()}
            rel.component_nodes = {k: frozenset(v) for k, v in comp_nodes.items()}
        return rel

    @classmethod
    def from_zip(cls, zip_path: Path, loinc: pd.DataFrame) -> LoincRelations:
        """Read MapTo, the active LOINC groups and the component hierarchy from the zip."""
        with zipfile.ZipFile(zip_path) as zf:
            mapto = read_member(zf, MAPTO_MEMBER)
            groups = read_member(zf, GROUP_MEMBER)
            terms = read_member(zf, GROUP_TERMS_MEMBER)
            hierarchy = read_member(zf, HIERARCHY_MEMBER)
        return cls.from_tables(loinc, mapto, active_group_terms(terms, groups), hierarchy)

    def shared_groups(self, a: str, b: str) -> frozenset[str]:
        return self.groups.get(a, frozenset()) & self.groups.get(b, frozenset())

    def same_parent(self, a: str, b: str) -> bool:
        """Same node of ComponentHierarchyBySystem: same component and system."""
        return bool(self.parents.get(a, frozenset()) & self.parents.get(b, frozenset()))

    def hierarchy_nested(self, a: str, b: str) -> bool:
        """One code's component node lies on the other code's path to the root."""
        return bool(self.component_nodes.get(a, frozenset()) & self.ancestors.get(b, frozenset())
                    or self.component_nodes.get(b, frozenset())
                    & self.ancestors.get(a, frozenset()))

    def kind(self, a: str, b: str) -> str:
        if a == b:
            return "identical"
        if frozenset((a, b)) in self.replacements:
            return "replacement"
        if a not in self.axes or b not in self.axes:
            return "unknown"
        return classify_axes(self.axes[a], self.axes[b], nested=self.hierarchy_nested(a, b))

    def describe(self, a: str, b: str) -> dict:
        """Everything the near-equivalence rules need about one pair of codes."""
        kind = self.kind(a, b)
        ax_a, ax_b = self.axes.get(a, {}), self.axes.get(b, {})
        shared = self.shared_groups(a, b)
        return {
            "kind": kind,
            "differing_axes": ",".join(differing_axes(ax_a, ax_b)) if ax_a and ax_b else "",
            "same_group": bool(shared),
            "same_narrow_group": any(self.group_parent.get(g) not in BROAD_PARENT_GROUPS
                                     for g in shared),
            "shared_groups": ",".join(sorted(shared)),
            "shared_parent_groups": ",".join(sorted({self.group_parent.get(g, "?")
                                                     for g in shared})),
            "same_hierarchy_node": self.same_parent(a, b),
            "blood_pair": (kind == "system" and ax_a["SYSTEM"] in BLOOD_SYSTEMS
                           and ax_b["SYSTEM"] in BLOOD_SYSTEMS),
            "mass_molar_pair": (kind == "property"
                                and {ax_a["PROPERTY"], ax_b["PROPERTY"]} == MASS_MOLAR),
        }


# Each rule says when an answer that is not the gold code would count as
# near-equivalent to it. LOINC_ROLLUP is what LOINC's own files roll up:
# MapTo, method, blood/serum/plasma, mass/molar, and the narrow groups.
NEAR_RULES: dict[str, Callable[[Mapping], bool]] = {
    "replacement": lambda d: d["kind"] == "replacement",
    "method_only": lambda d: d["kind"] == "method",
    "blood_system_only": lambda d: d["blood_pair"],
    "mass_molar_only": lambda d: d["mass_molar_pair"],
    "same_loinc_group": lambda d: d["same_group"],
    "same_narrow_group": lambda d: d["same_narrow_group"],
    "any_one_axis": lambda d: d["kind"] in ONE_AXIS_KINDS,
}
LOINC_ROLLUP = ("replacement", "method_only", "blood_system_only", "mass_molar_only",
                "same_narrow_group")
NEAR_RULES["loinc_rollup"] = lambda d: any(NEAR_RULES[r](d) for r in LOINC_ROLLUP)
# The relation used to measure how crowded a candidate list is.
NEAR_RULES["close"] = lambda d: NEAR_RULES["loinc_rollup"](d) or NEAR_RULES["any_one_axis"](d)


def read_member(zf: zipfile.ZipFile, member: str) -> pd.DataFrame:
    with zf.open(member) as fh:
        return pd.read_csv(fh, dtype=str, low_memory=False)


def active_group_terms(terms: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """GroupLoincTerms rows whose group has Status Active, with its ParentGroupId."""
    active = groups.loc[groups["Status"].eq("Active"), ["GroupId", "ParentGroupId"]]
    return terms.merge(active, on="GroupId", how="inner")


def clusters(codes: Iterable[str], related: Callable[[str, str], bool]) -> list[int]:
    """Cluster label per code: connected components of *related*, numbered in list order.

    The first code gets cluster 0, and a new number is given whenever a code
    is related to no earlier code, so the labels follow the list's ranking.
    """
    codes = list(codes)
    parent = list(range(len(codes)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(codes)):
        for j in range(i):
            if related(codes[i], codes[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    labels: dict[int, int] = {}
    return [labels.setdefault(find(i), len(labels)) for i in range(len(codes))]
