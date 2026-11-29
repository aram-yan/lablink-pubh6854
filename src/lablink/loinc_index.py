"""A per-code index of LOINC families: keys, umbrellas, near-equivalents, a representative.

Built from the LOINC release alone with the rules in loinc_families.py.
`LoincIndex.from_release` reads the release once; `neighbourhood(code)`
answers for one code (what the browser page shows), `table()` writes one
row per code for the whole release (`lablink loinc-index`).

Relations only hold within one component (umbrella, specimen_or_method,
convertible, result_type, timing), within one analyte core (analyte
variants) or through MapTo, so every question is answered on a small group
of codes. The release may not be redistributed: keep outputs out of git.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from lablink import loinc_families as lf

LIVE = ("ACTIVE", "TRIAL", "DISCOURAGED")
NEAR = ("replaced_by", "umbrella", "specimen_or_method", "convertible")
RELATED = ("result_type", "timing", "analyte_variant")
CONCEPT_AXES = ("COMPONENT", "PROPERTY", "TIME_ASPCT", "SCALE_TYP")
REPRESENTATIVE_RULES = (
    "only code",                  # the concept has one code
    "covers the concept",         # one code of the concept covers all the others
    "broader code covers it",     # a code outside the concept (collating, MSCnc...) covers all
    "most used top code",         # else the top code with the best COMMON_TEST_RANK
    "top code covering most",     # else the top code covering the most codes
)


def concept_key(rec) -> str:
    """Test concept: component | property | time | scale (specimen and method vary)."""
    return " | ".join(str(rec[a] or "") for a in CONCEPT_AXES)


class LoincIndex:
    """The release in memory, grouped so each question touches a few codes only."""

    def __init__(self, terms: pd.DataFrame, replaced: set[frozenset],
                 comp_of: dict[str, str] | None = None,
                 above: dict[str, list[str]] | None = None,
                 node_text: dict[str, str] | None = None) -> None:
        cols = ["LOINC_NUM", *lf.AXES, *lf.SUBPARTS, "STATUS", "CLASS", "CLASSTYPE",
                "LONG_COMMON_NAME", "COMMON_TEST_RANK"]
        terms = terms.reindex(columns=cols)
        terms = terms.astype(object).where(terms.notna(), "")
        self.recs = {r["LOINC_NUM"]: r for r in terms.to_dict("records")}
        self.live = [c for c, r in self.recs.items() if r["STATUS"] in LIVE]
        self.by_component: dict[str, list[str]] = defaultdict(list)
        self.by_core: dict[str, list[str]] = defaultdict(list)
        self.by_concept: dict[str, list[str]] = defaultdict(list)
        for c in self.live:
            r = self.recs[c]
            self.by_component[r["COMPONENT"]].append(c)
            self.by_concept[concept_key(r)].append(c)
            if r["analyte-core"]:
                self.by_core[r["analyte-core"]].append(c)
        self.replaced = replaced
        self.mapto: dict[str, set[str]] = defaultdict(set)
        for pair in replaced:
            a, b = tuple(pair)
            self.mapto[a].add(b)
            self.mapto[b].add(a)
        self.comp_of = comp_of or {}
        self.above = above or {}
        self.node_text = node_text or {}
        self._edges: dict[tuple[str, bool], pd.DataFrame] = {}
        self._direct: dict[tuple[str, bool], pd.DataFrame] = {}
        self._search = pd.DataFrame({
            "code": list(self.recs),
            "text": [f"{c} {r['LONG_COMMON_NAME']}".lower() for c, r in self.recs.items()],
            "live": [r["STATUS"] in LIVE for r in self.recs.values()],
            "lab": [r["CLASSTYPE"] == "1" for r in self.recs.values()],
            "rank": [self.rank(c) for c in self.recs],
            "length": [len(r["LONG_COMMON_NAME"]) for r in self.recs.values()],
        })

    @classmethod
    def from_release(cls, release: Path) -> LoincIndex:
        terms = lf.read_terms(release)
        replaced = lf.read_replacements(release)
        hierarchy = lf.read_member(release, lf.HIERARCHY_MEMBER)
        comp_of, above = lf.component_tree(hierarchy)
        node_text = hierarchy.drop_duplicates("CODE").set_index("CODE")["CODE_TEXT"].to_dict()
        return cls(terms, replaced, comp_of, above, node_text)

    # ---- small helpers
    def rank(self, code: str) -> float:
        """COMMON_TEST_RANK as a sort key: 1 is the most used; unranked last."""
        try:
            r = int(float(self.recs[code]["COMMON_TEST_RANK"] or 0))
        except (KeyError, ValueError):
            r = 0
        return r if r > 0 else math.inf

    def edges(self, component: str, curated: bool = True) -> pd.DataFrame:
        """All umbrella pairs inside one component (cached)."""
        key = (component, curated)
        if key not in self._edges:
            group = pd.DataFrame([self.recs[c] for c in self.by_component.get(component, [])],
                                 columns=["LOINC_NUM", *lf.AXES])
            self._edges[key] = lf.umbrella_edges(group, curated)
        return self._edges[key]

    def direct_edges(self, component: str, curated: bool = True) -> pd.DataFrame:
        """The closest-umbrella pairs inside one component (cached)."""
        key = (component, curated)
        if key not in self._direct:
            e = self.edges(component, curated)
            self._direct[key] = lf.direct_umbrellas(e) if len(e) else e
        return self._direct[key]

    def component_path(self, code: str) -> list[str]:
        node = self.comp_of.get(code)
        if not node:
            return []
        return [self.node_text.get(n, n) for n in [*self.above.get(node, []), node]]

    def brief(self, code: str, versus: str | None = None) -> dict:
        """A code for display: name, status, parts, and how it differs from *versus*."""
        r = self.recs[code]
        out = {"code": code, "name": r["LONG_COMMON_NAME"], "status": r["STATUS"],
               "system": r["SYSTEM"], "method": r["METHOD_TYP"],
               "rank": None if math.isinf(self.rank(code)) else int(self.rank(code))}
        if versus is not None and versus in self.recs:
            v = self.recs[versus]
            out["diff"] = [{"axis": lf.SHORT[a], "from": v[a], "to": r[a]}
                           for a in lf.AXES if r[a] != v[a]]
        return out

    # ---- one concept
    def concept(self, code: str, curated: bool = True) -> dict:
        """The code's test concept as a tree of closest umbrellas, with umbrellas from
        outside the concept on top, and the concept's representative."""
        rec = self.recs[code]
        members = self.by_concept.get(concept_key(rec), [])
        if code not in members:  # a deprecated code: show it alone
            members = [code]
        edges = self.edges(rec["COMPONENT"], curated) if rec["STATUS"] in LIVE else \
            pd.DataFrame(columns=["umbrella", "member", "wider_axes"])
        mset = set(members)
        outside = set(edges.loc[edges["member"].isin(mset), "umbrella"]) - mset
        nodes = mset | outside
        sub = edges[edges["umbrella"].isin(nodes) & edges["member"].isin(nodes)]
        direct = lf.direct_umbrellas(sub) if len(sub) else sub
        parents = direct.groupby("member")["umbrella"].agg(list).to_dict()
        children = direct.groupby("umbrella")["member"].agg(list).to_dict()
        tops = sorted((n for n in nodes if n not in parents), key=lambda c: (self.rank(c), c))
        below = edges.groupby("umbrella")["member"].agg(set).to_dict() if len(edges) else {}
        rep, rule = self.representative(members, edges)
        return {
            "key": concept_key(rec), "size": len(members), "members": sorted(members),
            "outside": sorted(outside), "tops": tops,
            "children": {k: sorted(v, key=lambda c: (self.rank(c), c))
                         for k, v in children.items()},
            "parents": parents,
            "covers_count": {n: len(below.get(n, set())) for n in nodes},
            "nodes": {n: self.brief(n, code) for n in nodes},
            "representative": rep, "representative_rule": rule,
        }

    def representative(self, members: list[str], edges: pd.DataFrame) -> tuple[str, str]:
        """One code to stand for a concept, by REPRESENTATIVE_RULES."""
        if len(members) == 1:
            return members[0], "only code"
        mset = set(members)
        ups = edges.groupby("member")["umbrella"].agg(set).to_dict() if len(edges) else {}
        def covers_all(c: str) -> bool:
            return all(c in ups.get(m, set()) for m in mset - {c})
        inside = [c for c in members if covers_all(c)]
        if inside:
            return min(inside, key=lambda c: (self.rank(c), c)), "covers the concept"
        candidates = {u for m in mset for u in ups.get(m, set())} - mset
        outside = [c for c in candidates if covers_all(c)]
        if outside:  # the closest: one that covers no other candidate
            closest = [c for c in outside if not any(c in ups.get(o, set()) for o in outside)]
            return min(closest or outside, key=lambda c: (self.rank(c), c)), \
                "broader code covers it"
        tops = [c for c in members if not (ups.get(c, set()) & mset)]
        ranked = [c for c in tops if not math.isinf(self.rank(c))]
        if ranked:
            return min(ranked, key=lambda c: (self.rank(c), c)), "most used top code"
        below = edges.groupby("umbrella")["member"].agg(set).to_dict() if len(edges) else {}
        return sorted(tops, key=lambda c: (-len(below.get(c, set()) & mset), c))[0], \
            "top code covering most"

    # ---- one code
    def neighbourhood(self, code: str, curated: bool = True, variant_limit: int = 300) -> dict:
        """Everything the browser shows for one code."""
        if code not in self.recs:
            raise KeyError(f"{code} is not a code in this release")
        rec = self.recs[code]
        live = rec["STATUS"] in LIVE
        buckets: dict[str, list[dict]] = {r: [] for r in (*NEAR, *RELATED)}
        above_all, below_all, above_direct, below_direct = set(), set(), set(), set()
        if live:
            edges = self.edges(rec["COMPONENT"], curated)
            above_all = set(edges.loc[edges["member"].eq(code), "umbrella"])
            below_all = set(edges.loc[edges["umbrella"].eq(code), "member"])
            direct = self.direct_edges(rec["COMPONENT"], curated)
            above_direct = set(direct.loc[direct["member"].eq(code), "umbrella"])
            below_direct = set(direct.loc[direct["umbrella"].eq(code), "member"])
            for other in self.by_component[rec["COMPONENT"]]:
                if other == code or other in above_all or other in below_all:
                    continue
                rel = lf.relate(rec, self.recs[other], self.replaced, curated)
                if rel in buckets:
                    buckets[rel].append(self.brief(other, code))
            core = rec["analyte-core"]
            variants = [c for c in self.by_core.get(core, []) if
                        self.recs[c]["COMPONENT"] != rec["COMPONENT"]] if core else []
            variants.sort(key=lambda c: (self.rank(c), c))
            for c in variants[:variant_limit]:
                b = self.brief(c, code)
                b["kind"] = lf.analyte_variant_kind(rec, self.recs[c])
                buckets["analyte_variant"].append(b)
            n_variants = len(variants)
        else:
            n_variants = 0
        buckets["replaced_by"] = [self.brief(c, code) for c in sorted(self.mapto.get(code, ()))
                                  if c in self.recs]
        for rel in ("specimen_or_method", "convertible", "result_type", "timing"):
            buckets[rel].sort(key=lambda b: (math.inf if b["rank"] is None else b["rank"],
                                             b["code"]))
        order = lambda cs: sorted(cs, key=lambda c: (self.rank(c), c))  # noqa: E731
        return {
            "code": code,
            "term": {k: rec[k] for k in ("LONG_COMMON_NAME", "STATUS", "CLASS", "CLASSTYPE",
                                         *lf.AXES, *lf.SUBPARTS)},
            "rank": None if math.isinf(self.rank(code)) else int(self.rank(code)),
            "collating": rec["PROPERTY"] == lf.COLLATING_PROPERTY,
            "component_path": self.component_path(code),
            "above_direct": [self.brief(c, code) for c in order(above_direct)],
            "above_further": [self.brief(c, code) for c in order(above_all - above_direct)],
            "below_direct": [self.brief(c, code) for c in order(below_direct)],
            "below_further_count": len(below_all - below_direct),
            "relations": buckets,
            "analyte_variant_total": n_variants,
            "concept": self.concept(code, curated) if live else None,
            "curated": curated,
        }

    def search(self, query: str, limit: int = 50, lab_only: bool = True,
               include_deprecated: bool = False) -> dict:
        """Codes whose number or long name holds every word of *query*."""
        words = query.lower().split()
        if not words:
            return {"total": 0, "results": []}
        s = self._search
        mask = pd.Series(True, index=s.index)
        if lab_only:
            mask &= s["lab"]
        if not include_deprecated:
            mask &= s["live"]
        for w in words:
            mask &= s["text"].str.contains(w, regex=False)
        hits = s[mask].sort_values(["rank", "length", "code"])["code"].tolist()
        exact = query.strip().upper()
        if exact in self.recs:  # a code typed in full is always found, whatever the filters
            hits = [exact] + [c for c in hits if c != exact]
        return {"total": len(hits), "results": [self.brief(c) for c in hits[:limit]]}

    # ---- the whole release
    def table(self, curated: bool = True) -> pd.DataFrame:
        """One row per code: keys, umbrellas, near-equivalent counts, representative."""
        ups: dict[str, set] = defaultdict(set)
        downs: dict[str, set] = defaultdict(set)
        direct_up: dict[str, set] = defaultdict(set)
        direct_down: dict[str, set] = defaultdict(set)
        counts: dict[str, Counter] = defaultdict(Counter)
        convertible: dict[str, set] = defaultdict(set)
        for comp, codes in self.by_component.items():
            edges = lf.umbrella_edges(pd.DataFrame([self.recs[c] for c in codes],
                                                   columns=["LOINC_NUM", *lf.AXES]), curated)
            for u, m in zip(edges["umbrella"], edges["member"], strict=True):
                ups[m].add(u)
                downs[u].add(m)
            if len(edges):
                d = lf.direct_umbrellas(edges)
                for u, m in zip(d["umbrella"], d["member"], strict=True):
                    direct_up[m].add(u)
                    direct_down[u].add(m)
            recs = [self.recs[c] for c in codes]
            for i in range(len(recs)):
                for j in range(i):
                    a, b = recs[i]["LOINC_NUM"], recs[j]["LOINC_NUM"]
                    if b in ups.get(a, ()) or a in ups.get(b, ()):
                        continue
                    rel = lf.relate(recs[i], recs[j], self.replaced, curated)
                    counts[a][rel] += 1
                    counts[b][rel] += 1
                    if rel == "convertible":
                        convertible[a].add(b)
                        convertible[b].add(a)
            self._edges[(comp, curated)] = edges
        roots = {m: {u for u in us if not ups.get(u)} for m, us in ups.items()}
        memo: dict[str, int] = {}

        def levels(c: str) -> int:
            if c not in memo:
                memo[c] = 0
                memo[c] = 1 + max((levels(u) for u in direct_up.get(c, ())), default=-1)
            return memo[c]

        rep_of: dict[str, tuple[str, str]] = {}
        for key, members in self.by_concept.items():
            comp = self.recs[members[0]]["COMPONENT"]
            rep_of[key] = self.representative(members, self._edges[(comp, curated)])
        core_n = {k: len(v) for k, v in self.by_core.items()}
        comp_core = Counter((r["analyte-core"], r["COMPONENT"])
                            for c, r in self.recs.items() if r["STATUS"] in LIVE)
        join = lambda cs: ";".join(sorted(cs, key=lambda c: (self.rank(c), c)))  # noqa: E731
        rows = []
        for c, r in self.recs.items():
            live = r["STATUS"] in LIVE
            key = concept_key(r)
            rep, rule = rep_of[key] if live else ("", "")
            row = {
                "LOINC_NUM": c, "STATUS": r["STATUS"], "CLASSTYPE": r["CLASSTYPE"],
                "CLASS": r["CLASS"], "LONG_COMMON_NAME": r["LONG_COMMON_NAME"],
                **{a: r[a] for a in lf.AXES}, "analyte_core": r["analyte-core"],
                "concept_key": key if live else "",
                "concept_size": len(self.by_concept[key]) if live else 0,
                "representative": rep, "representative_rule": rule,
                "is_representative": live and rep == c,
                "umbrellas_direct": join(direct_up.get(c, ())),
                "n_umbrellas": len(ups.get(c, ())),
                "top_codes": join(roots.get(c, ())),
                "levels_above": levels(c) if live else 0,
                "covers_direct": join(direct_down.get(c, ())),
                "n_covers": len(downs.get(c, ())),
                "n_specimen_or_method": counts[c]["specimen_or_method"],
                "convertible_with": join(convertible.get(c, ())),
                "n_result_type": counts[c]["result_type"],
                "n_timing": counts[c]["timing"],
                "n_analyte_variants": (core_n.get(r["analyte-core"], 0)
                                       - comp_core[(r["analyte-core"], r["COMPONENT"])])
                if live and r["analyte-core"] else 0,
                "mapto": join(self.mapto.get(c, ())),
                "is_collating": r["PROPERTY"] == lf.COLLATING_PROPERTY,
                "common_test_rank": None if math.isinf(self.rank(c)) else int(self.rank(c)),
                "component_path": " > ".join(self.component_path(c)),
            }
            rows.append(row)
        return pd.DataFrame(rows)
