"""Near-equivalent and umbrella LOINC codes across the whole LOINC release.

Reads only the LOINC release (an extracted folder or the zip); no hospital
data. Writes TSV tables to --out. They hold LOINC content: keep --out
git-ignored (results/ is).

    PYTHONPATH=src python tools/loinc_families/analyse.py \
        --release /path/to/Loinc_2.83 --out results/loinc_families
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from lablink import loinc_families as lf

LIVE = ("ACTIVE", "TRIAL", "DISCOURAGED")
BROAD_PARENTS = {"LG74-7", "LG78-8", "LG80-4", "LG97-8", "LG99-4", "LG103-8", "LG105-3",
                 "LG106-1", "LG51014-5", "LG51015-2", "LG51016-0", "LG50140-9"}


def system_rule(general: str, specific: str) -> str:
    """Which rule lets *general* cover *specific* (systems that differ)."""
    g, _ = lf.split_system(general)
    s, _ = lf.split_system(specific)
    if g in lf.GENERIC_SYSTEMS:
        return f"unspecified ({g})"
    if lf.system_covers(general, specific, curated=False):
        return "or-list (/)" if "/" in g else "dot narrows"
    if lf.BODY_FLUID in g.split("/"):
        return "curated: body fluid"
    if s.startswith(("PPP", "PRP")):
        return "curated: plasma"
    return "curated: blood"


def profile(terms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lab = terms[terms["CLASSTYPE"].eq("1")]
    for scope, df in (("all classes", terms), ("lab (CLASSTYPE 1)", lab)):
        sysv, meth = df["SYSTEM"].fillna(""), df["METHOD_TYP"].fillna("")
        core = sysv.map(lambda s: lf.split_system(s)[0])
        sup = sysv.map(lambda s: lf.split_system(s)[1])
        measures = {
            "live codes": len(df),
            **{f"distinct {lf.SHORT[a]} values": int(df[a].nunique()) for a in lf.AXES},
            "system unspecified (XXX)": int(core.eq("XXX").sum()),
            "system unspecified ({Specimen})": int(core.eq("{Specimen}").sum()),
            "system is an or-list (/)": int(core.str.contains("/").sum()),
            "system uses two specimens (+)": int(core.str.contains(r"\+").sum()),
            "system narrowed by a dot": int(core.str.contains(r"\.").sum()),
            "system of someone else (super system not the patient)": int(sup.ne("Patient").sum()),
            "method-less": int(meth.eq("").sum()),
            "method narrowed by a dot": int(meth.str.contains(r"\.").sum()),
            "method placeholder ({...})": int(meth.str.startswith("{").sum()),
            "collating terms (property {Measurement})":
                int(df["PROPERTY"].eq(lf.COLLATING_PROPERTY).sum()),
            "scale OrdQn": int(df["SCALE_TYP"].eq("OrdQn").sum()),
            "property MSCnc or MSRat": int(df["PROPERTY"].isin(["MSCnc", "MSRat"]).sum()),
            "time XXX (unspecified duration) or *": int(df["TIME_ASPCT"].isin(["XXX", "*"]).sum()),
            "component with a divisor": int(df["analyte-divisor"].notna().sum()),
            "component with a challenge": int(df["challenge"].notna().sum()),
            "component with an adjustment": int(df["adjustment"].notna().sum()),
            "component with a suffix": int(df["analyte-suffix"].notna().sum()),
        }
        rows += [{"scope": scope, "measure": k, "value": v} for k, v in measures.items()]
    return pd.DataFrame(rows)


def differs_only_in_specimen(a: str, b: str) -> bool:
    """Two long names are the same words except a specimen phrase after "in" or "of"."""
    wa, wb = str(a).split(), str(b).split()
    i = 0
    while i < min(len(wa), len(wb)) and wa[i] == wb[i]:
        i += 1
    j = 0
    while j < min(len(wa), len(wb)) - i and wa[-1 - j] == wb[-1 - j]:
        j += 1
    if i == 0 or i == len(wa) and i == len(wb):
        return False
    tail = wa[len(wa) - j:] if j else []
    return wa[i - 1] in ("in", "of") and (not tail or tail[0] in ("by", "--"))


def longest_chain(direct: pd.DataFrame) -> dict[str, int]:
    """Umbrella levels above each code (0 = no umbrella), over direct edges."""
    ups = direct.groupby("member")["umbrella"].agg(list).to_dict()
    memo: dict[str, int] = {}

    def depth(code: str) -> int:
        if code not in memo:
            memo[code] = 0
            memo[code] = 1 + max((depth(u) for u in ups.get(code, [])), default=-1)
        return memo[code]

    return {c: depth(c) for c in ups}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", type=Path, required=True,
                    help="extracted LOINC release folder (Loinc_2.83) or its zip")
    ap.add_argument("--out", type=Path, default=Path("results/loinc_families"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    terms_all = lf.read_terms(args.release)
    replaced = lf.read_replacements(args.release)
    terms = terms_all[terms_all["STATUS"].isin(LIVE)].reset_index(drop=True)
    lab = terms[terms["CLASSTYPE"].eq("1")]
    info = terms.set_index("LOINC_NUM")
    keep = ["LOINC_NUM", *lf.AXES, *lf.SUBPARTS]
    recs = {r["LOINC_NUM"]: r for r in terms_all[keep].fillna("").to_dict("records")}
    print(f"{len(terms_all):,} codes, {len(terms):,} live, {len(lab):,} live lab "
          f"({time.time() - t0:.0f}s)")

    # ---- the parts
    profile(terms).to_csv(out / "axes_profile.tsv", sep="\t", index=False)
    status = terms_all.groupby(["CLASSTYPE", "STATUS"]).size().rename("codes").reset_index()
    status.to_csv(out / "status_by_classtype.tsv", sep="\t", index=False)

    # ---- umbrellas: every live code against every other code of its component
    edges = lf.umbrella_edges(terms)
    edges["curated_only"] = [
        lf.covered_axes(recs[u], recs[m], curated=False) is None
        for u, m in zip(edges["umbrella"], edges["member"], strict=True)]
    edges["classtype"] = edges["member"].map(info["CLASSTYPE"])
    sysw = edges["wider_axes"].str.contains("system")
    edges["system_rule"] = ""
    edges.loc[sysw, "system_rule"] = [
        system_rule(info.at[u, "SYSTEM"], info.at[m, "SYSTEM"])
        for u, m in zip(edges.loc[sysw, "umbrella"], edges.loc[sysw, "member"], strict=True)]
    direct = lf.direct_umbrellas(edges[["umbrella", "member", "wider_axes"]])
    direct = direct.merge(edges, on=["umbrella", "member", "wider_axes"], how="left")
    roots = lf.roots_of(edges)
    depth = longest_chain(direct)
    print(f"umbrella edges {len(edges):,}, direct {len(direct):,} ({time.time() - t0:.0f}s)")

    def edge_table(e: pd.DataFrame) -> pd.DataFrame:
        e = e.assign(umbrella_name=e["umbrella"].map(info["LONG_COMMON_NAME"]),
                     member_name=e["member"].map(info["LONG_COMMON_NAME"]),
                     umbrella_system=e["umbrella"].map(info["SYSTEM"]),
                     member_system=e["member"].map(info["SYSTEM"]),
                     umbrella_method=e["umbrella"].map(info["METHOD_TYP"]),
                     member_method=e["member"].map(info["METHOD_TYP"]))
        return e

    edge_table(direct).to_csv(out / "umbrella_edges_direct.tsv", sep="\t", index=False)

    summary = []
    for scope, cls in (("all classes", None), ("lab", "1")):
        e = edges if cls is None else edges[edges["classtype"].eq(cls)]
        d = direct if cls is None else direct[direct["classtype"].eq(cls)]
        pool = terms if cls is None else lab
        members = set(e["member"])
        umbrellas = set(e["umbrella"])
        single_root = sum(1 for m in members if len(roots[m]) == 1)
        depths = pd.Series([depth[m] for m in members]) if members else pd.Series(dtype=int)
        rows = {
            "live codes": len(pool),
            "codes with at least one umbrella": len(members),
            "codes that are an umbrella of another": len(umbrellas),
            "codes in an umbrella relation (either side)": len(members | umbrellas),
            "umbrella pairs (all)": len(e),
            "umbrella pairs (direct, closest umbrella only)": len(d),
            "umbrella pairs that need a curated specimen rule": int(e["curated_only"].sum()),
            "codes whose umbrellas lead to one top code": single_root,
            "codes whose umbrellas lead to two or more top codes": len(members) - single_root,
            "most umbrella levels above a code": int(depths.max()) if len(depths) else 0,
            "codes covered by a collating term ({Measurement})": int(e.loc[
                e["umbrella"].map(info["PROPERTY"]).eq(lf.COLLATING_PROPERTY), "member"]
                .nunique()),
            "collating terms that cover at least one code": int(e.loc[
                e["umbrella"].map(info["PROPERTY"]).eq(lf.COLLATING_PROPERTY), "umbrella"]
                .nunique()),
            "codes with an 'in Specimen' twin (only the system differs, unspecified)": int(
                e.loc[e["wider_axes"].eq("system")
                      & e["system_rule"].str.startswith("unspecified"), "member"].nunique()),
        }
        summary += [{"scope": scope, "measure": k, "value": v} for k, v in rows.items()]
        by_axes = d.groupby("wider_axes").size().sort_values(ascending=False)
        summary += [{"scope": scope, "measure": f"direct pairs widening: {k}", "value": int(v)}
                    for k, v in by_axes.items()]
        by_rule = d.loc[d["system_rule"].ne(""), "system_rule"].value_counts()
        summary += [{"scope": scope, "measure": f"direct pairs, system rule: {k}", "value": int(v)}
                    for k, v in by_rule.items()]
    pd.DataFrame(summary).to_csv(out / "umbrella_summary.tsv", sep="\t", index=False)

    # ---- test-concept families: same component, property, time, scale (specimen/method vary)
    key = ["COMPONENT", "PROPERTY", "TIME_ASPCT", "SCALE_TYP"]
    fam = lab.fillna({"METHOD_TYP": ""}).groupby(key, dropna=False)
    fam_rows = []
    sizes = fam.size()
    ups = edges.groupby("member")["umbrella"].agg(set).to_dict()
    rank = pd.to_numeric(info["COMMON_TEST_RANK"], errors="coerce").fillna(0)
    for k, g in fam:
        if len(g) < 2:
            continue
        codes = set(g["LOINC_NUM"])
        covering = [c for c in codes if all(c in ups.get(o, set()) for o in codes - {c})]
        ranked = rank.reindex(list(codes))
        ranked = ranked[ranked > 0]
        most_used = ranked.idxmin() if len(ranked) else ""
        top = {c for c in codes if not (ups.get(c, set()) & codes)}
        fam_rows.append({
            "component": k[0], "property": k[1], "time": k[2], "scale": k[3],
            "n_codes": len(codes), "n_systems": g["SYSTEM"].nunique(),
            "n_methods": g["METHOD_TYP"].nunique(),
            "covering_code": covering[0] if covering else "",
            "n_top_codes": len(top),
            "most_used_code": most_used,
            "most_used_is_top": bool(most_used and most_used in top),
        })
    fams = pd.DataFrame(fam_rows)
    fams.to_csv(out / "test_concept_families.tsv", sep="\t", index=False)
    fam_summary = {
        "lab test concepts (component, property, time, scale)": int(len(sizes)),
        "concepts with two or more codes": int((sizes > 1).sum()),
        "codes in those concepts": int(sizes[sizes > 1].sum()),
        "largest concept, codes": int(sizes.max()),
        "multi-code concepts with one code covering all others":
            int(fams["covering_code"].ne("").sum()),
        "multi-code concepts with one top code": int(fams["n_top_codes"].eq(1).sum()),
        "multi-code concepts with a LOINC common-test code":
            int(fams["most_used_code"].ne("").sum()),
        "... where the most used code is a top code": int(fams["most_used_is_top"].sum()),
    }
    size_bins = pd.cut(sizes[sizes > 1], [1, 2, 3, 5, 10, 20, 1000],
                       labels=["2", "3", "4-5", "6-10", "11-20", "21+"]).value_counts().sort_index()
    fam_summary.update({f"concepts with {b} codes": int(v) for b, v in size_bins.items()})
    pd.DataFrame(list(fam_summary.items()), columns=["measure", "value"]).to_csv(
        out / "test_concepts_summary.tsv", sep="\t", index=False)
    print(f"families done ({time.time() - t0:.0f}s)")

    # ---- the relation ladder over every pair of live lab codes sharing a component
    rel_counts: Counter = Counter()
    examples: dict[str, list] = {}
    for _, g in lab.groupby("COMPONENT"):
        crecs = [recs[c] for c in g["LOINC_NUM"]]
        for i in range(len(crecs)):
            for j in range(i):
                r = lf.relate(crecs[i], crecs[j], replaced)
                rel_counts[r] += 1
                if len(examples.setdefault(r, [])) < 8 and len(crecs) < 12:
                    examples[r].append((crecs[j]["LOINC_NUM"], crecs[i]["LOINC_NUM"]))
    # analyte variants: same analyte core, different component
    core = lab.dropna(subset=["analyte-core"])
    variant_kinds: Counter = Counter()
    n_core_pairs = 0
    for _, g in core.groupby("analyte-core"):
        if g["COMPONENT"].nunique() < 2:
            continue
        n = len(g)
        per_comp = g.groupby("COMPONENT").size()
        same_comp = int((per_comp * (per_comp - 1) // 2).sum())
        n_core_pairs += n * (n - 1) // 2 - same_comp
        comps = g.drop_duplicates("COMPONENT").to_dict("records")
        for i in range(len(comps)):
            for j in range(i):
                kind = lf.analyte_variant_kind(comps[i], comps[j])
                variant_kinds[kind] += 1
                if len(examples.setdefault(f"analyte_variant:{kind}", [])) < 6:
                    examples[f"analyte_variant:{kind}"].append(
                        (comps[j]["LOINC_NUM"], comps[i]["LOINC_NUM"]))
    ladder = [{"relation": r, "pairs": rel_counts.get(r, 0)} for r in lf.RELATIONS
              if r not in ("same", "analyte_variant", "unrelated")]
    ladder.append({"relation": "analyte_variant (code pairs, same core, other component)",
                   "pairs": n_core_pairs})
    ladder += [{"relation": f"  component pairs differing in {k}", "pairs": v}
               for k, v in variant_kinds.most_common()]
    pd.DataFrame(ladder).to_csv(out / "relation_ladder_lab.tsv", sep="\t", index=False)
    print(f"ladder done ({time.time() - t0:.0f}s)")

    # ---- component umbrellas: LOINC's component tree (Calcium > Calcium.ionized)
    hier = lf.read_member(args.release, lf.HIERARCHY_MEMBER)
    comp_of, above = lf.component_tree(hier)
    node_text = hier.drop_duplicates("CODE").set_index("CODE")["CODE_TEXT"]
    labc = lab[["LOINC_NUM", "SYSTEM"]].assign(node=lab["LOINC_NUM"].map(comp_of))
    placed = labc.dropna(subset=["node"])
    lab_nodes = set(placed["node"])
    by_node_sys = placed.groupby(["node", "SYSTEM"]).size().to_dict()
    nested_codes, nested_pairs, cex = 0, 0, []
    for _code, system, node in placed.itertuples(index=False):
        ups = [u for u in above.get(node, []) if u in lab_nodes]
        if ups:
            nested_codes += 1
            hits = sum(by_node_sys.get((u, system), 0) for u in ups)
            nested_pairs += hits
            if hits and len(cex) < 12 and len(ups) == 1:
                cex.append((node_text.get(ups[0], ups[0]), node_text.get(node, node), system))
    comp_rows = {
        "live lab codes placed in the component tree": len(placed),
        "component nodes holding live lab codes": len(lab_nodes),
        "... nested under another such component": sum(1 for n in lab_nodes if any(
            u in lab_nodes for u in above.get(n, []))),
        "live lab codes whose component sits under another component": nested_codes,
        "code pairs: same system, one component nested in the other": nested_pairs,
    }
    pd.DataFrame(list(comp_rows.items()), columns=["measure", "value"]).to_csv(
        out / "component_tree.tsv", sep="\t", index=False)
    pd.DataFrame(cex, columns=["component_above", "component", "system"]).to_csv(
        out / "component_tree_examples.tsv", sep="\t", index=False)

    # ---- deprecated codes and their replacements
    mrows = []
    for pair in replaced:
        a, b = sorted(pair)
        if a in recs and b in recs:
            mrows.append(lf.relate(recs[a], recs[b]))
    pd.Series(mrows).value_counts().rename_axis("relation of deprecated code to its "
                                                "replacement, by parts").rename("pairs") \
        .reset_index().to_csv(out / "mapto_relations.tsv", sep="\t", index=False)

    # ---- LOINC's own groupings, read against these rules
    groups = lf.read_member(args.release, lf.GROUP_MEMBER)
    gterms = lf.read_member(args.release, lf.GROUP_TERMS_MEMBER)
    parents = lf.read_member(args.release, lf.PARENT_GROUP_MEMBER)
    active = groups[groups["Status"].eq("Active")]
    gt = gterms.merge(active[["GroupId", "ParentGroupId", "Archetype"]], on="GroupId",
                      suffixes=("_t", ""))
    gt = gt[gt["LoincNumber"].isin(info.index)]
    arows = []
    gt = gt[gt["LoincNumber"].map(info["CLASSTYPE"]).eq("1")]  # lab groups only
    for gid, g in gt.dropna(subset=["Archetype"]).groupby("GroupId"):
        arch = g["Archetype"].iloc[0]
        if arch not in info.index or info.at[arch, "CLASSTYPE"] != "1":
            continue
        ra = recs[arch]
        for m in g["LoincNumber"]:
            if m == arch:
                continue
            rm = recs[m]
            arows.append({"parent": g["ParentGroupId"].iloc[0], "group": gid,
                          "archetype": arch, "member": m,
                          "archetype_covers_member": lf.subsumes(ra, rm),
                          "covers_without_curated": lf.subsumes(ra, rm, curated=False),
                          "relation": lf.relate(ra, rm, replaced)})
    arch = pd.DataFrame(arows)
    arch.to_csv(out / "group_archetypes.tsv", sep="\t", index=False)
    if len(arch):
        asum = arch.groupby("parent").agg(
            pairs=("member", "size"), covered=("archetype_covers_member", "sum"),
            covered_without_curated=("covers_without_curated", "sum"))
        asum = asum.join(parents.set_index("ParentGroupId")["ParentGroup"])
        rel_by_parent = arch.pivot_table(index="parent", columns="relation", values="member",
                                         aggfunc="count", fill_value=0)
        asum.join(rel_by_parent).reset_index().to_csv(out / "group_archetypes_summary.tsv",
                                                      sep="\t", index=False)
    # members of each narrow group: what relation do they have to one another?
    gpairs: Counter = Counter()
    for _, g in gt[~gt["ParentGroupId"].isin(BROAD_PARENTS)].groupby("GroupId"):
        codes = g["LoincNumber"].unique().tolist()
        if len(codes) > 60:
            continue
        grecs = [recs[c] for c in codes]
        for i in range(len(grecs)):
            for j in range(i):
                gpairs[lf.relate(grecs[i], grecs[j], replaced)] += 1
    pd.DataFrame([{"relation": r, "pairs_in_narrow_groups": gpairs.get(r, 0)}
                  for r in lf.RELATIONS]).to_csv(out / "group_pairs_relations.tsv", sep="\t",
                                                 index=False)

    # ---- the user's observation: names differ only in the specimen phrase
    names = {}
    for label, sel in (("system-only", direct["wider_axes"].eq("system")),
                       ("system-only, unspecified specimen",
                        direct["wider_axes"].eq("system")
                        & direct["system_rule"].str.startswith("unspecified"))):
        sub = direct[sel & direct["classtype"].eq("1")]
        same = sum(differs_only_in_specimen(info.at[u, "LONG_COMMON_NAME"],
                                            info.at[m, "LONG_COMMON_NAME"])
                   for u, m in zip(sub["umbrella"], sub["member"], strict=True))
        names[f"lab direct {label} umbrella pairs"] = len(sub)
        names["... whose long names differ only in the specimen phrase"
              + (" (unspecified)" if "unspecified" in label else "")] = same
    pd.DataFrame(list(names.items()), columns=["measure", "value"]).to_csv(
        out / "names_check.tsv", sep="\t", index=False)

    # ---- panels: LOINC's order-level umbrellas (a different sense of umbrella)
    panels = lf.read_member(args.release, lf.PANELS_MEMBER, usecols=["ParentLoinc", "Loinc"])
    panels = panels[panels["ParentLoinc"].isin(lab["LOINC_NUM"])]
    pcount = {"lab panels (codes with members)": int(panels["ParentLoinc"].nunique()),
              "panel-member rows": int(len(panels)),
              "distinct member codes": int(panels["Loinc"].nunique()),
              **{f"ORDER_OBS {k}": int(v) for k, v in lab["ORDER_OBS"].fillna("(blank)")
                 .value_counts().items()}}
    pd.DataFrame(list(pcount.items()), columns=["measure", "value"]).to_csv(
        out / "panels.tsv", sep="\t", index=False)

    # ---- examples with names (git-ignored output)
    ex = []
    for rel, pairs in examples.items():
        for a, b in pairs:
            ex.append({"relation": rel, "code_a": a, "code_b": b,
                       "name_a": info.at[a, "LONG_COMMON_NAME"],
                       "name_b": info.at[b, "LONG_COMMON_NAME"]})
    for rule, g in edge_table(direct[direct["classtype"].eq("1")]).groupby(
            ["wider_axes", "system_rule"]):
        for r in g.head(4).itertuples(index=False):
            ex.append({"relation": f"umbrella: {rule[0]} {rule[1]}".strip(), "code_a": r.umbrella,
                       "code_b": r.member, "name_a": r.umbrella_name, "name_b": r.member_name})
    pd.DataFrame(ex).to_csv(out / "examples.tsv", sep="\t", index=False)
    (out / "meta.json").write_text(json.dumps({
        "release": str(args.release), "live_statuses": LIVE, "seconds": round(time.time() - t0),
    }, indent=2) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
