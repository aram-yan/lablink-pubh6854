"""How close LabLink's wrong answers are to the gold code, on the dev items only.

Analysis for a decision about retrieval preparation; it changes nothing in
the pipeline. Reads saved candidate tables, the gold mapping, the split and
the LOINC release zip; writes TSV tables to --out. Every table holds LOINC
content, so --out must be a git-ignored folder (results/ is).

The test part of tools/evaluation/split.json is never read beyond its
itemids being left out: every table here is restricted to the dev items.

Run from the repo root with this checkout's code on the path:
    PYTHONPATH=src python tools/near_codes/analyse.py \
        --data-dir data --runs-dir results --out results/near_codes
"""
from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from functools import cache
from pathlib import Path

import pandas as pd

from lablink import catalog
from lablink import near_codes as nc
from lablink import split as split_mod
from lablink.adjudicate import ABSTAIN
from lablink.cli import _load_items_and_queries

# name, file in --runs-dir, kind of run. Every LLM run read the rerank_hybrid
# list: adjudication saw its top 20, the cascade ranked its top 50.
RUNS = [
    ("sonnet_adjudicate", "candidates_adjudicate_dev.parquet", "llm"),
    ("haiku_adjudicate", "candidates_adjudicate_haiku_dev.parquet", "llm"),
    ("haiku_cascade", "candidates_llm_cascade_haiku_dev.parquet", "cascade"),
    ("gemma4_12b_local", "candidates_adjudicate_local_gemma4-12b_dev.parquet", "llm"),
    ("qwen3_5_9b_local", "candidates_adjudicate_local_qwen3-5-9b_dev.parquet", "llm"),
    ("retrieval", "candidates_retrieval.parquet", "stage"),
    ("hybrid", "candidates_hybrid.parquet", "stage"),
    ("rerank", "candidates_rerank.parquet", "stage"),
    ("rerank_hybrid", "candidates_rerank_hybrid.parquet", "stage"),
]
SHOWN_SOURCE = "candidates_rerank_hybrid.parquet"
SHOWN_TOP = 20     # what `lablink adjudicate` showed
CASCADE_TOP = 50   # what `lablink llm-rank` ranked
SENSITIVITY_RULES = ("replacement", "method_only", "blood_system_only", "mass_molar_only",
                     "same_loinc_group", "same_narrow_group", "loinc_rollup", "any_one_axis",
                     "close")
# Rough keyword match on an abstention's rationale: does it name a tie, or units?
TIE_WORDS = re.compile(r"equally|ambigu|both|either|cannot (?:be )?(?:distinguish|determin|tell)"
                       r"|multiple|several|which one|unclear|not specif|unspecified", re.I)
UNIT_WORDS = re.compile(r"\bunits?\b", re.I)
CROWDING_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 99, "4+")]

# Specimen families of a LOINC SYSTEM value, for the fluid -> system rule.
_FAMILY_PREFIXES = [
    ("blood", ("Bld", "Ser", "Plas", "PPP", "PRP", "RBC", "WBC", "Plt", "Hgb")),
    ("urine", ("Urine",)),
    ("csf", ("CSF",)),
    ("pleural", ("Plr fld",)),
    ("peritoneal", ("Periton fld", "Asc")),
    ("synovial", ("Synv fld",)),
    ("stool", ("Stool",)),
    ("marrow", ("Bone mar",)),
    ("body_fluid", ("Body fld",)),
    ("unspecified", ("XXX", "")),
]
# d_labitems fluid -> families a candidate's system may come from. Fluids that
# are left out (Other Body Fluid, Fluid) get no rule. Written from the LOINC
# system names before the rule was scored.
FLUID_FAMILIES = {
    "Blood": {"blood"},
    "Urine": {"urine"},
    "Cerebrospinal Fluid": {"csf"},
    "Pleural": {"pleural"},
    "Ascites": {"peritoneal"},
    "Joint Fluid": {"synovial"},
    "Stool": {"stool"},
    "Bone Marrow": {"marrow"},
}
# The same rule, but a specimen fluid also accepts LOINC's generic "Body fld".
FLUID_FAMILIES_LENIENT = {
    fluid: fams | ({"body_fluid"} if fluid not in ("Blood", "Urine") else set())
    for fluid, fams in FLUID_FAMILIES.items()
}
FLUID_RULES = {"strict": FLUID_FAMILIES, "lenient": FLUID_FAMILIES_LENIENT}
ALWAYS_ALLOWED = {"unspecified"}


def system_families(system: str) -> set[str]:
    """Specimen families named by a SYSTEM value ("Bld/Bone mar" names two)."""
    fams = set()
    for token in str(system or "").replace("+", "/").split("/"):
        token = token.split("^")[0].strip()
        fam = next((f for f, prefixes in _FAMILY_PREFIXES
                    if (token == "" and "" in prefixes)
                    or any(p and token.startswith(p) for p in prefixes)), "other")
        fams.add(fam)
    return fams


def fluid_allows(fluid: str, system: str, families: dict = FLUID_FAMILIES) -> bool:
    """False only when the fluid has a rule and the system is in none of its families."""
    allowed = families.get(fluid)
    if allowed is None:
        return True
    return bool(system_families(system) & (allowed | ALWAYS_ALLOWED))


def load_dev(data_dir: Path, split_path: Path):
    items, _, gold, _ = _load_items_and_queries(data_dir)
    parts = split_mod.read_split(split_path)
    dev_gold = split_mod.gold_by_part(gold, items, parts)["dev"].dropna()
    assert len(dev_gold) == len(parts["dev"]), "every dev item should have a gold code"
    return items, dev_gold


def top_lists(path: Path, dev_idx: pd.Index, depth: int) -> dict[int, list[str]]:
    c = pd.read_parquet(path, columns=["query_idx", "rank", "loinc"])
    c = c[c["query_idx"].isin(dev_idx) & c["rank"].le(depth)].sort_values(["query_idx", "rank"])
    return {int(q): g["loinc"].tolist() for q, g in c.groupby("query_idx")}


def answers(path: Path, dev_idx: pd.Index) -> pd.Series:
    c = pd.read_parquet(path, columns=["query_idx", "rank", "loinc"])
    top1 = c[c["rank"].eq(1)].drop_duplicates("query_idx").set_index("query_idx")["loinc"]
    return top1.reindex(dev_idx).fillna(ABSTAIN)


def inventory(loinc: pd.DataFrame, cat: pd.DataFrame, rel: nc.LoincRelations,
              zip_path: Path, dev_gold: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Q1: what each LOINC resource groups by and how many codes it covers."""
    cat_codes = set(cat["loinc"])
    gold_codes = set(dev_gold)
    rows = []
    # plain approach: catalog codes with a catalog neighbour differing in one axis only
    ax = cat[["loinc", *nc.AXES]].fillna("")
    any_axis = set()
    for axis in nc.AXES:
        others = [a for a in nc.AXES if a != axis]
        sizes = ax.groupby(others)["loinc"].transform("size")
        codes = set(ax.loc[sizes.ge(2), "loinc"])
        any_axis |= codes if axis != "COMPONENT" else set()
        rows.append({
            "resource": f"axes: only {nc.AXIS_NAMES[axis]} differs",
            "groups_by": f"same {', '.join(nc.AXIS_NAMES[a] for a in others)}",
            "n_sets": int(ax.loc[sizes.ge(2)].groupby(others).ngroups),
            "catalog_codes_covered": len(codes),
            "dev_gold_covered": len(gold_codes & codes),
        })
    rows.append({"resource": "axes: one non-component axis differs",
                 "groups_by": "same component and four of the five other axes",
                 "n_sets": None, "catalog_codes_covered": len(any_axis),
                 "dev_gold_covered": len(gold_codes & any_axis)})
    mapto_codes = {c for pair in rel.replacements for c in pair}
    rows.append({"resource": "MapTo.csv", "groups_by": "deprecated code -> replacement",
                 "n_sets": len(rel.replacements),
                 "catalog_codes_covered": len(cat_codes & mapto_codes),
                 "dev_gold_covered": len(gold_codes & mapto_codes)})
    grouped = set(rel.groups)
    rows.append({"resource": "GroupFile (active groups)",
                 "groups_by": "value sets; each parent group names its SAME and ROLLUP axes",
                 "n_sets": len({g for gs in rel.groups.values() for g in gs}),
                 "catalog_codes_covered": len(cat_codes & grouped),
                 "dev_gold_covered": len(gold_codes & grouped)})
    nodes = {p for c in cat_codes for p in rel.parents.get(c, ())}
    rows.append({"resource": "ComponentHierarchyBySystem",
                 "groups_by": "class > component tree > component|system node > code",
                 "n_sets": len(nodes),
                 "catalog_codes_covered": len(cat_codes & set(rel.parents)),
                 "dev_gold_covered": len(gold_codes & set(rel.parents))})
    inv = pd.DataFrame(rows)
    inv["catalog_codes"] = len(cat_codes)
    inv["dev_gold_codes"] = len(gold_codes)

    with zipfile.ZipFile(zip_path) as zf:
        parents = nc.read_member(zf, nc.PARENT_GROUP_MEMBER)
        groups = nc.read_member(zf, nc.GROUP_MEMBER)
        terms = nc.active_group_terms(nc.read_member(zf, nc.GROUP_TERMS_MEMBER), groups)
    terms = terms[terms["LoincNumber"].isin(cat_codes)]
    pg = terms.groupby("ParentGroupId").agg(
        active_groups=("GroupId", "nunique"), catalog_codes=("LoincNumber", "nunique"))
    pg["dev_gold_codes"] = terms[terms["LoincNumber"].isin(gold_codes)] \
        .groupby("ParentGroupId")["LoincNumber"].nunique()
    pg = pg.join(parents.set_index("ParentGroupId")["ParentGroup"]).fillna({"dev_gold_codes": 0})
    pg = pg.sort_values("catalog_codes", ascending=False).reset_index()
    return inv, pg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--loinc-zip", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/near_codes"))
    args = ap.parse_args()
    zip_path = args.loinc_zip or next((args.data_dir / "raw").glob("Loinc_*.zip"))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    items, dev_gold = load_dev(args.data_dir, args.split)
    dev_idx = dev_gold.index
    loinc = catalog.read_loinc_table(zip_path)
    cat = pd.read_parquet(args.data_dir / "processed" / "loinc_catalog.parquet",
                          columns=["loinc", *nc.AXES, "LONG_COMMON_NAME"])
    rel = nc.LoincRelations.from_zip(zip_path, loinc)
    names = loinc.set_index("LOINC_NUM")["LONG_COMMON_NAME"]
    with zipfile.ZipFile(zip_path) as zf, \
            zf.open(catalog.find_loinc_member(zf.namelist())) as fh:
        common = pd.read_csv(fh, dtype=str, usecols=["LOINC_NUM", "COMMON_TEST_RANK"])
    common_rank = pd.to_numeric(common.set_index("LOINC_NUM")["COMMON_TEST_RANK"]) \
        .fillna(0).astype(int).to_dict()

    @cache
    def describe(a: str, b: str) -> dict:
        return rel.describe(a, b)

    def near(rule: str, a: str, b: str) -> bool:
        return a != b and nc.NEAR_RULES[rule](describe(*sorted((a, b))))

    # ---- Q1 inventory
    inv, pg = inventory(loinc, cat, rel, zip_path, dev_gold)
    inv.to_csv(out / "inventory.tsv", sep="\t", index=False)
    pg.to_csv(out / "parent_groups.tsv", sep="\t", index=False)

    # ---- per run: right / wrong / abstain, and how close each wrong answer is
    shown = top_lists(args.runs_dir / SHOWN_SOURCE, dev_idx, CASCADE_TOP)
    item_info = items.loc[dev_idx, ["itemid", "label", "fluid", "category"]]
    pair_rows = []
    sens_rows = []
    status: dict[str, pd.Series] = {}
    answers_by_run: dict[str, pd.Series] = {}
    lists_by_run: dict[str, dict[int, list[str]]] = {}
    for run, fname, kind in RUNS:
        ans = answers(args.runs_dir / fname, dev_idx)
        if kind == "stage":
            lists = top_lists(args.runs_dir / fname, dev_idx, SHOWN_TOP)
        else:
            depth = SHOWN_TOP if kind == "llm" else CASCADE_TOP
            lists = {q: v[:depth] for q, v in shown.items()}
        st = pd.Series("wrong", index=dev_idx)
        st[ans.eq(ABSTAIN)] = "abstain"
        st[ans.eq(dev_gold)] = "right"
        status[run] = st
        answers_by_run[run], lists_by_run[run] = ans, lists
        for q in dev_idx[st.eq("wrong")]:
            g, a = dev_gold[q], ans[q]
            d = describe(*sorted((a, g)))
            lst = lists.get(int(q), [])
            info = item_info.loc[q]
            pair_rows.append({
                "run": run, "query_idx": int(q), "itemid": int(info["itemid"]),
                "label": info["label"], "fluid": info["fluid"], "category": info["category"],
                "gold": g, "answer": a, "kind": d["kind"],
                "differing_axes": d["differing_axes"],
                **{f"gold_{nc.AXIS_NAMES[x]}": rel.axes.get(g, {}).get(x, "") for x in nc.AXES},
                **{f"answer_{nc.AXIS_NAMES[x]}": rel.axes.get(a, {}).get(x, "") for x in nc.AXES},
                "same_group": d["same_group"], "same_narrow_group": d["same_narrow_group"],
                "shared_groups": d["shared_groups"],
                "shared_parent_groups": d["shared_parent_groups"],
                "same_hierarchy_node": d["same_hierarchy_node"],
                **{f"near_{r}": nc.NEAR_RULES[r](d) for r in SENSITIVITY_RULES},
                "gold_in_list": g in lst, "list_depth": len(lst),
                "gold_rank_in_list": lst.index(g) + 1 if g in lst else None,
                "answer_rank_in_list": lst.index(a) + 1 if a in lst else None,
                "gold_name": names.get(g, ""), "answer_name": names.get(a, ""),
            })
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out / "wrong_answers.tsv", sep="\t", index=False)

    # kinds per run, split by whether the gold was in the list the run chose from
    kinds = pairs.pivot_table(index="run", columns="kind", values="query_idx", aggfunc="count",
                              fill_value=0)
    kinds = kinds.reindex(columns=[k for k in nc.KINDS if k in kinds.columns])
    order = [r for r, _, _ in RUNS]
    totals = pd.DataFrame({r: status[r].value_counts() for r in order}).T.fillna(0).astype(int)
    kinds = totals.join(kinds).loc[order].fillna(0).astype(int)
    kinds["same_group_any_kind"] = pairs.groupby("run")["same_group"].sum()
    kinds["wrong_gold_in_list"] = pairs.groupby("run")["gold_in_list"].sum()
    kinds = kinds.fillna(0).astype(int).reset_index(names="run")
    kinds.to_csv(out / "kinds_by_run.tsv", sep="\t", index=False)

    by_list = pairs.pivot_table(index=["run", "gold_in_list"], columns="kind",
                                values="query_idx", aggfunc="count", fill_value=0)
    by_list = by_list.reindex(columns=[k for k in nc.KINDS if k in by_list.columns])
    by_list.reset_index().to_csv(out / "kinds_by_run_and_list.tsv", sep="\t", index=False)

    # which value changed, for the one-axis kinds
    one = pairs[pairs["kind"].isin(nc.ONE_AXIS_KINDS)].copy()
    one["gold_value"] = [r[f"gold_{r['kind']}"] for _, r in one.iterrows()]
    one["answer_value"] = [r[f"answer_{r['kind']}"] for _, r in one.iterrows()]
    vp = one.groupby(["run", "kind", "gold_value", "answer_value"]).size() \
        .rename("n").reset_index().sort_values(["run", "kind", "n"], ascending=[True, True, False])
    vp.to_csv(out / "one_axis_value_pairs.tsv", sep="\t", index=False)

    # same analyte, wrong code: which axes differ (a pair can count under several)
    analyte = pairs[pairs["kind"].isin([*nc.ONE_AXIS_KINDS, "same_component", "divisor"])]
    ax_rows = []
    for r in order:
        p = analyte[analyte["run"].eq(r)]
        diff = p["differing_axes"].fillna("").str.split(",")
        row = {"run": r, "n_wrong": int(pairs["run"].eq(r).sum()), "n_same_analyte": len(p),
               "n_same_analyte_gold_in_list": int(p["gold_in_list"].sum())}
        for ax in ("property", "scale", "system", "method", "time"):
            row[ax] = int(diff.apply(lambda d, ax=ax: ax in d).sum())
        row["divisor"] = int(p["kind"].eq("divisor").sum())
        row["result_type"] = int((diff.apply(lambda d: "property" in d or "scale" in d)
                                  | p["kind"].eq("divisor")).sum())
        ax_rows.append(row)
    pd.DataFrame(ax_rows).to_csv(out / "same_analyte_axes.tsv", sep="\t", index=False)

    # method-only misses: which side carries the method
    meth = pairs[pairs["kind"].eq("method")]
    direction = pd.Series("both have a method", index=meth.index)
    direction[meth["answer_method"].fillna("").eq("")] = "gold has a method, answer none"
    direction[meth["gold_method"].fillna("").eq("")] = "gold none, answer has a method"
    md = meth.assign(direction=direction).groupby(["run", "direction"]).size().unstack(
        fill_value=0).reindex(order)
    md["dev_gold_with_method"] = int(sum(bool(rel.axes.get(g, {}).get("METHOD_TYP"))
                                         for g in dev_gold))
    md.reset_index().to_csv(out / "method_direction.tsv", sep="\t", index=False)

    # which LOINC parent groups the same-group wrong answers share with the gold
    sg = pairs[pairs["same_group"]].assign(
        parent=lambda d: d["shared_parent_groups"].str.split(",")).explode("parent")
    sg.groupby(["run", "parent"]).size().unstack(fill_value=0).reindex(order).fillna(0) \
        .astype(int).reset_index().to_csv(out / "same_group_parents.tsv", sep="\t",
                                          index=False)

    # a few real pairs per kind, Sonnet first, gold-in-list pairs first
    ex = pairs.assign(_run=pairs["run"].map({r: i for i, r in enumerate(order)})) \
        .sort_values(["_run", "gold_in_list"], ascending=[True, False])
    ex.groupby("kind", sort=False).head(5).drop(columns="_run")[
        ["kind", "run", "itemid", "label", "fluid", "category", "gold", "answer",
         "differing_axes", "gold_in_list", "gold_name", "answer_name"]
    ].to_csv(out / "examples.tsv", sep="\t", index=False)

    # dev items whose label and fluid are the same but whose gold codes differ
    keyed = item_info.assign(gold=dev_gold, label_key=item_info["label"].str.strip().str.lower())
    dup = keyed.groupby(["label_key", "fluid"]).filter(lambda d: d["gold"].nunique() > 1)
    dup = dup.assign(gold_name=dup["gold"].map(names),
                     kind_vs_first=[describe(*sorted((g, f)))["kind"] if g != f else "identical"
                                    for g, f in zip(dup["gold"], dup.groupby(
                                        ["label_key", "fluid"])["gold"].transform("first"),
                                        strict=True)])
    dup.sort_values(["label_key", "fluid", "category"]).to_csv(
        out / "same_input_different_gold.tsv", sep="\t", index=False)

    # ---- Q3 sensitivity: recall@1 if a near-equivalent answer counted as right
    for run in order:
        st = status[run]
        n_right = int(st.eq("right").sum())
        p = pairs[pairs["run"].eq(run)]
        row = {"run": run, "n_items": len(st), "n_answered": int(st.ne("abstain").sum()),
               "n_right": n_right, "recall_at_1": n_right / len(st)}
        for r in SENSITIVITY_RULES:
            extra = int(p[f"near_{r}"].sum())
            row[f"extra_{r}"] = extra
            row[f"recall_at_1_{r}"] = (n_right + extra) / len(st)
        sens_rows.append(row)
    pd.DataFrame(sens_rows).to_csv(out / "sensitivity.tsv", sep="\t", index=False)

    # ---- Q4 crowding of the 20 codes the adjudication runs saw
    crowd_rows = []
    for q in dev_idx:
        g = dev_gold[q]
        lst50 = shown.get(int(q), [])
        lst = lst50[:SHOWN_TOP]
        labels = nc.clusters(lst, lambda a, b: near("close", a, b))
        labels50 = nc.clusters(lst50, lambda a, b: near("close", a, b))
        gi = lst.index(g) if g in lst else None
        gi50 = lst50.index(g) if g in lst50 else None
        near_gold = [c for c in lst if near("close", c, g)]
        sizes = pd.Series(labels).value_counts() if labels else pd.Series(dtype=int)
        # first k clusters of the 50-list: does the gold's cluster appear?
        g_cluster50 = labels50[gi50] if gi50 is not None else None
        crowd_rows.append({
            "query_idx": int(q), "itemid": int(item_info.loc[q, "itemid"]),
            "fluid": item_info.loc[q, "fluid"], "category": item_info.loc[q, "category"],
            "gold": g, "gold_rank_50": gi50 + 1 if gi50 is not None else None,
            "gold_in_20": gi is not None,
            "n_near_gold_in_20": len(near_gold),
            "n_rollup_near_gold_in_20": sum(near("loinc_rollup", c, g) for c in lst),
            "n_clusters_20": len(sizes),
            "largest_cluster_20": int(sizes.max()) if len(sizes) else 0,
            "gold_cluster_size_20": int(sizes[labels[gi]]) if gi is not None else None,
            "n_close_pairs_20": sum(near("close", lst[i], lst[j])
                                    for i in range(len(lst)) for j in range(i)),
            "n_clusters_50": len(set(labels50)),
            "gold_cluster_rank_50": g_cluster50 + 1 if g_cluster50 is not None else None,
            "gold_is_cluster_head_50": (gi50 is not None
                                        and labels50.index(g_cluster50) == gi50),
            "codes_for_20_clusters_50": sum(1 for lab in labels50 if lab < SHOWN_TOP),
            **{f"status_{r}": status[r][q] for r, _, k in RUNS if k != "stage"},
            **{f"answer_near_gold_{r}": bool(
                pairs.loc[pairs["run"].eq(r) & pairs["query_idx"].eq(int(q)), "near_close"]
                .any()) for r, _, k in RUNS if k != "stage"},
        })
    crowd = pd.DataFrame(crowd_rows)
    crowd.to_csv(out / "crowding_items.tsv", sep="\t", index=False)

    llm_runs = [r for r, _, k in RUNS if k != "stage"]
    brows = []
    shown_items = crowd[crowd["gold_in_20"]]
    for lo, hi, lab in CROWDING_BUCKETS:
        b = shown_items[shown_items["n_near_gold_in_20"].between(lo, hi)]
        row = {"n_near_gold_in_20": lab, "n_items": len(b)}
        for r in llm_runs:
            s = b[f"status_{r}"]
            nearw = (s.eq("wrong") & b[f"answer_near_gold_{r}"])
            row[f"{r}_right"] = int(s.eq("right").sum())
            row[f"{r}_wrong_near_gold"] = int(nearw.sum())
            row[f"{r}_wrong_other"] = int((s.eq("wrong") & ~b[f"answer_near_gold_{r}"]).sum())
            row[f"{r}_abstain"] = int(s.eq("abstain").sum())
        brows.append(row)
    pd.DataFrame(brows).to_csv(out / "crowding_by_bucket.tsv", sep="\t", index=False)

    from scipy.stats import chi2_contingency

    summ = {
        "dev items": len(crowd),
        "median distinct clusters among the 20": float(crowd["n_clusters_20"].median()),
        "lower quartile of clusters among the 20": float(crowd["n_clusters_20"].quantile(.25)),
        "upper quartile of clusters among the 20": float(crowd["n_clusters_20"].quantile(.75)),
        "lists with at least one close pair": int(crowd["n_close_pairs_20"].gt(0).sum()),
        "median largest cluster among the 20": float(crowd["largest_cluster_20"].median()),
        "gold among the 20": int(crowd["gold_in_20"].sum()),
        "gold among the 20 with at least one close sibling": int(
            (crowd["gold_in_20"] & crowd["n_near_gold_in_20"].gt(0)).sum()),
        "gold among the 20 with at least one LOINC roll-up sibling": int(
            (crowd["gold_in_20"] & crowd["n_rollup_near_gold_in_20"].gt(0)).sum()),
    }
    b = pd.DataFrame(brows)
    for r in llm_runs:
        right = b[f"{r}_right"]
        table = pd.concat([right, b["n_items"] - right], axis=1).to_numpy()
        summ[f"{r}: chi-square p, right vs not across crowding buckets"] = float(
            chi2_contingency(table)[1])
    pd.DataFrame(list(summ.items()), columns=["measure", "value"]).to_csv(
        out / "crowding_summary.tsv", sep="\t", index=False)

    # abstentions: was the gold shown next to a close sibling, and does the rationale say so?
    arows = []
    for r, fname, kind in RUNS:
        if kind != "llm":
            continue
        c = pd.read_parquet(args.runs_dir / fname)
        c = c[c["query_idx"].isin(dev_idx) & c["rank"].eq(1) & c["loinc"].eq(ABSTAIN)]
        c = c.merge(crowd[["query_idx", "gold_in_20", "n_near_gold_in_20"]], on="query_idx")
        why = c["rationale"].fillna("")
        sib = c["gold_in_20"] & c["n_near_gold_in_20"].gt(0)
        arows.append({
            "run": r, "n_abstain": len(c), "gold_in_20": int(c["gold_in_20"].sum()),
            "gold_in_20_with_close_sibling": int(sib.sum()),
            "of_those_rationale_names_a_tie": int((sib & why.str.contains(TIE_WORDS)).sum()),
            "of_those_rationale_mentions_units": int((sib & why.str.contains(UNIT_WORDS)).sum()),
            "all_abstentions_mentioning_units": int(why.str.contains(UNIT_WORDS).sum()),
        })
    pd.DataFrame(arows).to_csv(out / "abstentions.tsv", sep="\t", index=False)

    # ---- Q5 evidence
    # (a) grouping: recall when 20 clusters are shown instead of 20 codes
    in50 = crowd["gold_rank_50"].notna()
    crow = []
    for k in (1, 5, 10, 20):
        crow.append({
            "k": k,
            "code_recall_at_k": float((crowd["gold_rank_50"] <= k).mean()),
            "cluster_recall_at_k": float((crowd["gold_cluster_rank_50"] <= k).mean()),
            "head_recall_at_k": float(((crowd["gold_cluster_rank_50"] <= k)
                                       & crowd["gold_is_cluster_head_50"]).mean()),
            "median_codes_to_show_k_clusters": float(pd.Series(
                [sum(1 for lab in nc.clusters(shown[int(q)],
                                              lambda a, b: near("close", a, b)) if lab < k)
                 for q in dev_idx]).median()) if k == SHOWN_TOP else None,
        })
    cr = pd.DataFrame(crow)
    cr["recall_at_50"] = float(in50.mean())
    cr.to_csv(out / "cluster_recall.tsv", sep="\t", index=False)

    # (c) umbrella first: the answer is in the gold's umbrella but is the wrong leaf
    urows = []
    for r in order:
        p = pairs[pairs["run"].eq(r)]
        same_comp = p["kind"].isin([*nc.ONE_AXIS_KINDS, "same_component"])
        urows.append({
            "run": r, "n_wrong": len(p),
            "same_hierarchy_node": int(p["same_hierarchy_node"].sum()),
            "same_component": int(same_comp.sum()),
            "same_loinc_group": int(p["same_group"].sum()),
            "gold_in_any_active_group": int(p["gold"].isin(set(rel.groups)).sum()),
        })
    umb = pd.DataFrame(urows)
    umb.to_csv(out / "umbrella.tsv", sep="\t", index=False)

    # (d) fluid -> system rule, written by hand, scored on dev
    sys_of = loinc.set_index("LOINC_NUM")["SYSTEM"].fillna("")
    fluid = item_info["fluid"]
    rule_rows, lost_rows = [], []
    for variant, fams in FLUID_RULES.items():
        frows = []
        for q in dev_idx:
            lst50 = shown.get(int(q), [])
            kept = [c for c in lst50 if fluid_allows(fluid[q], sys_of.get(c, ""), fams)]
            gold_ok = fluid_allows(fluid[q], sys_of.get(dev_gold[q], ""), fams)
            frows.append({"query_idx": int(q), "gold_allowed": gold_ok,
                          "n_removed_from_20": sum(1 for c in lst50[:SHOWN_TOP]
                                                   if c not in kept),
                          "gold_in_20_before": dev_gold[q] in lst50[:SHOWN_TOP],
                          "gold_in_20_after": dev_gold[q] in kept[:SHOWN_TOP]})
            if not gold_ok:
                lost_rows.append({"variant": variant, "query_idx": int(q), "fluid": fluid[q],
                                  "gold": dev_gold[q], "gold_system": sys_of.get(dev_gold[q])})
        fr = pd.DataFrame(frows)
        measures = {
            "dev items": len(fr),
            "items whose fluid has a rule": int(fluid.isin(fams.keys()).sum()),
            "gold codes the rule would remove": int((~fr["gold_allowed"]).sum()),
            "items with at least one of the 20 removed": int(fr["n_removed_from_20"].gt(0).sum()),
            "codes removed from the 20, total": int(fr["n_removed_from_20"].sum()),
            "gold in 20 before": int(fr["gold_in_20_before"].sum()),
            "gold in 20 after removal and refill from 21-50": int(fr["gold_in_20_after"].sum()),
        }
        for r in order:
            p = pairs[pairs["run"].eq(r)]
            measures[f"{r}: wrong answers the rule would remove"] = sum(
                not fluid_allows(fluid[q], s, fams)
                for q, s in zip(p["query_idx"], p["answer_system"].fillna(""), strict=True))
        rule_rows += [{"variant": variant, "measure": m, "value": v} for m, v in measures.items()]
    pd.DataFrame(rule_rows).to_csv(out / "fluid_rule.tsv", sep="\t", index=False)
    pd.DataFrame(lost_rows).to_csv(out / "fluid_rule_gold_removed.tsv", sep="\t", index=False)

    # (e) choose inside the answer's cluster by LOINC's COMMON_TEST_RANK (1 = most used)
    def rank_key(code: str) -> float:
        r = common_rank.get(code, 0)
        return r if r > 0 else math.inf

    trows = []
    for neighbours in ("close", "loinc_rollup"):
        for r in order:
            ans, lists, st = answers_by_run[r], lists_by_run[r], status[r]
            fixes = breaks = changed = 0
            for q in dev_idx:
                a, g = ans[q], dev_gold[q]
                lst = lists.get(int(q), [])
                if a == ABSTAIN or a not in lst:
                    continue
                nb = [c for c in lst if c == a or near(neighbours, c, a)]
                best = min(nb, key=lambda c: (rank_key(c), c != a, lst.index(c)))
                changed += best != a
                fixes += best == g != a
                breaks += a == g != best
            n_right = int(st.eq("right").sum())
            trows.append({"neighbours": neighbours, "run": r, "n_items": len(st),
                          "n_right": n_right, "answers_changed": changed,
                          "wrong_to_right": fixes, "right_to_wrong": breaks,
                          "recall_at_1": n_right / len(st),
                          "recall_at_1_after": (n_right + fixes - breaks) / len(st)})
    pd.DataFrame(trows).to_csv(out / "tiebreak_common_rank.tsv", sep="\t", index=False)

    meta = {"runs": {r: f for r, f, _ in RUNS}, "shown_source": SHOWN_SOURCE,
            "shown_top": SHOWN_TOP, "cascade_top": CASCADE_TOP, "n_dev": int(len(dev_idx)),
            "loinc_zip": zip_path.name, "split": str(args.split)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(kinds.to_string(index=False))
    print(pd.DataFrame(sens_rows)[["run", "recall_at_1",
                                   *[f"recall_at_1_{r}" for r in SENSITIVITY_RULES]]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
