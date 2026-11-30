"""Where the final answers go wrong, item by item, and a local page to browse them (dev only).

Pipeline: the dictionary queries held out by fold (the fair estimate), the
cross-encoder rerank, then the learned reranker (usual features). For each
dev item it records the gold code, the top answers and how each relates to
the gold (lablink.loinc_families.relate), and answers three questions:

1. gold never retrieved: is it in the catalog at all, and what is the closest
   code the 50 candidates hold?
2. right analyte, wrong result type or timing: does the label say which one?
   If not, the hospital never told us; such items are "underspecified", and an
   "ask the hospital" rule (label silent on result type, and the top answer has
   siblings of another result type in the top K) is simulated.
3. wrong analyte: where is the gold in the list, and how close is the answer
   (shares analyte words, same LOINC class, or neither)?

And, since the LLM stage only chooses among the top --llm-k codes (adjudicate's
DEFAULT_TOP_N), whether the gold is in that list at each stage (llm_list_recall.tsv),
and for the items where it is not, what the list holds instead. The final answer
is the learned reranker followed by the label's result-type cues (the reranker
alone can override a "#" or "%" in the label).

Writes error_items.json, error_summary.tsv, ask_rule.tsv and error_browser/index.html
(the page in tools/dictionary/error_browser.html with the data inside; it quotes
LOINC names, so it stays in the git-ignored results folder; open the file, or serve
the folder on 127.0.0.1: python -m http.server 8769 --bind 127.0.0.1 --directory it).

    PYTHONPATH=src python tools/dictionary/error_analysis.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --out results/dictionary_apply
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

from lablink import approved_dictionary as ad
from lablink import family_eval as fe
from lablink import family_retrieval as fr
from lablink import lab_dictionary as ld
from lablink import learned_rerank as lr
from lablink import loinc_families as lf
from lablink import result_type as rt
from lablink import specimen as sp
from lablink import split as split_mod
from lablink.adjudicate import DEFAULT_TOP_N
from lablink.cli import _load_items_and_queries
from lablink.loinc_index import LoincIndex

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "family_retrieval"))
from specimen_rule_experiment import result_type_parts  # noqa: E402

TEMPLATE = Path(__file__).with_name("error_browser.html")
# how close a code is to the gold, closest first (relate() names, plus word overlap)
CLOSENESS = ["same", "replaced_by", "duplicate", "umbrella", "convertible",
             "specimen_or_method", "timing", "result_type", "analyte_variant",
             "shares analyte words", "same LOINC class", "unrelated"]
PLAIN = {
    "same": "right code", "replaced_by": "equivalent (MapTo)", "duplicate": "equivalent",
    "umbrella": "umbrella (broader or narrower)", "convertible": "mass vs moles",
    "specimen_or_method": "same test, other specimen or method",
    "timing": "same analyte, other timing", "result_type": "same analyte, other result type",
    "analyte_variant": "analyte variant (divisor, suffix, challenge)",
    "shares analyte words": "other analyte, shares words",
    "same LOINC class": "other analyte, same LOINC class",
    "unrelated": "other analyte, unrelated",
}
_TIMING_WORDS = re.compile(r"\b(24|12|random|timed|hr|hrs|hour|hours|day|collection)\b")


def closeness(code: str, gold: str, idx: LoincIndex, klass: dict) -> str:
    a, g = idx.recs.get(code), idx.recs.get(gold)
    if code == gold:
        return "same"
    if a is None or g is None:
        return "unrelated"
    rel = lf.relate(a, g, idx.replaced)
    if rel != "unrelated":
        return rel
    if set(ld.tokens(a["COMPONENT"])) & set(ld.tokens(g["COMPONENT"])) - ld.NOT_ANALYTE_WORDS:
        return "shares analyte words"
    if klass.get(code) and klass.get(code) == klass.get(gold):
        return "same LOINC class"
    return "unrelated"


def parts_of(code: str, idx: LoincIndex, names: dict, crank: dict, klass: dict) -> dict:
    r = idx.recs.get(code) or {}
    rank = crank.get(code)
    return {"code": code, "name": names.get(code, ""),
            **{k: str(r.get(ax, "") or "") for k, ax in
               (("comp", "COMPONENT"), ("prop", "PROPERTY"), ("time", "TIME_ASPCT"),
                ("sys", "SYSTEM"), ("scale", "SCALE_TYP"), ("method", "METHOD_TYP"),
                ("status", "STATUS"))},
            "klass": str(klass.get(code, "") or ""),
            "used_rank": None if rank is None or not math.isfinite(rank) else int(rank)}


def _first(component: str) -> str:
    return str(component or "").split("/")[0]


def ask_options(codes: list[str], scores: list[float], top_k: int, cls: dict,
                info: pd.DataFrame) -> tuple[list[str], float]:
    """The top answer and its result-type siblings in the top K (same analyte and specimen;
    another result class, timing, or a divisor: % of a total vs an amount), and the best
    sibling's score as a share of the top answer's: how unsure the reranker is between them."""
    if not codes or codes[0] not in info.index:
        return [], 0.0
    c0 = codes[0]
    r0 = info.loc[c0]
    opts, best = [c0], 0.0
    for c, sc in zip(codes[1:top_k], scores[1:top_k], strict=False):
        if c not in info.index:
            continue
        r = info.loc[c]
        if r["SYSTEM"] != r0["SYSTEM"] or _first(r["COMPONENT"]) != _first(r0["COMPONENT"]):
            continue
        if cls.get(c) != cls.get(c0) or r["TIME_ASPCT"] != r0["TIME_ASPCT"] \
                or r["COMPONENT"] != r0["COMPONENT"]:
            opts.append(c)
            best = max(best, sc / scores[0] if scores[0] > 0 else 0.0)
    return (opts, round(best, 4)) if len(opts) > 1 else ([], 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--index", type=Path,
                    default=Path("results/loinc_families/loinc_index.parquet"))
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--dictionary", type=Path, default=Path("results/dictionary"))
    ap.add_argument("--lists", type=Path, default=Path("results/dictionary_apply"))
    ap.add_argument("--catalog", type=Path, default=None,
                    help="default: DATA_DIR/processed/loinc_catalog.parquet")
    ap.add_argument("--out", type=Path, default=Path("results/dictionary_apply"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--more-runs", type=Path, nargs="*", default=[],
                    help="folders with more saved dev LLM runs "
                    "(candidates_adjudicate_*dev*.parquet, e.g. the Pegasus runs); read only")
    ap.add_argument("--llm-k", type=int, default=DEFAULT_TOP_N,
                    help="codes the LLM stage is shown per item")
    args = ap.parse_args()

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"].dropna()
    labels = {int(q): items.at[q, "label"] for q in dev.index}
    groups = fr.item_groups(items)
    parts = fr.read_parts(args.release)
    system_of = parts.set_index("loinc")["SYSTEM"].to_dict()
    table = pd.read_parquet(args.index).set_index("LOINC_NUM")
    names = table["LONG_COMMON_NAME"].fillna("").to_dict()
    crank = table["common_test_rank"].to_dict()
    klass = table["CLASS"].fillna("").to_dict()
    idx = LoincIndex.from_release(args.release)
    rt_parts = result_type_parts(args.release)
    cls = rt_parts.set_index("loinc")["result_class"].to_dict()
    catalog = set(pd.read_parquet(args.catalog or args.data_dir / "processed"
                                  / "loinc_catalog.parquet", columns=["loinc"])["loinc"])
    book = ad.load(args.dictionary)
    fold_of = lr.grouped_folds(dev, folds=args.folds)

    def dev_only(path: Path) -> pd.DataFrame:
        t = pd.read_parquet(path)
        return t[t["query_idx"].isin(dev.index)]

    prefs = lr.prefs_by_fold(dev, groups, system_of, fold_of)
    usage = sp.analyte_defaults(sp.usage_profile(table.reset_index()))

    def stage_lists(hybrid: pd.DataFrame, reranked: pd.DataFrame, defaults, drop) -> dict:
        rule = {q: sp.rule_prefs(labels[q], items.at[q, "fluid"], defaults) for q in labels}
        reordered = rt.reorder_result_type(
            fr.reorder_within_concepts(reranked, parts, lambda q: {}, rule=rule.get),
            rt_parts, labels, drop_cues=drop)
        learned = lr.cross_fitted_rerank(
            lr.build_features(reranked, labels, groups, table, prefs), dev, fold_of)
        # the label's cues win over the learned order (cue first; otherwise the learned order)
        cued = rt.reorder_result_type(learned, rt_parts, labels, use_rank=False, drop_cues=drop)
        return {"1. hybrid search": hybrid, "2. cross-encoder rerank": reranked,
                "3. reorder (specimen rule) + result type": reordered,
                "4. learned reranker": learned,
                "5. learned reranker, then the label's cues": cued}

    settings = {
        "usual queries": stage_lists(
            dev_only(args.runs_dir / "candidates_hybrid.parquet"),
            dev_only(args.runs_dir / "candidates_rerank_hybrid.parquet"), usage, ()),
        "dictionary queries, held out by fold": stage_lists(
            dev_only(args.lists / "candidates_hybrid_with_fluid_dict_crossfit_dev.parquet"),
            dev_only(args.lists / "candidates_rerank_hybrid_with_fluid_dict_crossfit_dev.parquet"),
            ad.specimen_defaults(usage, book.specimens), book.rejected_cues),
    }
    ks = sorted({1, 5, 10, args.llm_k, 30, 50})
    recall = []
    for setting, stages in settings.items():
        for stage, t in stages.items():
            pos = t[t["loinc"].eq(t["query_idx"].map(dev))].groupby("query_idx")["rank"].min()
            pos = pos.reindex(dev.index)
            recall.append({"setting": setting, "stage": stage,
                           **{f"in top {k}": round(float(pos.le(k).mean()), 4) for k in ks}})
    pd.DataFrame(recall).to_csv(args.out / "llm_list_recall.tsv", sep="\t", index=False)

    # the saved LLM runs (no new calls): shown the cross-encoder's top 20 of the usual
    # queries, how often did each pick the right code when it was in the list?
    shown20 = settings["usual queries"]["2. cross-encoder rerank"]
    shown20 = shown20[shown20["rank"].le(DEFAULT_TOP_N)].groupby("query_idx")["loinc"].agg(set)
    llm_runs = []
    saved = (("Sonnet", "adjudicate_dev"), ("Haiku", "adjudicate_haiku_dev"),
             ("gemma4 12b (local)", "adjudicate_local_gemma4-12b_dev"),
             ("qwen3.5 9b (local)", "adjudicate_local_qwen3-5-9b_dev"))
    paths = [(m, args.runs_dir / f"candidates_{run}.parquet") for m, run in saved]
    for folder in args.more_runs:
        for path in sorted(folder.glob("candidates_adjudicate_*dev*.parquet")):
            meta = path.with_name(path.name.replace("candidates_", "metrics_", 1)) \
                .with_suffix(".json")
            m = json.loads(meta.read_text()) if meta.exists() else {}
            if int(m.get("top_n") or DEFAULT_TOP_N) != DEFAULT_TOP_N or \
                    "rerank_hybrid" not in str(m.get("input", "")):
                continue  # only runs shown the same list
            where = " (Pegasus)" if "pegasus" in path.name else ""
            paths.append((f"{m.get('model', path.stem)}{where}", path))
    ours = settings["usual queries"]["5. learned reranker, then the label's cues"]
    paths.insert(0, ("our learned reranker + cues, no LLM (same lists)", ours))
    for model, path in paths:
        if isinstance(path, Path) and not path.exists():
            continue
        pick = dev_only(path) if isinstance(path, Path) else path
        pick = pick[pick["rank"].eq(1)].set_index("query_idx")["loinc"].reindex(dev.index)
        shown = pd.Series([dev[q] in shown20.get(q, set()) for q in dev.index], index=dev.index)
        tiers = pd.Series([fe.tier(a, g, idx) if isinstance(a, str) else "abstain"
                           for a, g in zip(pick, dev, strict=True)], index=dev.index)
        near = tiers.isin(["equivalent", "broader", "narrower", "convertible",
                           "other_specimen_or_method"])
        for part, m in (("right code shown", shown), ("right code not shown", ~shown)):
            k = int(m.sum())
            llm_runs.append({"model": model, "items": part, "n": k,
                             "picked the right code": round(float(tiers[m].eq("exact").mean()), 4),
                             "picked a near code": round(float(near[m].mean()), 4),
                             "abstained": round(float(tiers[m].eq("abstain").mean()), 4),
                             "picked another code": round(float(
                                 (~tiers[m].isin(["exact", "abstain"]) & ~near[m]).mean()), 4)})
    pd.DataFrame(llm_runs).to_csv(args.out / "llm_given_list.tsv", sep="\t", index=False)
    stages = settings["dictionary queries, held out by fold"]
    cands = stages["2. cross-encoder rerank"]
    final = stages["5. learned reranker, then the label's cues"]
    stage_rank = {name: {int(q): g.sort_values("rank")["loinc"].tolist()
                         for q, g in t.groupby("query_idx")} for name, t in stages.items()}
    retrieved = {int(q): g.sort_values("rank")["loinc"].tolist()
                 for q, g in cands.groupby("query_idx")}
    ranked = {int(q): g.sort_values("rank")["loinc"].tolist()
              for q, g in final.groupby("query_idx")}
    scored = {int(q): g.sort_values("rank")["score"].tolist()
              for q, g in final.groupby("query_idx")}

    rows = []
    for q, g in dev.items():
        q = int(q)
        label = labels[q]
        lst, ret = ranked.get(q, []), retrieved.get(q, [])
        top = lst[0] if lst else ""
        rel = closeness(top, g, idx, klass) if top else "unrelated"
        want, avoid = rt.label_cues(label, book.rejected_cues)
        silent_type = not (want or avoid)
        silent_time = not _TIMING_WORDS.search(str(label).lower())
        in_list = g in lst
        if rel == "same":
            kind = "right"
        elif not in_list:
            kind = "not retrieved"
        elif rel in ("result_type", "timing", "analyte_variant"):
            kind = "same analyte, other result type, timing or variant"
        elif rel in ("shares analyte words", "same LOINC class", "unrelated"):
            kind = "another analyte"
        elif rel == "specimen_or_method":
            kind = "same test, other specimen or method"
        else:
            kind = "near code"
        same_sys = bool(top) and idx.recs.get(top, {}).get("SYSTEM") == \
            idx.recs.get(g, {}).get("SYSTEM")
        vkind = lf.analyte_variant_kind(idx.recs[top], idx.recs[g]) \
            if rel == "analyte_variant" else ""
        # a divisor variant is LOINC's way of saying % of a total vs an amount: a result type
        asks_type = rel == "result_type" or (rel == "analyte_variant" and vkind == "divisor")
        options, unsure = ask_options(lst, scored.get(q, []), 10, cls, table)
        under = (asks_type and silent_type and same_sys) or \
                (rel == "timing" and silent_time and same_sys)
        q2_group = ("analyte variant: % of a total vs an amount" if vkind == "divisor"
                    else f"analyte variant: {vkind}") if vkind else PLAIN.get(rel, rel)
        if asks_type or rel == "timing":
            q2_group += " | label silent" if under else \
                " | label says it" if same_sys else " | other specimen too"
        k = args.llm_k
        if g in lst[:k]:
            llm_class = f"in the top {k}"
        elif g in lst:
            llm_class = f"in the 50, below the top {k}"
        elif g in catalog:
            llm_class = "not in the 50 (searchable)"
        else:
            llm_class = "not in the 50 (not in the catalog)"
        rels = [closeness(c, g, idx, klass) for c in lst]
        best_k = min(rels[:k], key=CLOSENESS.index) if rels else ""
        best = min(rels, key=CLOSENESS.index) if rels else ""
        closest = lst[rels.index(best)] if rels else ""
        rows.append({
            "q": q, "label": label, "fluid": items.at[q, "fluid"],
            "category": items.at[q, "category"], "fold": fold_of.get(q),
            "kind": kind, "relation": rel, "plain": PLAIN.get(rel, rel),
            "variant_kind": vkind, "q2_group": q2_group, "llm_class": llm_class,
            "closest_in_k_relation": best_k, "closest_in_k_plain": PLAIN.get(best_k, best_k),
            "closest_in_k_rank": rels.index(best_k) + 1 if best_k else None,
            "ranks": {name: (r.get(q, []).index(g) + 1 if g in r.get(q, []) else None)
                      for name, r in stage_rank.items()},
            "silent_type": silent_type, "silent_time": silent_time,
            "underspecified": bool(under),
            "gold_in_catalog": g in catalog,
            "gold_rank_final": lst.index(g) + 1 if in_list else None,
            "gold_rank_retrieval": ret.index(g) + 1 if g in ret else None,
            "closest_relation": best, "closest_plain": PLAIN.get(best, best),
            "closest_rank": lst.index(closest) + 1 if closest else None,
            "gold": parts_of(g, idx, names, crank, klass),
            "top": [{**parts_of(c, idx, names, crank, klass), "rel": rels[i],
                     "klass_result": cls.get(c, "")} for i, c in enumerate(lst[:5])],
            "closest": parts_of(closest, idx, names, crank, klass) if closest else None,
            "ask_options": options, "ask_unsure": unsure,
        })

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    n = len(df)

    def share(mask) -> float:
        return round(float(mask.sum()) / n, 4)

    summary = []
    for kind, g in df.groupby("kind"):
        summary.append({"question": "final top-1", "group": kind, "items": len(g),
                        "share": round(len(g) / n, 4)})
    nr = df[df["kind"].eq("not retrieved")]
    summary.append({"question": "1. not retrieved", "group": "gold not in the catalog",
                    "items": int((~nr["gold_in_catalog"]).sum()),
                    "share": share(~nr["gold_in_catalog"])})
    for best, g in nr.groupby("closest_plain"):
        summary.append({"question": "1. not retrieved: closest code in the 50",
                        "group": best, "items": len(g), "share": round(len(g) / n, 4)})
    for best, g in nr.groupby("plain"):
        summary.append({"question": "1. not retrieved: the top answer", "group": best,
                        "items": len(g), "share": round(len(g) / n, 4)})
    ra = df[df["kind"].eq("same analyte, other result type, timing or variant")]
    for group, g in ra.groupby("q2_group"):
        summary.append({"question": "2. same analyte: how it differs, does the label say it",
                        "group": group, "items": len(g), "share": round(len(g) / n, 4)})
    wa = df[df["kind"].eq("another analyte")]
    rank_bin = pd.cut(wa["gold_rank_final"], [1, 2, 5, 20, 50],
                      labels=["2", "3-5", "6-20", "21-50"])
    for b, g in wa.groupby(rank_bin, observed=True):
        summary.append({"question": "3. another analyte: gold's rank", "group": str(b),
                        "items": len(g), "share": round(len(g) / n, 4)})
    for rel, g in wa.groupby("plain"):
        summary.append({"question": "3. another analyte: the top answer", "group": rel,
                        "items": len(g), "share": round(len(g) / n, 4)})
    for c, g in df.groupby("llm_class"):
        summary.append({"question": f"LLM list (top {args.llm_k})", "group": c,
                        "items": len(g), "share": round(len(g) / n, 4)})
    miss = df[~df["llm_class"].str.startswith("in the top")]
    for c, g in miss.groupby("closest_in_k_plain"):
        summary.append({"question": f"LLM list (top {args.llm_k}) misses: closest code shown",
                        "group": c, "items": len(g), "share": round(len(g) / n, 4)})
    summary.append({"question": "lenient score", "group": "right + underspecified",
                    "items": int((df["kind"].eq("right") | df["underspecified"]).sum()),
                    "share": share(df["kind"].eq("right") | df["underspecified"])})
    pd.DataFrame(summary).to_csv(args.out / "error_summary.tsv", sep="\t", index=False)

    ask = []
    has_gold = df.apply(lambda r: r["gold"]["code"] in r["ask_options"], axis=1)
    for ratio in (0.0, 0.1, 0.25, 0.5):
        asked = df["ask_options"].map(bool) & df["silent_type"] & df["ask_unsure"].ge(ratio)
        resolved = asked & has_gold
        right = df["kind"].eq("right")
        ask.append({"top_k": 10, "unsure_at_least": ratio,
                    "asked": int(asked.sum()), "asked_share": share(asked),
                    "asked, top answer right anyway": int((asked & right).sum()),
                    "asked, gold among the options": int(resolved.sum()),
                    "asked, top answer wrong": int((asked & ~right).sum()),
                    "answered": int((~asked).sum()),
                    "answered right": int((~asked & right).sum()),
                    "right among answered": round(float((~asked & right).sum())
                                                  / max(int((~asked).sum()), 1), 4),
                    "right or resolved by asking": share((~asked & right) | resolved)})
    pd.DataFrame(ask).to_csv(args.out / "ask_rule.tsv", sep="\t", index=False)

    data = {"items": rows, "summary": summary, "ask": ask, "recall": recall, "llm_k": args.llm_k,
            "llm_runs": llm_runs,
            "pipeline": "dictionary queries (held out by fold) -> cross-encoder rerank -> "
                        "learned reranker (usual features) -> the label's result-type cues; "
                        "dev items only"}
    blob = json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")
    (args.out / "error_items.json").write_text(json.dumps(data, ensure_ascii=False,
                                                           default=str, indent=1))
    page = TEMPLATE.read_text().replace("/*DATA*/null", blob)
    (args.out / "error_browser").mkdir(exist_ok=True)  # the page alone, to serve on localhost
    (args.out / "error_browser" / "index.html").write_text(page)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summary).to_string(index=False))
    print(pd.DataFrame(ask).to_string(index=False))
    print(pd.DataFrame(recall).to_string(index=False))
    print(pd.DataFrame(llm_runs).to_string(index=False))
    print("page:", (args.out / "error_browser" / "index.html").resolve())


if __name__ == "__main__":
    main()
