"""Write the label-dictionary proposals for review (dev labels only; nothing is applied).

    PYTHONPATH=src python tools/dictionary/build_proposals.py \
        --data-dir /path/to/lablink/data --runs-dir /path/to/lablink/results \
        --release /path/to/Loinc_2.83 --out results/dictionary

Outputs quote LOINC text and stay git-ignored: abbreviations.tsv, synonyms.tsv,
not_synonyms.tsv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from lablink import lab_dictionary as ld
from lablink import loinc_families as lf
from lablink import normalize
from lablink import split as split_mod
from lablink.adjudicate import ABSTAIN
from lablink.cli import _load_items_and_queries

LIVE = ("ACTIVE", "TRIAL", "DISCOURAGED")


def _table(df: pd.DataFrame, cols: list[str], limit: int | None = None) -> str:
    df = df[cols].head(limit) if limit else df[cols]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(v).replace("|", "/") if pd.notna(v) else ""
                                     for v in row) + " |\n"
                   for row in df.itertuples(index=False))
    return head + body


def write_review(out: Path, abbr: pd.DataFrame, syn: pd.DataFrame, guards: pd.DataFrame,
                 n_labels: int) -> None:
    """One page to review the proposals; the TSVs next to it hold every row."""
    kinds = abbr["kind"].value_counts().to_dict()
    picked = guards[guards["priority"].eq("picked")]
    often = guards[guards["priority"].eq("shown often")]
    text = f"""# Label dictionary proposals, for review

Built from the {n_labels} dev labels and LOINC 2.83 (RELATEDNAMES2, SHORTNAME,
long names, Part-file analyte cores). Nothing here is used by retrieval yet.
Mark rows to drop or change; everything else would be applied as described
at the end. Full lists: abbreviations.tsv, synonyms.tsv, not_synonyms.tsv.

Label tokens LOINC's names never use, by kind: {kinds}

## Abbreviations and spellings ({int(abbr["kind"].isin(["abbreviation", "spelling"]).sum())})

`source` says where the reading comes from; `confidence` high = LOINC's
synonym fields agree at 80% or more; check = please look. `clinical_reading`
is Claude's reading where it differs from LOINC's (pick one).

{_table(abbr[abbr["kind"].isin(["abbreviation", "spelling"])],
        ["token", "kind", "proposal", "clinical_reading", "source", "confidence", "dev_labels",
         "examples"])}
## Phrase synonyms ({len(syn)})

{_table(syn, ["phrase", "proposal", "source", "confidence", "dev_labels", "examples"])}
## Guards: how the code's analyte relates to the label's ({len(picked)} picked of {len(guards)})

A candidate whose analyte name holds the gold analyte's words plus more.
Answer with the relation: different (another analyte), narrower (a kind,
part or specimen of it), broader (it and more: a panel, a combination),
same. `suggested_relation` is a first guess from LOINC's component tree and
the names.

{_table(picked, ["base", "not", "extra", "suggested_relation", "items_shown",
                 "picked_by_retrieval", "picked_by_sonnet", "examples"])}
## Not a synonym: shown among the 20 in three or more items ({len(often)})

{_table(often, ["base", "not", "extra", "items_shown", "examples"])}
## Cues kept apart (not synonyms)

Result-type cues (count vs fraction, for the result-type job):
{", ".join(sorted(abbr.loc[abbr["kind"].eq("result-type cue"), "token"]))}.
Specimen words: {", ".join(sorted(abbr.loc[abbr["kind"].eq("specimen word"), "token"]))}.
Method cues: {", ".join(sorted(abbr.loc[abbr["kind"].eq("method cue"), "token"]))}.

## Left open ({int(abbr["kind"].isin(["unresolved", "ambiguous"]).sum())})

{_table(abbr[abbr["kind"].isin(["unresolved", "ambiguous"])],
        ["token", "kind", "loinc_core", "loinc_share", "examples"])}
## How retrieval would use it, once approved

1. Abbreviations, spellings and phrase synonyms expand the label before
   both searches, as normalize.ABBREVIATIONS does today.
2. A "not a synonym" guard demotes a candidate whose analyte holds the
   label's analyte words plus the guard's extra words, unless the label says
   those words (e.g. "Hemoglobin" demotes hemoglobin A1c; "Hemoglobin A1c" does not).
3. Effects are measured on dev items only, on the strict score and the ladder.
"""
    (out / "REVIEW.md").write_text(text)


def component_nesting(release: Path, terms: pd.DataFrame):
    """nested(a, b): LOINC's component tree files analyte core b under analyte core a."""
    hierarchy = lf.read_member(release, lf.HIERARCHY_MEMBER)
    comp_of, above = lf.component_tree(hierarchy)
    nodes_of: dict[str, set[str]] = {}
    for code, core in zip(terms["LOINC_NUM"], terms["analyte-core"].fillna(terms["COMPONENT"]),
                          strict=True):
        if code in comp_of:
            nodes_of.setdefault(str(core).lower(), set()).add(comp_of[code])

    def nested(a: str, b: str) -> bool:
        anc = {u for n in nodes_of.get(b, ()) for u in above.get(n, [])}
        return bool(anc & nodes_of.get(a, set()))

    return nested


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results"))
    ap.add_argument("--release", type=Path, required=True)
    ap.add_argument("--split", type=Path, default=Path("tools/evaluation/split.json"))
    ap.add_argument("--out", type=Path, default=Path("results/dictionary"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    items, _, gold, _ = _load_items_and_queries(args.data_dir)
    dev_gold = split_mod.gold_by_part(gold, items, split_mod.read_split(args.split))["dev"]
    dev_gold = dev_gold.dropna()
    labels = items.loc[dev_gold.index, "label"].tolist()

    terms = lf.read_terms(args.release)
    extra = lf.read_member(args.release, lf.LOINC_MEMBER,
                           usecols=["LOINC_NUM", "RELATEDNAMES2", "SHORTNAME"])
    terms = terms.merge(extra, on="LOINC_NUM", how="left")
    lab = terms[terms["CLASSTYPE"].eq("1") & terms["STATUS"].isin(LIVE)]
    core_of = terms.set_index("LOINC_NUM")["analyte-core"].fillna(
        terms.set_index("LOINC_NUM")["COMPONENT"]).to_dict()

    vocab = ld.name_vocabulary(lab)
    index = ld.synonym_index(lab, core_of)
    abbr = ld.propose_abbreviations(labels, vocab, index, normalize.ABBREVIATIONS)
    abbr.to_csv(args.out / "abbreviations.tsv", sep="\t", index=False)
    syn = ld.propose_synonyms(labels, vocab, index)
    syn.to_csv(args.out / "synonyms.tsv", sep="\t", index=False)
    covered = {w for p in syn["phrase"] for w in p.split()}
    unresolved = abbr["kind"].eq("unresolved") & abbr["token"].isin(covered)
    abbr.loc[unresolved, "kind"] = "see synonyms"
    abbr.to_csv(args.out / "abbreviations.tsv", sep="\t", index=False)

    cands = pd.read_parquet(args.runs_dir / "candidates_rerank_hybrid.parquet",
                            columns=["query_idx", "rank", "loinc"])
    cands = cands[cands["query_idx"].isin(dev_gold.index)].sort_values(["query_idx", "rank"])
    lists = {int(q): g["loinc"].tolist() for q, g in cands.groupby("query_idx")}
    sonnet = pd.read_parquet(args.runs_dir / "candidates_adjudicate_dev.parquet",
                             columns=["query_idx", "rank", "loinc"])
    sonnet = sonnet[sonnet["rank"].eq(1) & sonnet["loinc"].ne(ABSTAIN)]
    picks = {"retrieval": {q: v[0] for q, v in lists.items() if v},
             "sonnet": dict(zip(sonnet["query_idx"].astype(int), sonnet["loinc"], strict=True))}
    dev = pd.DataFrame({"query_idx": dev_gold.index.astype(int), "gold": dev_gold.to_numpy(),
                        "label": items.loc[dev_gold.index, "label"].to_numpy()})
    guards = ld.propose_guards(dev, lists, core_of, picks)
    nested = component_nesting(args.release, terms)
    if len(guards):
        sugg = [ld.suggest_relation(b, o, nested) for b, o in zip(guards["base"], guards["not"],
                                                                   strict=True)]
        guards["suggested_relation"] = [r for r, _ in sugg]
        guards["suggestion_reason"] = [why for _, why in sugg]
    guards.to_csv(args.out / "not_synonyms.tsv", sep="\t", index=False)
    write_review(args.out, abbr, syn, guards, len(labels))

    print("abbreviations by kind:", abbr["kind"].value_counts().to_dict())
    print("synonyms:", len(syn), "| guards:", len(guards),
          "| guards picked at least once:", int((guards.filter(like="picked_by").sum(axis=1) > 0)
                                                .sum()) if len(guards) else 0)


if __name__ == "__main__":
    main()
