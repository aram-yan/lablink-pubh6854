"""A small learned reranker on top of the saved candidate lists, with LOINC-family features.

Point 4 of Aram's list: use similar and umbrella codes when reranking. Each
(item, candidate) pair gets features from the saved cross-encoder score and
ranks, the candidate's place in its LOINC family (umbrellas above, codes it
covers, its test concept's best score in the list, common test rank), the
item's specimen preference (learned, and Aram's rule: a specimen the label
or fluid names, else blood, serum or plasma) and result-type cue, and how the label's words
meet the candidate's component. A gradient-boosted classifier scores pairs;
each dev item is scored by a model trained on the other folds.

Experimental, kept out of the assignment; dev items only. No new code is
ever added to a list: the model only reorders it.
"""
from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping

import numpy as np
import pandas as pd

from lablink import family_retrieval as fr
from lablink import lab_dictionary as ld
from lablink import normalize
from lablink import result_type as rt
from lablink import specimen as sp

FEATURES = [
    "ce_score", "ce_rank", "input_rank", "retrieval_score", "ce_gap_to_top",
    "concept_best_ce", "is_concept_best", "concept_in_list", "analyte_in_list",
    "spec_pref", "cue_match", "log_common_rank", "is_ranked",
    "most_used_in_analyte", "most_used_in_concept", "n_umbrellas", "n_covers", "levels_above",
    "is_representative", "method_less", "system_unspecified", "label_overlap", "extra_words",
]
# Aram's specimen rule as features; built by build_features but left out of FEATURES:
# on dev they added nothing beyond the learned specimen share (specimen_rule_experiment.py)
RULE_FEATURES = ["spec_rule", "specimen_stated"]
# the reviewed dictionary's guards (lablink.approved_dictionary): built when guards are given
GUARD_FEATURES = ["guard_different", "guard_narrower", "guard_broader"]
_WORDS = re.compile(r"[a-z0-9]+")


def _words(text: str, terms: Mapping[str, str] | None = None) -> set[str]:
    if terms is None:
        return set(_WORDS.findall(normalize.normalize_label(text)))
    from lablink import approved_dictionary as ad

    return set(_WORDS.findall(ad.normalize_label(text, terms)))


NEEDED = ["query_idx", "rank", "loinc", "score", "retrieval_rank", "retrieval_score"]


def build_features(candidates: pd.DataFrame, labels: Mapping[int, str], groups: pd.Series,
                   index_table: pd.DataFrame, item_prefs: Mapping[int, Mapping],
                   coarse_rank: bool = True, specimen_defaults: Mapping | None = None,
                   terms: Mapping[str, str] | None = None, guards: Mapping | None = None,
                   drop_cues: Collection[str] = ()) -> pd.DataFrame:
    """One row per (item, candidate) with FEATURES.

    candidates: NEEDED columns (a `lablink rerank` table). index_table: the
    `lablink loinc-index` table (LOINC_NUM index). item_prefs: query_idx ->
    learned specimen preferences (cross-fitted for items the model trains on).
    coarse_rank puts COMMON_TEST_RANK in coarse buckets, so the model cannot
    learn which code a rank belongs to. specimen_defaults: analyte exceptions to
    the blood default for the spec_rule feature (lablink.specimen.analyte_defaults).
    terms, guards, drop_cues: the reviewed dictionary (lablink.approved_dictionary): terms
    rewrite the label for the word features, guards add GUARD_FEATURES, drop_cues are
    result-type cue words not to use.
    """
    missing = set(NEEDED) - set(candidates.columns)
    if missing:
        raise ValueError(f"candidates lack {sorted(missing)}: pass a `lablink rerank` table")
    ix = index_table
    out = []
    for q, g in candidates.sort_values(["query_idx", "rank"]).groupby("query_idx", sort=True):
        q = int(q)
        label_words = _words(labels.get(q, ""), terms)
        want, avoid = rt.label_cues(labels.get(q, ""), drop_cues)
        prefs = fr.prefs_for(groups[q], item_prefs.get(q, {}))
        fluid = str(groups[q]).split("|")[0]
        rule = sp.rule_prefs(labels.get(q, ""), fluid, specimen_defaults)
        stated = float(sp.names_specimen(labels.get(q, ""), fluid))
        codes = g["loinc"].tolist()
        info = ix.reindex(codes)
        concept = info["concept_key"].fillna("").tolist()
        analyte = list(zip(info["analyte_core"].fillna(""), info["SYSTEM"].fillna(""),
                           strict=True))
        ce = g["score"].to_numpy(dtype=float)
        rank_used = info["common_test_rank"].fillna(math.inf).to_numpy(dtype=float)
        best_ce: dict[str, float] = {}
        best_used_concept: dict[str, float] = {}
        best_used_analyte: dict[tuple, float] = {}
        for k, a, s, u in zip(concept, analyte, ce, rank_used, strict=True):
            best_ce[k] = max(best_ce.get(k, -math.inf), s)
            best_used_concept[k] = min(best_used_concept.get(k, math.inf), u)
            best_used_analyte[a] = min(best_used_analyte.get(a, math.inf), u)
        flags = [""] * len(codes)
        if guards is not None:
            from lablink import approved_dictionary as ad

            flags = ad.guard_flags(labels.get(q, ""), codes,
                                   dict(zip(codes, info["analyte_core"].fillna(""), strict=True)),
                                   guards, terms)
        n_concept = pd.Series(concept).value_counts().to_dict()
        n_analyte = pd.Series(analyte).value_counts().to_dict()
        for i, c in enumerate(codes):
            r = info.iloc[i]
            klass = rt.result_class(r.get("PROPERTY", ""), r.get("SCALE_TYP", ""),
                                    "/" if "/" in str(r.get("COMPONENT", "")) else "")
            comp_words = set(ld.tokens(r.get("COMPONENT", "")))
            used = rank_used[i]
            out.append({
                "query_idx": q, "loinc": c, "rank": int(g["rank"].iloc[i]),
                "ce_score": ce[i], "ce_rank": i + 1,
                "input_rank": float(g["retrieval_rank"].iloc[i]),
                "retrieval_score": float(g["retrieval_score"].iloc[i]),
                "ce_gap_to_top": ce[0] - ce[i],
                "concept_best_ce": best_ce[concept[i]],
                "is_concept_best": float(ce[i] == best_ce[concept[i]]),
                "concept_in_list": n_concept[concept[i]],
                "analyte_in_list": n_analyte[analyte[i]],
                "spec_pref": prefs.get(str(r.get("SYSTEM", "")), 0.0),
                "spec_rule": rule.weight(r.get("SYSTEM", ""), r.get("COMPONENT", "")),
                "specimen_stated": stated,
                "cue_match": ((klass in want) - (klass in avoid)) if (want or avoid) else 0,
                "log_common_rank": (math.floor(math.log1p(used)) if coarse_rank
                                    else math.log1p(used)) if math.isfinite(used) else 10.0,
                "is_ranked": float(math.isfinite(used)),
                "most_used_in_analyte": float(math.isfinite(used)
                                              and used == best_used_analyte[analyte[i]]),
                "most_used_in_concept": float(math.isfinite(used)
                                              and used == best_used_concept[concept[i]]),
                "n_umbrellas": float(r.get("n_umbrellas", 0) or 0),
                "n_covers": float(r.get("n_covers", 0) or 0),
                "levels_above": float(r.get("levels_above", 0) or 0),
                "is_representative": float(bool(r.get("is_representative", False))),
                "method_less": float(not str(r.get("METHOD_TYP", "") or "")),
                "system_unspecified": float(str(r.get("SYSTEM", "")).split("^")[0]
                                            in ("XXX", "{Specimen}")),
                "label_overlap": len(label_words & comp_words) / max(len(comp_words), 1),
                "extra_words": len(comp_words - label_words - ld.NOT_ANALYTE_WORDS),
                **({f"guard_{rel}": float(flags[i] == rel) for rel in ("different", "narrower",
                                                                         "broader")}
                   if guards is not None else {}),
            })
    return pd.DataFrame(out)


def make_model(seed: int = 6854):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                          random_state=seed)


def grouped_folds(gold: pd.Series, folds: int = 5, seed: int = 6854) -> dict[int, int]:
    """Folds by gold code: items that share a gold code always share a fold, so no code
    is seen in training and testing at once."""
    codes = sorted(set(gold.dropna()))
    code_fold = fold_assignment(range(len(codes)), folds, seed)
    by_code = {c: code_fold[i] for i, c in enumerate(codes)}
    return {int(q): by_code[g] for q, g in gold.dropna().items()}


def prefs_by_fold(gold: pd.Series, groups: pd.Series, system_of: Mapping[str, str],
                  fold_of: Mapping[int, int]) -> dict[int, dict]:
    """Specimen preferences for each item, learned on the other folds' items."""
    out: dict[int, dict] = {}
    for k in sorted(set(fold_of.values())):
        train = [q for q in gold.dropna().index if fold_of[int(q)] != k]
        learned = fr.learn_specimen_prefs(gold[train], groups, system_of)
        out.update({int(q): learned for q in gold.dropna().index if fold_of[int(q)] == k})
    return out


def train(features: pd.DataFrame, gold: pd.Series, seed: int = 6854):
    """A model fitted on every item of *features* that has a gold code."""
    f = features[features["query_idx"].isin(gold.dropna().index)]
    y = (f["loinc"] == f["query_idx"].map(gold)).astype(int)
    return make_model(seed).fit(f[FEATURES], y)


def rank_with(model, features: pd.DataFrame) -> pd.DataFrame:
    """Candidates reordered by the model's probability; score = that probability."""
    scored = features.assign(score=model.predict_proba(features[FEATURES])[:, 1])
    return _order(scored)


def _order(scored: pd.DataFrame) -> pd.DataFrame:
    scored = scored.sort_values(["query_idx", "score", "rank"], ascending=[True, False, True],
                                kind="mergesort")
    scored = scored.assign(input_rank=scored["rank"], input_score=scored["ce_score"])
    scored["rank"] = scored.groupby("query_idx").cumcount() + 1
    return scored[["query_idx", "rank", "loinc", "score", "input_rank", "input_score"]] \
        .reset_index(drop=True)


def fold_assignment(query_idx, folds: int = 5, seed: int = 6854) -> dict[int, int]:
    """The fold of each item; use the same one for every cross-fitted piece."""
    items = np.array(sorted(set(int(q) for q in query_idx)))
    return dict(zip(items.tolist(), np.random.default_rng(seed).integers(0, folds, len(items))
                    .tolist(), strict=True))


def cross_fitted_rerank(features: pd.DataFrame, gold: pd.Series, fold_of: Mapping[int, int],
                        seed: int = 6854, model=None, columns=None) -> pd.DataFrame:
    """Each item reranked by a model trained on the other folds' items.

    Returns query_idx, rank (new), loinc, score (the model's probability),
    input_rank and input_score (the cross-encoder's), for every candidate.
    columns: the features to use (default FEATURES), for ablations.
    """
    columns = list(columns or FEATURES)
    folds = max(fold_of.values()) + 1
    f = features.assign(fold=features["query_idx"].map(fold_of),
                        y=(features["loinc"] == features["query_idx"].map(gold)).astype(int))
    parts = []
    for k in range(folds):
        train, test = f[f["fold"].ne(k)], f[f["fold"].eq(k)]
        clf = model or make_model(seed)
        clf.fit(train[columns], train["y"])
        parts.append(test.assign(score=clf.predict_proba(test[columns])[:, 1]))
    return _order(pd.concat(parts))
