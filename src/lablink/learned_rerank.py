"""A small learned reranker on top of the saved candidate lists, with LOINC-family features.

Point 4 of Aram's list: use similar and umbrella codes when reranking. Each
(item, candidate) pair gets features from the saved cross-encoder score and
ranks, the candidate's place in its LOINC family (umbrellas above, codes it
covers, its test concept's best score in the list, common test rank), the
item's specimen preference and result-type cue, and how the label's words
meet the candidate's component. A gradient-boosted classifier scores pairs;
each dev item is scored by a model trained on the other folds.

Experimental, kept out of the assignment; dev items only. No new code is
ever added to a list: the model only reorders it.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

from lablink import family_retrieval as fr
from lablink import lab_dictionary as ld
from lablink import normalize
from lablink import result_type as rt

FEATURES = [
    "ce_score", "ce_rank", "input_rank", "retrieval_score", "ce_gap_to_top",
    "concept_best_ce", "is_concept_best", "concept_in_list", "analyte_in_list",
    "spec_pref", "cue_match", "log_common_rank", "is_ranked", "most_used_in_analyte",
    "most_used_in_concept", "n_umbrellas", "n_covers", "levels_above", "is_representative",
    "method_less", "system_unspecified", "label_overlap", "extra_words",
]
_WORDS = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(_WORDS.findall(normalize.normalize_label(text)))


def build_features(candidates: pd.DataFrame, labels: Mapping[int, str], groups: pd.Series,
                   index_table: pd.DataFrame, item_prefs: Mapping[int, Mapping]) -> pd.DataFrame:
    """One row per (item, candidate) with FEATURES.

    candidates: query_idx, rank, loinc, score (cross-encoder), retrieval_rank,
    retrieval_score. index_table: the `lablink loinc-index` table (LOINC_NUM
    index). item_prefs: query_idx -> learned specimen preferences (cross-fitted).
    """
    ix = index_table
    out = []
    for q, g in candidates.sort_values(["query_idx", "rank"]).groupby("query_idx", sort=True):
        q = int(q)
        label_words = _words(labels.get(q, ""))
        want, avoid = rt.label_cues(labels.get(q, ""))
        prefs = fr.prefs_for(groups[q], item_prefs.get(q, {}))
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
                "cue_match": ((klass in want) - (klass in avoid)) if (want or avoid) else 0,
                "log_common_rank": math.log1p(used) if math.isfinite(used) else 10.0,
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
            })
    return pd.DataFrame(out)


def fold_assignment(query_idx, folds: int = 5, seed: int = 6854) -> dict[int, int]:
    """The fold of each item; use the same one for every cross-fitted piece."""
    items = np.array(sorted(set(int(q) for q in query_idx)))
    return dict(zip(items.tolist(), np.random.default_rng(seed).integers(0, folds, len(items))
                    .tolist(), strict=True))


def cross_fitted_rerank(features: pd.DataFrame, gold: pd.Series, fold_of: Mapping[int, int],
                        seed: int = 6854, model=None) -> pd.DataFrame:
    """Each item reranked by a model trained on the other folds' items.

    Returns query_idx, loinc, rank (new), proba, input rank, for every candidate.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    folds = max(fold_of.values()) + 1
    f = features.assign(fold=features["query_idx"].map(fold_of),
                        y=(features["loinc"] == features["query_idx"].map(gold)).astype(int))
    parts = []
    for k in range(folds):
        train, test = f[f["fold"].ne(k)], f[f["fold"].eq(k)]
        clf = model or HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                     max_leaf_nodes=15, random_state=seed)
        clf.fit(train[FEATURES], train["y"])
        parts.append(test.assign(proba=clf.predict_proba(test[FEATURES])[:, 1]))
    scored = pd.concat(parts)
    scored = scored.sort_values(["query_idx", "proba", "rank"], ascending=[True, False, True],
                                kind="mergesort")
    scored["input_rank"] = scored["rank"]
    scored["rank"] = scored.groupby("query_idx").cumcount() + 1
    return scored[["query_idx", "rank", "loinc", "proba", "input_rank"]].reset_index(drop=True)
