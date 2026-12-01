"""The candidate list after each stage of the pipeline (dev items; test_list: test).

Shared by error_analysis.py and llm_prompt_inputs.py, so the lists they
describe and the lists sent to the LLM are the same ones:

1. hybrid search (dense + BM25, 50 codes)
2. cross-encoder rerank
3. reorder within a test (specimen rule) + result type (label cues)
4. learned reranker, each item scored by a model trained on the other folds
5. the learned order, then the label's cues once more (the reranker alone can
   override a "#" or "%" in the label)
"""
from __future__ import annotations

from collections.abc import Collection, Mapping

import pandas as pd

from lablink import family_retrieval as fr
from lablink import learned_rerank as lr
from lablink import result_type as rt
from lablink import specimen as sp

STAGES = ("1. hybrid search", "2. cross-encoder rerank",
          "3. reorder (specimen rule) + result type", "4. learned reranker",
          "5. learned reranker, then the label's cues")


def stage_lists(hybrid: pd.DataFrame, reranked: pd.DataFrame, *, labels: Mapping[int, str],
                fluids: Mapping[int, str], groups: pd.Series, table: pd.DataFrame,
                prefs: Mapping[int, dict], dev: pd.Series, fold_of: Mapping[int, int],
                parts: pd.DataFrame, rt_parts: pd.DataFrame, defaults,
                drop: Collection[str] = ()) -> dict[str, pd.DataFrame]:
    """Stage name -> candidate table (query_idx, rank, loinc, score, ...), STAGES order."""
    rule = {q: sp.rule_prefs(labels[q], fluids[q], defaults) for q in labels}
    reordered = rt.reorder_result_type(
        fr.reorder_within_concepts(reranked, parts, lambda q: {}, rule=rule.get),
        rt_parts, labels, drop_cues=drop)
    learned = lr.cross_fitted_rerank(
        lr.build_features(reranked, labels, groups, table, prefs), dev, fold_of)
    # the label's cues win over the learned order (cue first; otherwise the learned order)
    cued = rt.reorder_result_type(learned, rt_parts, labels, use_rank=False, drop_cues=drop)
    return dict(zip(STAGES, (hybrid, reranked, reordered, learned, cued), strict=True))


def test_list(dev_reranked: pd.DataFrame, test_reranked: pd.DataFrame, *,
              labels: Mapping[int, str], groups: pd.Series, table: pd.DataFrame,
              dev_prefs: Mapping[int, dict], test_prefs: Mapping[int, dict], dev: pd.Series,
              rt_parts: pd.DataFrame, drop: Collection[str] = ()) -> pd.DataFrame:
    """Stage 5 for test items: the learned reranker trained on every dev item (as
    `lablink learned-rerank --part test`), then the label's cues. No test gold is read.

    dev_prefs: each dev item's specimen preferences learned without its own gold
    (lr.prefs_by_fold); test_prefs: those learned on all dev items.
    """
    model = lr.train(lr.build_features(dev_reranked, labels, groups, table, dev_prefs), dev)
    learned = lr.rank_with(model, lr.build_features(test_reranked, labels, groups, table,
                                                    test_prefs))
    return rt.reorder_result_type(learned, rt_parts, labels, use_rank=False, drop_cues=drop)
