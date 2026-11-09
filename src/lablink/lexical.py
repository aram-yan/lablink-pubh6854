"""Lexical retrieval: BM25 over catalog_text, fused with the dense candidates.

Owner: Aram. The embedding model has no notion of how rare a word is in the
catalog, so a rare analyte name counts no more than a common one. BM25 weights
each query word by its inverse document frequency over the catalog, and
reciprocal rank fusion (RRF) merges that ranking with the dense one.

K1, B and RRF_C are the usual published defaults and are deliberately not
tuned: the 1,373 scorable items are the only labelled data, so fitting these
to them would inflate the ablation row.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from lablink.retrieve import CANDIDATE_COLUMNS, CATALOG_COLUMNS

K1 = 1.5
B = 0.75
RRF_C = 60
MODEL_NAME = f"bm25(k1={K1},b={B})+rrf(c={RRF_C})"

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-cased alphanumeric runs; `|` and all other punctuation only separate words."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    """Inverted index over catalog_text holding each word's per-row BM25 weight.

    idf is log(1 + (N - df + 0.5) / (df + 0.5)), which stays positive for a
    word found in nearly every row, so a common word never lowers a score.
    """

    def __init__(self, catalog: pd.DataFrame, k1: float = K1, b: float = B):
        missing = set(CATALOG_COLUMNS) - set(catalog.columns)
        if missing:
            raise ValueError(f"catalog lacks columns {sorted(missing)}")
        if catalog.empty:
            raise ValueError("catalog is empty")
        self.codes = catalog["loinc"].to_numpy()
        self.n_rows = len(catalog)

        postings: dict[str, tuple[list[int], list[int]]] = {}
        lengths = np.zeros(self.n_rows)
        for row, text in enumerate(catalog["catalog_text"].fillna("")):
            counts = Counter(tokenize(text))
            lengths[row] = sum(counts.values())
            for word, count in counts.items():
                rows, tfs = postings.setdefault(word, ([], []))
                rows.append(row)
                tfs.append(count)

        mean_length = lengths.mean() or 1.0  # every text blank: nothing to normalise by
        saturation = k1 * (1 - b + b * lengths / mean_length)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, (rows, tfs) in postings.items():
            row_ids = np.asarray(rows, dtype=np.int64)
            tf = np.asarray(tfs, dtype=float)
            idf = math.log(1 + (self.n_rows - len(rows) + 0.5) / (len(rows) + 0.5))
            self._postings[word] = (row_ids, idf * tf * (k1 + 1) / (tf + saturation[row_ids]))

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every catalog row; a word repeated in the query counts once."""
        out = np.zeros(self.n_rows)
        for word in dict.fromkeys(tokenize(query)):  # first-seen order: reruns sum identically
            if word in self._postings:
                rows, weights = self._postings[word]
                out[rows] += weights
        return out

    def search(self, queries: list[str], k: int = 50) -> pd.DataFrame:
        """Long table with CANDIDATE_COLUMNS; rank is 1-based, best first.

        Only rows sharing a word with the query come back, so a query can have
        fewer than k candidates, or none. Ties keep catalog order.
        """
        if k < 1:
            raise ValueError("k must be >= 1")
        query_idx: list[int] = []
        ranks: list[int] = []
        rows: list[int] = []
        scores: list[float] = []
        for i, query in enumerate(queries):
            query_scores = self.scores(query)
            hits = np.flatnonzero(query_scores)
            top = hits[np.argsort(-query_scores[hits], kind="stable")[:k]]
            query_idx.extend([i] * len(top))
            ranks.extend(range(1, len(top) + 1))
            rows.extend(top.tolist())
            scores.extend(query_scores[top].tolist())
        return pd.DataFrame(
            {
                "query_idx": np.asarray(query_idx, dtype=np.int64),
                "rank": np.asarray(ranks, dtype=np.int64),
                "loinc": self.codes[np.asarray(rows, dtype=np.int64)],
                "score": np.asarray(scores, dtype=float),
            }
        )[CANDIDATE_COLUMNS]


def reciprocal_rank_fusion(
    dense: pd.DataFrame, lexical: pd.DataFrame, k: int = 50, c: int = RRF_C
) -> pd.DataFrame:
    """Merge two candidate tables; a code's score is the sum over lists of 1 / (c + rank).

    Only codes present in an input list can appear. A score tie goes to the
    better dense rank, and a code absent from the dense list loses it, so ties
    favour the incumbent. That order is total: two codes absent from the dense
    list have different lexical ranks, so they can never tie.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    for name, table in (("dense", dense), ("lexical", lexical)):
        missing = set(CANDIDATE_COLUMNS) - set(table.columns)
        if missing:
            raise ValueError(f"{name} candidates lack columns {sorted(missing)}")
        if table.duplicated(["query_idx", "loinc"]).any():
            raise ValueError(f"{name} candidates repeat a code within a query")

    keys = ["query_idx", "loinc"]
    fused = pd.concat([dense[[*keys, "rank"]], lexical[[*keys, "rank"]]], ignore_index=True)
    fused["score"] = 1.0 / (c + fused["rank"])
    fused = fused.groupby(keys, as_index=False)["score"].sum()
    fused = fused.merge(
        dense[[*keys, "rank"]].rename(columns={"rank": "dense_rank"}), on=keys, how="left"
    ).sort_values(
        ["query_idx", "score", "dense_rank"],
        ascending=[True, False, True],
        na_position="last",
        kind="mergesort",
    )
    fused["rank"] = fused.groupby("query_idx").cumcount() + 1
    return fused.loc[fused["rank"] <= k, CANDIDATE_COLUMNS].reset_index(drop=True)
