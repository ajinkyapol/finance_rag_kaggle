"""Dense, BM25 and RRF-hybrid retrieval returning ranked corpus document IDs.

Every method returns the same shape: an ordered list of unique
``(doc_id, score)`` pairs, best first.
"""

from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .data import Record
from .indexing import get_client, open_index

Ranking = list[tuple[str, float]]

_TOKEN_RE = re.compile(r"[a-z]+|\d[\d,]*(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers (decimals kept, thousands commas removed).

    Used identically for documents and queries; numbers matter because
    queries ask for specific years and values.
    """
    return [t.replace(",", "") for t in _TOKEN_RE.findall(text.lower())]


def rrf_fuse(rankings: list[Ranking], k: int = config.RRF_K) -> Ranking:
    """Reciprocal rank fusion: score(d) = sum over rankers of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    # score desc, then id for a deterministic order on ties
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    """Searches the per-variant indexes with a chosen method."""

    METHODS = ("dense", "bm25", "hybrid")

    def __init__(self, variants: dict[str, list[Record]], client=None):
        self._records = variants
        self._client = client
        self._collections: dict = {}
        self._bm25: dict[str, BM25Okapi] = {}

    # ---- validation ----------------------------------------------------------
    def _check(self, method: str, variant: str, k: int) -> None:
        if variant not in self._records:
            raise ValueError(f"Unknown variant {variant!r}; available: {sorted(self._records)}")
        if method not in self.METHODS:
            raise ValueError(f"Unknown method {method!r}; expected one of {self.METHODS}")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

    # ---- rankers -------------------------------------------------------------
    def dense(self, variant: str, query_vector, k: int) -> Ranking:
        if variant not in self._collections:
            self._collections[variant] = open_index(variant, self._client or get_client())
        col = self._collections[variant]
        res = col.query(
            query_embeddings=[np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results=min(k, col.count()),
        )
        # cosine distance -> similarity
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def bm25(self, variant: str, query_text: str, k: int) -> Ranking:
        if variant not in self._bm25:
            self._bm25[variant] = BM25Okapi([tokenize(r.text) for r in self._records[variant]])
        scores = self._bm25[variant].get_scores(tokenize(query_text))
        order = np.argsort(-scores, kind="stable")[:k]
        records = self._records[variant]
        # drop documents that share no term with the query (score 0)
        return [(records[i].id, float(scores[i])) for i in order if scores[i] != 0]

    # ---- public --------------------------------------------------------------
    def search(self, method: str, variant: str, query_text: str, query_vector, k: int = 10) -> Ranking:
        self._check(method, variant, k)
        if method == "dense":
            return self.dense(variant, query_vector, k)
        if method == "bm25":
            return self.bm25(variant, query_text, k)
        depth = max(config.CANDIDATE_DEPTH, k)
        fused = rrf_fuse(
            [self.dense(variant, query_vector, depth), self.bm25(variant, query_text, depth)]
        )
        return fused[:k]
