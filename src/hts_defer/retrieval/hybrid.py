"""Hybrid retrieval: reciprocal rank fusion of several retrievers, optional rerank."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from hts_defer.interfaces import Retriever
from hts_defer.retrieval.dense import DenseRetriever, _normalize
from hts_defer.schema import Hit

RerankFn = Callable[[str, list[Hit]], list[Hit]]


def rrf_fuse(rank_lists: list[list[Hit]], rrf_k: int = 60) -> list[Hit]:
    """Reciprocal rank fusion of best-first hit lists; every fused hit, best first."""
    scores: dict[str, float] = {}
    rulings = {}
    for hits in rank_lists:
        for rank, h in enumerate(hits, start=1):
            rid = h.ruling.ruling_id
            rulings[rid] = h.ruling
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
    order = sorted(scores, key=lambda rid: -scores[rid])
    return [Hit(ruling=rulings[rid], score=scores[rid]) for rid in order]


class HybridRetriever:
    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        rrf_k: int = 60,
        pool: int = 50,
        rerank_fn: RerankFn | None = None,
        rerank_top: int = 20,
    ):
        self.parts = (bm25, dense)
        self.rrf_k, self.pool = rrf_k, pool
        self.rerank_fn, self.rerank_top = rerank_fn, rerank_top

    def search(self, query: str, k: int = 10) -> list[Hit]:
        hits = rrf_fuse([part.search(query, self.pool) for part in self.parts], self.rrf_k)
        if self.rerank_fn:
            hits = self.rerank_fn(query, hits[: self.rerank_top]) + hits[self.rerank_top :]
        return hits[:k]


def hybrid_search_batch(
    bm25: Retriever, dense: DenseRetriever, queries: list[str], k: int = 10,
    pool: int = 50, rrf_k: int = 60, chunk: int = 1000, on_chunk: Callable[[int], None] | None = None,
) -> list[list[Hit]]:
    """HybridRetriever(bm25, dense, rrf_k, pool).search for many queries at once: one embed call and
    chunked matrix products for the dense side. Same rankings as the per-query path."""
    q = _normalize(dense.embed_fn(queries))
    out: list[list[Hit]] = []
    for lo in range(0, len(queries), chunk):
        sims = q[lo : lo + chunk] @ dense.matrix.T
        tops = np.argsort(-sims, axis=1, kind="stable")[:, :pool]
        for j, top in enumerate(tops):
            dense_hits = [Hit(ruling=dense.rulings[i], score=float(sims[j, i])) for i in top]
            out.append(rrf_fuse([bm25.search(queries[lo + j], pool), dense_hits], rrf_k)[:k])
        if on_chunk:
            on_chunk(len(out))
    return out
