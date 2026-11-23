"""Hybrid retrieval: reciprocal rank fusion of several retrievers, optional rerank."""
from __future__ import annotations

from collections.abc import Callable

from hts_defer.interfaces import Retriever
from hts_defer.schema import Hit

RerankFn = Callable[[str, list[Hit]], list[Hit]]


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
        scores: dict[str, float] = {}
        rulings = {}
        for part in self.parts:
            for rank, h in enumerate(part.search(query, self.pool), start=1):
                rid = h.ruling.ruling_id
                rulings[rid] = h.ruling
                scores[rid] = scores.get(rid, 0.0) + 1.0 / (self.rrf_k + rank)
        order = sorted(scores, key=lambda rid: -scores[rid])
        hits = [Hit(ruling=rulings[rid], score=scores[rid]) for rid in order]
        if self.rerank_fn:
            hits = self.rerank_fn(query, hits[: self.rerank_top]) + hits[self.rerank_top :]
        return hits[:k]
