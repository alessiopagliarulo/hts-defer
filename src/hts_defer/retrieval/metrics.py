"""Retrieval metrics."""
from __future__ import annotations

from hts_defer.interfaces import Retriever
from hts_defer.schema import prefix


def recall_at_k(
    retriever: Retriever, queries_with_gold_hts10: list[tuple[str, str]], k: int, level: int
) -> float:
    """Fraction of queries where some top-k hit shares the gold code's first `level` digits."""
    if not queries_with_gold_hts10:
        return 0.0
    found = sum(
        any(prefix(h.ruling.hts10, level) == prefix(gold, level) for h in retriever.search(q, k))
        for q, gold in queries_with_gold_hts10
    )
    return found / len(queries_with_gold_hts10)
