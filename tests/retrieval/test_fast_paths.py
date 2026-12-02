import numpy as np
from rank_bm25 import BM25Okapi

from hts_defer.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from hts_defer.retrieval.bm25 import ruling_text, tokenize
from hts_defer.retrieval.hybrid import hybrid_search_batch
from retrieval.fixtures import RULINGS, fake_embed

QUERIES = ["bluetooth speaker", "cotton knit sweater shirt", "the the coffee coffee", "unknownword", "wool"]


def test_bm25_matches_rank_bm25():
    ref = BM25Okapi([tokenize(ruling_text(r)) for r in RULINGS])
    fast = BM25Retriever(RULINGS)
    for q in QUERIES:
        assert np.allclose(fast.scores(q), ref.get_scores(tokenize(q)))


def test_batch_equals_per_query_hybrid():
    bm25, dense = BM25Retriever(RULINGS), DenseRetriever(RULINGS, fake_embed)
    one = HybridRetriever(bm25, dense, pool=8)
    batch = hybrid_search_batch(bm25, dense, QUERIES, k=5, pool=8, chunk=2)
    for q, got in zip(QUERIES, batch, strict=True):
        want = one.search(q, 5)
        assert [(h.ruling.ruling_id, h.score) for h in got] == [(h.ruling.ruling_id, h.score) for h in want]
