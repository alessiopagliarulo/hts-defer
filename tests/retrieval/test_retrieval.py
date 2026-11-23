import numpy as np
import pytest

from hts_defer.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, recall_at_k
from hts_defer.schema import Hit
from retrieval.fixtures import RULINGS, fake_embed


def stub(ids: list[str]):
    by_id = {r.ruling_id: r for r in RULINGS}

    class Stub:
        def search(self, query, k=10):
            return [Hit(ruling=by_id[i], score=1.0) for i in ids][:k]

    return Stub()


def test_bm25_exact_match_first():
    hits = BM25Retriever(RULINGS).search("stainless steel vacuum insulated water bottle", k=3)
    assert hits[0].ruling.ruling_id == "N008"
    assert len(hits) == 3


def test_dense_with_fake_embedder():
    dense = DenseRetriever(RULINGS, fake_embed)
    assert dense.search("roasted coffee beans whole", k=1)[0].ruling.ruling_id == "N018"


def test_save_load_roundtrip(tmp_path):
    dense = DenseRetriever(RULINGS, fake_embed)
    dense.save(tmp_path)
    loaded = DenseRetriever.load(tmp_path, RULINGS, fake_embed)
    assert np.allclose(loaded.matrix, dense.matrix)
    assert [h.ruling.ruling_id for h in loaded.search("laptop computer", 5)] == [
        h.ruling.ruling_id for h in dense.search("laptop computer", 5)
    ]
    with pytest.raises(ValueError):
        DenseRetriever.load(tmp_path, RULINGS[:5], fake_embed)


def test_hybrid_beats_each_part_when_they_disagree():
    # gold "N003" is 2nd in both lists, first nowhere; fusion puts it first.
    a, b = stub(["N001", "N003", "N002"]), stub(["N004", "N003", "N005"])
    hybrid = HybridRetriever(a, b)
    assert hybrid.search("q", k=3)[0].ruling.ruling_id == "N003"


def test_hybrid_real_parts_and_rerank():
    q = "bluetooth earbuds"
    hybrid = HybridRetriever(BM25Retriever(RULINGS), DenseRetriever(RULINGS, fake_embed))
    assert hybrid.search(q, k=3)[0].ruling.ruling_id == "N000"
    reranked = HybridRetriever(
        stub(["N001", "N002"]), stub(["N001", "N002"]),
        rerank_fn=lambda query, hits: hits[::-1], rerank_top=2,
    )
    assert [h.ruling.ruling_id for h in reranked.search("q")] == ["N002", "N001"]


def test_recall_at_k_toy():
    r = stub(["N000", "N004"])  # codes 8518300000, 6109100012
    qs = [("a", "8518300099"), ("b", "6109100012"), ("c", "9999999999")]
    assert recall_at_k(r, qs, k=2, level=6) == pytest.approx(2 / 3)
    assert recall_at_k(r, qs, k=1, level=6) == pytest.approx(1 / 3)
    assert recall_at_k(r, qs, k=2, level=10) == pytest.approx(1 / 3)
