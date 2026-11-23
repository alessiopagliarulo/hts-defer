"""Dense retrieval: cosine similarity over embeddings from an injected embed_fn."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from hts_defer.retrieval.bm25 import ruling_text
from hts_defer.schema import Hit, Ruling

EmbedFn = Callable[[list[str]], np.ndarray]


def sentence_transformer_embedder(model_name: str = "BAAI/bge-m3") -> EmbedFn:
    """Embedder backed by sentence-transformers (optional `embed` extra, imported lazily)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(texts, normalize_embeddings=True)


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12)


class DenseRetriever:
    def __init__(self, rulings: list[Ruling], embed_fn: EmbedFn, matrix: np.ndarray | None = None):
        self.rulings = rulings
        self.embed_fn = embed_fn
        if matrix is None:
            matrix = embed_fn([ruling_text(r) for r in rulings])
        self.matrix = _normalize(matrix)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self.matrix @ _normalize(self.embed_fn([query])[0])
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(ruling=self.rulings[i], score=float(scores[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "embeddings.npy", self.matrix)
        (d / "ids.json").write_text(json.dumps([r.ruling_id for r in self.rulings]))

    @classmethod
    def load(cls, directory: str | Path, rulings: list[Ruling], embed_fn: EmbedFn) -> DenseRetriever:
        d = Path(directory)
        if json.loads((d / "ids.json").read_text()) != [r.ruling_id for r in rulings]:
            raise ValueError("saved embeddings do not match these rulings")
        return cls(rulings, embed_fn, matrix=np.load(d / "embeddings.npy"))
