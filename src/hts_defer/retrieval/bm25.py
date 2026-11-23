"""Lexical retrieval: BM25 over description + text."""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from hts_defer.schema import Hit, Ruling


def tokenize(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def ruling_text(r: Ruling) -> str:
    return f"{r.description} {r.text}"


class BM25Retriever:
    def __init__(self, rulings: list[Ruling]):
        self.rulings = rulings
        self._bm25 = BM25Okapi([tokenize(ruling_text(r)) for r in rulings])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self._bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(ruling=self.rulings[i], score=float(scores[i])) for i in top]
