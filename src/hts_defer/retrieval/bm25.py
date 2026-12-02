"""Lexical retrieval: BM25 over description + text."""
from __future__ import annotations

import re
from array import array
from collections import Counter

import numpy as np

from hts_defer.schema import Hit, Ruling


def tokenize(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def ruling_text(r: Ruling) -> str:
    return f"{r.description} {r.text}"


class BM25Retriever:
    """Okapi BM25 (k1=1.5, b=0.75, epsilon=0.25), scores equal to rank_bm25.BM25Okapi, but with
    an inverted index so a query only touches the documents that contain its terms."""

    def __init__(self, rulings: list[Ruling], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.rulings = rulings
        vocab: dict[str, int] = {}
        term, doc, freq = array("l"), array("l"), array("l")
        lens = np.zeros(len(rulings))
        for i, r in enumerate(rulings):
            toks = tokenize(ruling_text(r))
            lens[i] = len(toks)
            for w, c in Counter(toks).items():
                term.append(vocab.setdefault(w, len(vocab)))
                doc.append(i)
                freq.append(c)
        order = np.argsort(np.frombuffer(term, dtype=np.int64), kind="stable")
        term_s = np.frombuffer(term, dtype=np.int64)[order]
        self._doc = np.frombuffer(doc, dtype=np.int64)[order]
        tf = np.frombuffer(freq, dtype=np.int64)[order].astype(float)
        self._bounds = np.searchsorted(term_s, np.arange(len(vocab) + 1))
        n_docs = np.diff(self._bounds)
        idf = np.log(len(rulings) - n_docs + 0.5) - np.log(n_docs + 0.5)
        idf[idf < 0] = epsilon * idf.mean()  # rank_bm25 floors negative idf at eps * average idf
        avgdl = lens.sum() / len(rulings)
        norm = tf + k1 * (1 - b + b * lens[self._doc] / avgdl)
        self._weight = np.repeat(idf, n_docs) * (tf * (k1 + 1) / norm)
        self._vocab = vocab

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.rulings))
        for w in tokenize(query):  # repeated query terms count repeatedly, as in rank_bm25
            if (t := self._vocab.get(w)) is not None:
                lo, hi = self._bounds[t], self._bounds[t + 1]
                out[self._doc[lo:hi]] += self._weight[lo:hi]
        return out

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self.scores(query)
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(ruling=self.rulings[i], score=float(scores[i])) for i in top]
