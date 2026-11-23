"""Retrieval-vote classifier: each retrieved ruling votes for its code, weight = softmax(score / T)."""
from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Sequence

from hts_defer.schema import Candidate, Hit, Prediction


def vote_probs(hits: Sequence[Hit], temperature: float) -> dict[str, float]:
    if not hits:
        return {}
    top = max(h.score for h in hits)
    w = [math.exp((h.score - top) / temperature) for h in hits]
    z = sum(w)
    probs: dict[str, float] = defaultdict(float)
    for h, wi in zip(hits, w, strict=True):
        probs[h.ruling.hts10] += wi / z
    return dict(probs)


class VoteClassifier:
    def __init__(self, temperature: float = 5.0, max_candidates: int = 10):
        self.temperature, self.max_candidates = temperature, max_candidates

    def predict(self, description: str, hits: list[Hit]) -> Prediction:
        t0 = time.perf_counter()
        probs = vote_probs(hits, self.temperature)
        ranked = sorted(probs.items(), key=lambda kv: -kv[1])[: self.max_candidates]
        z = sum(p for _, p in ranked) or 1.0
        return Prediction(
            candidates=[Candidate(hts10=c, prob=p / z) for c, p in ranked],
            cited_ruling_ids=[h.ruling.ruling_id for h in hits],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


def fit_temperature(
    hit_lists: Sequence[Sequence[Hit]], truths: Sequence[str], grid: Sequence[float] = (0.5, 1, 2, 3, 5, 8, 12, 20, 40, 80, 160)
) -> float:
    """Pick T minimising mean negative log-likelihood of the gold 10-digit code (floor 1e-6). Use cal_temp only."""
    def nll(t: float) -> float:
        tot = 0.0
        for hits, y in zip(hit_lists, truths, strict=True):
            tot -= math.log(max(vote_probs(hits, t).get(y, 0.0), 1e-6))
        return tot / len(truths)

    return min(grid, key=nll)
