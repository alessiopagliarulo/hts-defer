"""Deterministic stand-ins so the demo and tests run with no model, index or network."""
from __future__ import annotations

import re

from hts_defer.schema import Candidate, Hit, Prediction, Ruling

RULINGS = [
    Ruling(ruling_id="NY-STUB-1", description="wireless bluetooth earbuds with charging case",
           hts10="8518300090"),
    Ruling(ruling_id="NY-STUB-2", description="mens cotton knit t-shirt short sleeve crew neck",
           hts10="6109100012"),
    Ruling(ruling_id="NY-STUB-3", description="stainless steel vacuum insulated water bottle",
           hts10="7323930090"),
    Ruling(ruling_id="NY-STUB-4", description="lithium ion rechargeable battery pack power bank",
           hts10="8507600020"),
    Ruling(ruling_id="NY-STUB-5", description="ceramic coffee mug with handle dishwasher safe",
           hts10="6912004800"),
]


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


class StubRetriever:
    def __init__(self, rulings: list[Ruling] = RULINGS):
        self.rulings = rulings

    def search(self, query: str, k: int = 10) -> list[Hit]:
        q = _tokens(query)
        hits = [Hit(ruling=r, score=len(q & _tokens(r.description)) / (len(_tokens(r.description)))
                    ) for r in self.rulings]
        # stable sort keeps ties in built-in order, so results are deterministic
        return sorted(hits, key=lambda h: -h.score)[:k]


class StubClassifier:
    def predict(self, description: str, hits: list[Hit]) -> Prediction:
        # Squared overlap plus a small floor: strong match -> peaked probs, no match -> flat probs.
        w = {}
        for h in hits:
            w[h.ruling.hts10] = w.get(h.ruling.hts10, 0.0) + h.score**2 + 0.02
        total = sum(w.values())
        cands = sorted((Candidate(hts10=c, prob=v / total) for c, v in w.items()),
                       key=lambda c: -c.prob)
        return Prediction(candidates=cands, cited_ruling_ids=[h.ruling.ruling_id for h in hits[:3]])


def threshold_decide(prediction: Prediction, threshold: float = 0.7) -> str:
    return "auto" if prediction.candidates[0].prob >= threshold else "defer"
