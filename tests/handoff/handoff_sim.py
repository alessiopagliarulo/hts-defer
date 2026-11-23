"""Synthetic classifier with known calibration. Top-1 prob c ~ Beta; the top candidate is right
with probability c**power (power=1: calibrated; power>1: overconfident)."""
import numpy as np

from hts_defer.schema import Candidate, Prediction

A, B = 8.0, 1.0
_POOL = [f"{c:02d}{a}{b}{d}{e}{f}"[:10].ljust(10, "0")
         for c, a, b, d, e, f in np.random.default_rng(0).integers(0, 4, size=(60, 6)) + [10, 0, 0, 0, 0, 0]]


def draw(rng, n, power=1.0):
    """Return (conf, correct) arrays: reference draws without building Predictions."""
    c = rng.beta(A, B, n)
    return c, rng.random(n) < c**power


def make(rng, n, power=1.0):
    """Return (preds, truths) with 4 candidates per item; candidate 0 is the top-1."""
    c, correct = draw(rng, n, power)
    rest = (1 - c)[:, None] * rng.dirichlet([1, 1, 1], n)
    idx = np.argsort(rng.random((n, len(_POOL))), axis=1)[:, :4]
    probs = np.column_stack([c, rest])
    true_pos = np.where(correct, 0, rng.integers(1, 4, n))
    preds, truths = [], []
    for i in range(n):
        order = np.argsort(-probs[i])
        cands = [Candidate.model_construct(hts10=_POOL[idx[i, j]], prob=float(probs[i, j])) for j in order]
        preds.append(Prediction.model_construct(candidates=cands, cited_ruling_ids=[], cost_usd=0.0,
                                                latency_ms=0.0))
        truths.append(_POOL[idx[i, true_pos[i]]])
    return preds, truths
