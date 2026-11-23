"""Hierarchical split conformal prediction sets over HTS prefixes.

For each level L in LEVELS the candidate probabilities are summed by L-digit prefix, the
nonconformity score of a calibration item is 1 - prob(true prefix), and the finite-sample
quantile q_L = the ceil((n+1)(1-alpha))-th smallest score is stored. The set at level L is every
prefix with 1 - prob <= q_L.

Guarantee: P(true prefix in set) >= 1 - alpha, marginally, if calibration and test items are
exchangeable. This is SET coverage. It does NOT bound the error rate of auto-filed items (see
risk_control.py for that).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

from hts_defer.schema import LEVELS, Prediction, prefix


def level_probs(pred: Prediction, level: int) -> dict[str, float]:
    """Candidate probabilities summed by `level`-digit prefix."""
    out: dict[str, float] = {}
    for c in pred.candidates:
        p = prefix(c.hts10, level)
        out[p] = out.get(p, 0.0) + c.prob
    return out


class HierarchicalConformal:
    def __init__(self, alpha: float = 0.1):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q: dict[int, float] = {}

    def calibrate(self, preds: Sequence[Prediction], truths: Sequence[str]) -> HierarchicalConformal:
        n = len(preds)
        if n == 0 or n != len(truths):
            raise ValueError("need equal-length, non-empty preds and truths")
        k = math.ceil(round((n + 1) * (1 - self.alpha), 9))
        for level in LEVELS:
            scores = sorted(
                1.0 - level_probs(p, level).get(prefix(t, level), 0.0)
                for p, t in zip(preds, truths, strict=True)
            )
            # k > n: too few calibration items for this alpha, so the honest set is "everything".
            self.q[level] = scores[k - 1] if k <= n else math.inf
        return self

    def predict_set(self, pred: Prediction, level: int) -> list[str]:
        if level not in self.q:
            raise ValueError("calibrate() first, with a level in LEVELS")
        probs = level_probs(pred, level)
        return [p for p, v in sorted(probs.items(), key=lambda kv: -kv[1]) if 1.0 - v <= self.q[level]]


def empirical_coverage(
    conformal: HierarchicalConformal, preds: Sequence[Prediction], truths: Sequence[str], level: int
) -> float:
    """Fraction of items whose true `level`-digit prefix is inside the predicted set."""
    hits = sum(prefix(t, level) in conformal.predict_set(p, level) for p, t in zip(preds, truths, strict=True))
    return hits / len(preds)
