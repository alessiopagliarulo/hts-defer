"""Selective classification with risk control: the accuracy target the product needs.

Guarantee: with probability >= 1 - delta over the draw of the calibration set, the error rate
among items the gate AUTO-FILES is <= alpha, i.e. auto-filed accuracy >= 1 - alpha.

How: confidence = top-1 probability at `level` (probabilities summed by prefix). Thresholds come
from a fixed, pre-specified grid, scanned from high confidence to low. A threshold "passes" if the
one-sided Clopper-Pearson upper confidence bound (level 1 - delta) on the error rate among
calibration items with confidence >= tau is <= alpha. The scan stops at the first failure
(fixed-sequence testing), so no multiple-testing correction is needed. tau is the last passing
threshold; if none passes, everything is deferred.

Assumption: calibration and deployment items are exchangeable (i.i.d.). Limitation: a time split
(calibrate on old rulings, deploy on new ones) breaks this, so under a time split there is NO
formal bound: call it "empirically checked under shift" and report the test-side error among
auto-filed items with its own Clopper-Pearson interval against alpha. Near-duplicate product
families also shrink the effective sample size below the n used in the bound. This is NOT the same as split-conformal set coverage, which does not bound the error
rate among singleton/auto-filed items.

Practical note: the first (highest) grid point must hold enough calibration items to pass on its
own (e.g. 0 errors in 59 items is needed for alpha = delta = 0.05), else the gate defers all.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from hts_defer.schema import Prediction, prefix

DEFAULT_GRID = tuple(np.round(np.arange(0.95, 0.299, -0.01), 4))


def level_probs(pred: Prediction, level: int) -> dict[str, float]:
    """Candidate probabilities summed by `level`-digit prefix."""
    out: dict[str, float] = {}
    for c in pred.candidates:
        p = prefix(c.hts10, level)
        out[p] = out.get(p, 0.0) + c.prob
    return out


def _binom_cdf(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) <= k) via log-gamma."""
    if k >= n:
        return 1.0
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    i = np.arange(k + 1)
    lg = np.vectorize(math.lgamma)
    logpmf = (
        math.lgamma(n + 1) - lg(i + 1) - lg(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
    )
    m = logpmf.max()
    return min(1.0, float(np.exp(m) * np.exp(logpmf - m).sum()))


def cp_upper(k: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper bound (confidence 1 - delta) on an error rate, k errors in n."""
    if n == 0 or k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):  # CDF is decreasing in p; find where it crosses delta
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _binom_cdf(k, n, mid) > delta else (lo, mid)
    return hi


def top1(pred: Prediction, level: int) -> tuple[str, float]:
    """Most probable prefix at `level` and its summed probability (("", 0.0) if no candidates)."""
    probs = level_probs(pred, level)
    if not probs:
        return "", 0.0
    best = max(probs, key=probs.__getitem__)
    return best, probs[best]


def confidence_and_correct(
    preds: Sequence[Prediction], truths: Sequence[str], level: int
) -> tuple[np.ndarray, np.ndarray]:
    tops = [top1(p, level) for p in preds]
    conf = np.array([c for _, c in tops])
    correct = np.array([t == prefix(y, level) for (t, _), y in zip(tops, truths, strict=True)], dtype=bool)
    return conf, correct


class RiskControlledGate:
    def __init__(self, alpha: float = 0.05, delta: float = 0.05, level: int = 10,
                 grid: Sequence[float] = DEFAULT_GRID):
        if not (0 < alpha < 1 and 0 < delta < 1):
            raise ValueError("alpha and delta must be in (0, 1)")
        self.alpha, self.delta, self.level = alpha, delta, level
        self.grid = sorted(grid, reverse=True)  # fixed order, chosen before seeing data
        self.tau = math.inf  # inf = defer everything
        self.ucb = 1.0  # CP upper bound on error among calibration items accepted at tau

    def calibrate(self, preds: Sequence[Prediction], truths: Sequence[str]) -> RiskControlledGate:
        conf, correct = confidence_and_correct(preds, truths, self.level)
        self.tau, self.ucb = math.inf, 1.0
        for tau in self.grid:
            acc = conf >= tau
            n, k = int(acc.sum()), int((acc & ~correct).sum())
            # UCB(k, n) <= alpha  <=>  P(Bin(n, alpha) <= k) <= delta (exact, one CDF call)
            if n == 0 or _binom_cdf(k, n, self.alpha) > self.delta:
                break
            self.tau = tau
            self.ucb = cp_upper(k, n, self.delta)
        return self

    def decide(self, pred: Prediction) -> str:
        return "auto" if top1(pred, self.level)[1] >= self.tau else "defer"

    def evaluate(self, preds: Sequence[Prediction], truths: Sequence[str]) -> dict:
        conf, correct = confidence_and_correct(preds, truths, self.level)
        auto = conf >= self.tau
        n_auto = int(auto.sum())
        return {
            "auto_fraction": n_auto / len(preds) if len(preds) else 0.0,
            "auto_accuracy": float(correct[auto].mean()) if n_auto else float("nan"),
            "n_auto": n_auto,
        }
