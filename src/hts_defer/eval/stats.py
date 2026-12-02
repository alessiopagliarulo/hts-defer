"""Exact small-sample statistics: McNemar test and Clopper-Pearson intervals (numpy and math only)."""
from __future__ import annotations

import math
from collections.abc import Sequence

from hts_defer.handoff.risk_control import _binom_cdf, cp_upper


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Two-sided exact binomial test on the discordant pairs. b: A right, B wrong. c: A wrong, B right."""
    if len(correct_a) != len(correct_b):
        raise ValueError("systems must be scored on the same items")
    b = sum(1 for x, y in zip(correct_a, correct_b, strict=True) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b, strict=True) if y and not x)
    n = b + c
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return {"b": b, "c": c, "n": n, "p_value": min(1.0, 2 * tail)}


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Two-sided exact (lo, hi) interval for a proportion, k successes in n."""
    if n == 0:
        return 0.0, 1.0
    a = (1 - conf) / 2
    hi = cp_upper(k, n, a)
    lo = 0.0
    if k > 0:
        left, right = 0.0, 1.0
        for _ in range(60):  # P(X >= k | p) = 1 - cdf(k - 1) increases in p; find where it crosses a
            mid = (left + right) / 2
            left, right = (left, mid) if 1 - _binom_cdf(k - 1, n, mid) > a else (mid, right)
        lo = right
    return lo, hi
