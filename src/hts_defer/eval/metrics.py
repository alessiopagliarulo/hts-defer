"""Accuracy at each HTS level, top-k, and seeded numpy bootstrap CIs.

`ranked` is one list of 10-digit codes per item, best first.
"""
from __future__ import annotations

import numpy as np

from hts_defer.schema import LEVELS, prefix


def correct_vector(gold: list[str], ranked: list[list[str]], level: int = 10, k: int = 1) -> np.ndarray:
    """Bool array: is the gold code's `level`-digit prefix among the top-k candidates' prefixes?"""
    return np.array(
        [prefix(g, level) in {prefix(c, level) for c in cands[:k]} for g, cands in zip(gold, ranked, strict=True)],
        dtype=bool,
    )


def accuracy_by_level(gold: list[str], ranked: list[list[str]]) -> dict[int, float]:
    return {lv: float(correct_vector(gold, ranked, lv).mean()) for lv in LEVELS}


def topk_accuracy(gold: list[str], ranked: list[list[str]], k: int, level: int = 10) -> float:
    return float(correct_vector(gold, ranked, level, k).mean())


def _boot_means(values: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    idx = np.random.default_rng(seed).integers(0, len(values), size=(n_boot, len(values)))
    return values[idx].mean(axis=1)


def bootstrap_ci(
    correct: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile bootstrap CI for an accuracy."""
    lo, hi = np.quantile(_boot_means(correct.astype(float), n_boot, seed), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_ci(
    correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(diff, lo, hi) for acc(A) - acc(B), resampling the same items for both systems."""
    if len(correct_a) != len(correct_b):
        raise ValueError("systems must be scored on the same items")
    d = correct_a.astype(float) - correct_b.astype(float)
    lo, hi = np.quantile(_boot_means(d, n_boot, seed), [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)
