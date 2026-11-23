"""Train/val/test splits. Time split puts the newest rulings in test."""
from __future__ import annotations

import random
from datetime import date

from hts_defer.schema import Ruling


def random_split(
    rulings: list[Ruling], n_val: int, n_test: int, seed: int = 0
) -> tuple[list[Ruling], list[Ruling], list[Ruling]]:
    """Return (train, val, test) after a seeded shuffle."""
    if n_val < 0 or n_test < 0 or n_val + n_test >= len(rulings):
        raise ValueError("n_val + n_test must leave a non-empty train set")
    items = list(rulings)
    random.Random(seed).shuffle(items)
    return items[n_val + n_test :], items[:n_val], items[n_val : n_val + n_test]


def time_split(
    rulings: list[Ruling], cutoff: date | None = None, test_fraction: float | None = None
) -> tuple[list[Ruling], list[Ruling]]:
    """Return (train, test): test is everything on/after `cutoff`, or the newest `test_fraction`."""
    if (cutoff is None) == (test_fraction is None):
        raise ValueError("give exactly one of cutoff or test_fraction")
    undated = sum(r.ruling_date is None for r in rulings)
    if undated:
        raise ValueError(f"time_split needs dates, but {undated} of {len(rulings)} rulings have none")
    ordered = sorted(rulings, key=lambda r: (r.ruling_date, r.ruling_id))
    if cutoff is not None:
        train = [r for r in ordered if r.ruling_date < cutoff]
        return train, ordered[len(train) :]
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be in (0, 1)")
    n_test = round(len(ordered) * test_fraction)
    return ordered[: len(ordered) - n_test], ordered[len(ordered) - n_test :]
