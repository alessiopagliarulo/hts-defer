"""Train/test time split: the newest rulings go in test."""
from __future__ import annotations

from datetime import date

from hts_defer.schema import Ruling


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
