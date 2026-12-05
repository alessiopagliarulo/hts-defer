"""The one evaluation protocol every reported number must come from.

Time-ordered four-way split: oldest -> train, then cal_temp (tunes the classifier's softmax
temperature), cal_gate (calibrates the hand-off gate; must be a DIFFERENT set from cal_temp or the
gate's calibration is invalid), newest -> test. Items in cal_temp, cal_gate and test that have a
near-duplicate in train are dropped, so no reported number rewards memorising a twin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from hts_defer.eval.dedupe import find_near_duplicates
from hts_defer.eval.splits import time_split
from hts_defer.schema import Ruling


@dataclass
class Protocol:
    train: list[Ruling]
    cal_temp: list[Ruling]
    cal_gate: list[Ruling]
    test: list[Ruling]
    report: dict = field(default_factory=dict)  # sizes before/after dedupe, per set


def make_protocol(
    rulings: list[Ruling],
    cal_temp_frac: float = 0.05,
    cal_gate_frac: float = 0.10,
    test_frac: float = 0.15,
    threshold: float = 0.8,
) -> Protocol:
    if min(cal_temp_frac, cal_gate_frac, test_frac) <= 0 or cal_temp_frac + cal_gate_frac + test_frac >= 1:
        raise ValueError("fractions must be positive and leave a non-empty train set")
    rest, test = time_split(rulings, test_fraction=test_frac)  # raises if any ruling is undated
    n = len(rulings)
    n_gate, n_temp = round(n * cal_gate_frac), round(n * cal_temp_frac)
    train, cal = rest[: len(rest) - n_gate - n_temp], rest[len(rest) - n_gate - n_temp :]
    cal_temp, cal_gate = cal[:n_temp], cal[n_temp:]
    sets, report = {"cal_temp": cal_temp, "cal_gate": cal_gate, "test": test}, {"train": len(train)}
    cleaned = {}
    for name, items in sets.items():
        dups = find_near_duplicates(train, items, threshold)
        cleaned[name] = [r for r in items if r.ruling_id not in dups]
        report[name] = {"before": len(items), "after": len(cleaned[name]), "dropped_dup": len(dups)}
    return Protocol(train, cleaned["cal_temp"], cleaned["cal_gate"], cleaned["test"], report)
