import math

import numpy as np

from hts_defer.handoff.hierarchy import HierarchicalGate
from hts_defer.schema import Candidate, Prediction


def pred(*pairs: tuple[str, float]) -> Prediction:
    return Prediction(candidates=[Candidate(hts10=c, prob=p) for c, p in pairs])


# Confident at 10 digits.
SURE10 = pred(("8518220000", 0.97), ("9999999999", 0.03))
# Split between two codes that share 8 digits: level 10 is unsure (0.5), level 8 is sure (1.0).
SURE8 = pred(("8518220010", 0.5), ("8518220090", 0.5))
# Split between two codes that share only 6 digits.
SURE6 = pred(("8518221000", 0.5), ("8518229000", 0.5))
# No level is sure: four different chapters.
UNSURE = pred(("0101000000", 0.25), ("0202000000", 0.25), ("0303000000", 0.25), ("0404000000", 0.25))


def test_backoff_picks_deepest_passing_level():
    # Fixed thresholds (no calibration): level 10 needs 0.9, level 8 needs 0.9, level 6 needs 0.9.
    gate = HierarchicalGate(levels=(10, 8, 6, 4))
    gate.tau = {10: 0.9, 8: 0.9, 6: 0.9, 4: 0.9}
    truths = ["8518220000", "8518220010", "8518221000", "0101000000"]
    level, correct = gate.assign([SURE10, SURE8, SURE6, UNSURE], truths)
    assert level.tolist() == [10, 8, 6, 0]
    # SURE8 files the 8-digit prefix 85182200, which matches the truth; SURE6 files 851822.
    assert correct.tolist() == [True, True, True, False]
    assert [gate.decide(p) for p in (SURE10, SURE8, SURE6, UNSURE)] == [10, 8, 6, 0]


def test_level_with_infinite_tau_never_files():
    gate = HierarchicalGate(levels=(10, 8, 6))
    gate.tau = {10: math.inf, 8: 0.9, 6: 0.9}
    level, _ = gate.assign([SURE10], ["8518220000"])
    assert level.tolist() == [8]  # 10 never passes, so the item backs off to 8


def test_calibration_is_sequential_and_meets_target():
    # 300 items sure at 8 digits (always right at 8, coin flip at 10) and 300 hopeless items.
    preds = [SURE8] * 300 + [UNSURE] * 300
    truths = ["8518220010" if i % 2 else "8518220090" for i in range(300)] + ["0101000000"] * 300
    gate = HierarchicalGate(alpha=0.05, delta=0.05, levels=(10, 8, 6, 4)).calibrate(preds, truths)
    assert gate.tau[10] == math.inf  # 50% right at 10 digits: never passes
    assert gate.tau[8] <= 1.0  # 100% right at 8 digits: passes
    assert gate.n_cal[10] == 600 and gate.n_cal[8] == 600
    assert gate.n_cal[6] == 300  # level 6 is calibrated only on what level 8 did not file
    level, correct = gate.assign(preds, truths)
    assert (level[:300] == 8).all() and (level[300:] == 0).all()
    assert np.all(correct[level > 0])
