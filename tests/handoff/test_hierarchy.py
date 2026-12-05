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


# 0.7 at 10 and 8 digits (fails both thresholds), 0.95 at 6 digits (passes).
MID10 = pred(("8518220000", 0.7), ("8518290000", 0.25), ("9999999999", 0.05))
# Only the heading (4 digits) is shared: 0.4 + 0.4 at 4 digits.
SURE4 = pred(("8518221000", 0.4), ("8518301000", 0.4), ("0101000000", 0.2))


def test_backoff_picks_deepest_passing_level():
    # A different threshold per level, so a bug that reads another level's threshold fails.
    gate = HierarchicalGate(levels=(10, 8, 6, 4))
    gate.tau = {10: 0.9, 8: 0.99, 6: 0.6, 4: 0.75}
    items = [SURE10, SURE8, SURE6, MID10, SURE4, UNSURE]
    truths = ["8518220000", "8518220010", "8518221000", "8518220000", "8518301000", "0101000000"]
    level, correct = gate.assign(items, truths)
    # SURE10: 0.97 >= 0.9 at 10. SURE8: 0.5 < 0.9 at 10, 1.0 >= 0.99 at 8. SURE6: fails 10 and 8, 1.0 at 6.
    # MID10: 0.7 < 0.9 at 10 and < 0.99 at 8, 0.95 >= 0.6 at 6. SURE4: 0.4 at 10/8/6, 0.8 >= 0.75 at 4.
    assert level.tolist() == [10, 8, 6, 6, 4, 0]
    # Correctness is judged at the filed level: SURE4 files heading 8518, which matches its truth.
    assert correct.tolist() == [True, True, True, True, True, False]
    assert [gate.decide(p) for p in items] == [10, 8, 6, 6, 4, 0]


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
