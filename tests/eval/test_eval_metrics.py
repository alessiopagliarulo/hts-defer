import numpy as np
import pytest

from hts_defer.eval.metrics import (
    accuracy_by_level,
    bootstrap_ci,
    correct_vector,
    paired_bootstrap_ci,
    topk_accuracy,
)

GOLD = ["8518220000", "8518220000", "6109100012"]
RANKED = [
    ["8518220000", "1111111111"],  # right at all levels
    ["8518210000", "8518220000"],  # top-1 right to 6 digits only; top-2 exact
    ["6110100000"],  # chapter right only
]


def test_accuracy_by_level():
    acc = accuracy_by_level(GOLD, RANKED)
    assert acc[2] == 1.0 and acc[4] == pytest.approx(2 / 3)
    assert acc[6] == pytest.approx(1 / 3)  # 851821 != 851822, so item 2 fails at 6
    assert acc[10] == pytest.approx(1 / 3)


def test_topk():
    assert topk_accuracy(GOLD, RANKED, 1) == pytest.approx(1 / 3)
    assert topk_accuracy(GOLD, RANKED, 2) == pytest.approx(2 / 3)


def test_ci_contains_truth_in_simulation():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(100):
        lo, hi = bootstrap_ci(rng.random(300) < 0.7, n_boot=500, seed=1)
        hits += lo <= 0.7 <= hi
    assert hits >= 88  # nominal 95%, allow slack


def test_ci_deterministic():
    x = np.array([1, 0, 1, 1, 0] * 20, dtype=bool)
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)


def test_paired_ci_sign():
    rng = np.random.default_rng(1)
    base = rng.random(500)
    a, b = base < 0.8, base < 0.6  # A strictly better, paired on the same items
    d, lo, _ = paired_bootstrap_ci(a, b)
    assert d == pytest.approx(0.2, abs=0.05) and lo > 0
    d2, _, hi2 = paired_bootstrap_ci(b, a)
    assert d2 < 0 and hi2 < 0
    assert paired_bootstrap_ci(a, a)[1:] == (0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci(a, b[:10])


def test_correct_vector_levels():
    assert correct_vector(GOLD, RANKED, 6).tolist() == [True, False, False]
