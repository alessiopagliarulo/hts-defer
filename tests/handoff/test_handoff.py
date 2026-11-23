import math

import numpy as np
import pytest
from handoff_sim import draw, make

from hts_defer.handoff import (
    HierarchicalConformal,
    RiskControlledGate,
    cost_curve,
    cost_sensitivity,
    cp_upper,
    empirical_coverage,
)
from hts_defer.handoff.risk_control import _binom_cdf
from hts_defer.schema import LEVELS, Candidate, Prediction

TRIALS = 200


def test_conformal_coverage_every_level():
    alpha, rng = 0.1, np.random.default_rng(1)
    cov = {L: [] for L in LEVELS}
    for _ in range(TRIALS):
        preds, truths = make(rng, 400)
        cal, test = (preds[:200], truths[:200]), (preds[200:], truths[200:])
        cf = HierarchicalConformal(alpha).calibrate(*cal)
        for L in LEVELS:
            cov[L].append(empirical_coverage(cf, *test, L))
    for L in LEVELS:
        assert np.mean(cov[L]) >= 1 - alpha - 0.01, (L, np.mean(cov[L]))


def test_conformal_tiny_calibration_returns_everything():
    rng = np.random.default_rng(2)
    preds, truths = make(rng, 5)
    cf = HierarchicalConformal(0.05).calibrate(preds, truths)  # needs n >= 19 for alpha = .05
    assert cf.q[10] == math.inf
    assert len(cf.predict_set(preds[0], 10)) == 4


def test_cp_upper_matches_known_values():
    assert cp_upper(0, 59, 0.05) == pytest.approx(1 - 0.05 ** (1 / 59), abs=1e-9)  # rule of 3 style
    assert cp_upper(5, 5, 0.05) == 1.0
    assert _binom_cdf(2, 10, 0.3) == pytest.approx(0.38278278639, abs=1e-9)


def test_gate_guarantee_calibrated():
    alpha, delta, rng = 0.05, 0.05, np.random.default_rng(3)
    ref_c, ref_ok = draw(np.random.default_rng(99), 2_000_000)  # population stand-in
    fails, n_active = 0, 0
    for _ in range(TRIALS):
        gate = RiskControlledGate(alpha, delta).calibrate(*make(rng, 1500))
        if math.isinf(gate.tau):
            continue
        n_active += 1
        acc = ref_c >= gate.tau
        fails += (1 - ref_ok[acc].mean()) > alpha
    assert n_active > TRIALS * 0.8  # not vacuous
    assert fails <= delta * TRIALS  # <= 10 of 200 allowed; in practice ~0 (CP is conservative)


def test_gate_guarantee_overconfident():
    alpha, delta, rng = 0.1, 0.05, np.random.default_rng(4)
    grid = np.arange(0.995, 0.3, -0.005)  # reaches higher than the default: this model is far off
    ref_c, ref_ok = draw(np.random.default_rng(98), 2_000_000, power=3.0)
    naive = ref_c >= 1 - alpha  # trusting the stated confidence breaks the promise...
    assert (1 - ref_ok[naive].mean()) > alpha
    fails, n_active = 0, 0
    for _ in range(TRIALS):
        gate = RiskControlledGate(alpha, delta, grid=grid).calibrate(*make(rng, 1500, power=3.0))
        if math.isinf(gate.tau):
            continue
        n_active += 1
        acc = ref_c >= gate.tau
        fails += (1 - ref_ok[acc].mean()) > alpha
    assert n_active > TRIALS * 0.8  # ...while the gate keeps it by raising tau
    assert fails <= delta * TRIALS


def test_gate_heldout_accuracy_and_decide():
    rng = np.random.default_rng(5)
    gate = RiskControlledGate(0.05, 0.05).calibrate(*make(rng, 1000))
    test_p, test_t = make(rng, 3000)
    ev = gate.evaluate(test_p, test_t)
    assert ev["n_auto"] > 0 and ev["auto_accuracy"] >= 0.95 - 0.01
    assert sum(gate.decide(p) == "auto" for p in test_p) == ev["n_auto"]
    assert ev["auto_fraction"] == pytest.approx(ev["n_auto"] / 3000)


def test_gate_all_defer_when_nothing_passes():
    rng = np.random.default_rng(6)
    preds, truths = make(rng, 1000, power=8.0)  # top-1 almost never right at any confidence
    gate = RiskControlledGate(0.01, 0.05).calibrate(preds, truths)
    assert math.isinf(gate.tau)
    assert all(gate.decide(p) == "defer" for p in preds[:50])
    ev = gate.evaluate(preds, truths)
    assert ev["n_auto"] == 0 and ev["auto_fraction"] == 0
    # too few items to certify alpha = 0.05 even with zero errors
    few = RiskControlledGate(0.05, 0.05).calibrate(*make(rng, 20))
    assert math.isinf(few.tau)


def test_gate_level_aggregation():
    p = Prediction(candidates=[Candidate(hts10="8518220000", prob=0.4),
                               Candidate(hts10="8518290000", prob=0.35),
                               Candidate(hts10="9503000000", prob=0.25)])
    g = RiskControlledGate(level=4)
    g.tau = 0.7
    assert g.decide(p) == "auto"  # 0.75 at heading 8518
    g.level = 10
    assert g.decide(p) == "defer"


def test_cost_minimum_where_expected():
    rng = np.random.default_rng(7)
    preds, truths = make(rng, 20000)
    # calibrated: file an item iff error prob * cost_wrong < cost_broker, i.e. conf > 1 - cb/cw
    curve, best = cost_curve(preds, truths, cost_wrong=100, cost_broker=20)
    assert best["tau"] == pytest.approx(0.8, abs=0.06)
    assert best["cost"] == min(r["cost"] for r in curve)
    grid = cost_sensitivity(preds, truths, [1e6, 100], [1, 20, 1000])
    assert grid[(1e6, 20)]["deferred"] == 1000  # wrong is ruinous: defer everything
    assert grid[(100, 1000)]["tau"] == 0.0  # broker dearer than any error: auto-file everything
    assert grid[(100, 1)]["tau"] > grid[(100, 20)]["tau"]  # cheaper brokers mean more deferral
