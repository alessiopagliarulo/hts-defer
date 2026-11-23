"""Expected cost per 1,000 items: wrong_filed * cost_wrong + deferred * cost_broker.

Cost parameters are plain inputs. The ILLUSTRATIVE_* constants are made-up examples, not real
duty or broker figures.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from hts_defer.handoff.risk_control import confidence_and_correct
from hts_defer.schema import Prediction

ILLUSTRATIVE_COST_WRONG = 500.0  # ILLUSTRATIVE: cost of one mis-filed item
ILLUSTRATIVE_COST_BROKER = 8.0  # ILLUSTRATIVE: cost of one broker review
DEFAULT_TAUS = (*np.linspace(0.0, 1.0, 101), math.inf)  # inf = defer everything


def _curve(conf, correct, cost_wrong, cost_broker, taus) -> list[dict]:
    n = len(conf)
    curve = []
    for tau in taus:
        auto = conf >= tau
        wrong, deferred = 1000 * float((auto & ~correct).sum()) / n, 1000 * float((~auto).sum()) / n
        curve.append({"tau": float(tau), "wrong_filed": wrong, "deferred": deferred,
                      "cost": wrong * cost_wrong + deferred * cost_broker})
    return curve


def cost_curve(preds: Sequence[Prediction], truths: Sequence[str], cost_wrong: float,
               cost_broker: float, level: int = 10, taus: Sequence[float] = DEFAULT_TAUS
               ) -> tuple[list[dict], dict]:
    """Return (curve over tau, the minimum-cost point). Ties go to the lowest tau (more automation)."""
    conf, correct = confidence_and_correct(preds, truths, level)
    curve = _curve(conf, correct, cost_wrong, cost_broker, taus)
    return curve, min(curve, key=lambda r: r["cost"])


def cost_sensitivity(preds: Sequence[Prediction], truths: Sequence[str], wrong_costs: Sequence[float],
                     broker_costs: Sequence[float], level: int = 10,
                     taus: Sequence[float] = DEFAULT_TAUS) -> dict[tuple[float, float], dict]:
    """Minimum-cost point for each (cost_wrong, cost_broker) pair."""
    conf, correct = confidence_and_correct(preds, truths, level)
    return {
        (cw, cb): min(_curve(conf, correct, cw, cb, taus), key=lambda r: r["cost"])
        for cw in wrong_costs for cb in broker_costs
    }
