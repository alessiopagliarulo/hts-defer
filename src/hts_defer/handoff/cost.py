"""Expected cost per 1,000 items: wrong_filed * cost_wrong + deferred * cost_broker.

Cost parameters are plain inputs. COST_WRONG and COST_BROKER are the report's defaults; each
names its source or says it is an assumption, and carries a range for the sensitivity table.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from hts_defer.handoff.risk_control import confidence_and_correct
from hts_defer.schema import Prediction

# Cost of one broker classification. Sourced: a published rate card's price per extra HTS code.
COST_BROKER = {
    "value": 15.0,
    "range": (15.0, 38.81, 75.0),
    "basis": "Clearit's published fee per additional HTS classification",
    "sources": [
        {"value": 15.0, "url": "https://www.clearit.com/usa/pricing",
         "quote": "HTS classifications: $15.00 / additional classification"},
        {"value": 38.81, "url": "https://www.onetonline.org/link/localwages/13-1041.08",
         "quote": "Customs Brokers median wage $38.81/hr (O*NET, from BLS Compliance Officers data); "
                  "one hour per product is an assumption"},
        {"value": 75.0, "url": "https://suaidglobal.com/insights/customs-broker-fees-2026/",
         "quote": "classification $75-$200 per product (vendor table, no cited source)"},
    ],
}
# Expected cost of one wrong auto-filed code. No source gives this number: it is an ASSUMPTION,
# bounded by the statute's penalty structure, and the sensitivity table spans 25x around it.
COST_WRONG = {
    "value": 500.0,
    "range": (100.0, 500.0, 2500.0),
    "basis": "assumption, not a sourced figure",
    "sources": [
        {"value": None, "url": "https://www.law.cornell.edu/uscode/text/19/1592",
         "quote": "19 U.S.C. 1592(c) negligence: up to two times the lawful duties of which the United States "
                  "is or may be deprived, or 20 percent of the dutiable value if no duty was lost; gross "
                  "negligence four times / 40 percent; fraud up to the domestic value"},
        {"value": None, "url": "https://www.cbp.gov/newsroom/stats/trade",
         "quote": "FY2026: 112,262,124 entry summaries, $333,713,429,999 total duty, taxes and fees collected "
                  "(about $2,973 per entry summary, our division)"},
    ],
}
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
