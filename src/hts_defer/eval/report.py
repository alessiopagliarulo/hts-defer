"""Per-system result dicts."""
from __future__ import annotations

import numpy as np

from hts_defer.eval.metrics import bootstrap_ci, correct_vector
from hts_defer.schema import LEVELS, Prediction


def summarize(
    name: str, gold: list[str], preds: list[Prediction], n_boot: int = 2000, seed: int = 0
) -> dict:
    """Result dict: {name, n, accuracy: {"2": {acc, lo, hi}, ...}, cost_per_1k_usd, latency_p50_ms, latency_p95_ms}."""
    ranked = [[c.hts10 for c in p.candidates] for p in preds]
    acc = {}
    for lv in LEVELS:
        ok = correct_vector(gold, ranked, lv)
        lo, hi = bootstrap_ci(ok, n_boot, seed)
        acc[str(lv)] = {"acc": float(ok.mean()), "lo": lo, "hi": hi}
    lat = np.array([p.latency_ms for p in preds])
    return {
        "name": name,
        "n": len(gold),
        "accuracy": acc,
        "cost_per_1k_usd": float(sum(p.cost_usd for p in preds) / len(preds) * 1000),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
    }

