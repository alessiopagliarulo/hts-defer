"""Hierarchical back-off: auto-file at the deepest HTS level whose gate passes, else defer.

For each item the gate tries level 10, then 8, then 6, then 4. At each level it auto-files the
level's top-1 prefix if that prefix's summed probability clears the level's threshold. An item
that clears no threshold goes to a broker.

Calibration is sequential: the level-10 gate is calibrated on all calibration items, the level-8
gate only on the items level 10 did not auto-file, and so on. So each level's threshold is set on
the same kind of items it will file at deployment, and each level aims at the same error target
alpha among the items it files. If every level's error rate is at most alpha, so is the union's.
Each level's bound is tested at confidence 1 - delta on its own, so all levels hold together only
with probability at least 1 - len(levels) * delta (no correction is applied).

The same caveat as `risk_control.py` applies: under a time split there is no formal bound, and the
per-level thresholds are chosen on residual sets that depend on deeper thresholds, so the result
is checked empirically on test, never claimed as a guarantee.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from hts_defer.handoff.risk_control import (
    DEFAULT_GRID,
    RiskControlledGate,
    confidence_and_correct,
    top1,
)
from hts_defer.schema import Prediction

BACKOFF_LEVELS: tuple[int, ...] = (10, 8, 6, 4)


class HierarchicalGate:
    def __init__(self, alpha: float = 0.05, delta: float = 0.05, levels: Sequence[int] = BACKOFF_LEVELS,
                 grid: Sequence[float] = DEFAULT_GRID):
        self.alpha, self.delta = alpha, delta
        self.levels = tuple(sorted(levels, reverse=True))  # deepest first
        self.grid = grid
        self.tau: dict[int, float] = {lv: math.inf for lv in self.levels}
        self.ucb: dict[int, float] = {lv: 1.0 for lv in self.levels}
        self.n_cal: dict[int, int] = {lv: 0 for lv in self.levels}

    def calibrate(self, preds: Sequence[Prediction], truths: Sequence[str]) -> HierarchicalGate:
        if len(preds) != len(truths):
            raise ValueError("preds and truths must have equal length")
        remaining = np.ones(len(preds), dtype=bool)
        for lv in self.levels:
            idx = np.flatnonzero(remaining)
            self.n_cal[lv] = len(idx)
            gate = RiskControlledGate(self.alpha, self.delta, lv, self.grid)
            gate.calibrate([preds[i] for i in idx], [truths[i] for i in idx])
            self.tau[lv], self.ucb[lv] = gate.tau, gate.ucb
            if len(idx):
                conf, _ = confidence_and_correct([preds[i] for i in idx], [truths[i] for i in idx], lv)
                remaining[idx[conf >= gate.tau]] = False
        return self

    def assign(self, preds: Sequence[Prediction], truths: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Per item: the level it is auto-filed at (0 = deferred) and whether that filing is correct."""
        level = np.zeros(len(preds), dtype=int)
        correct = np.zeros(len(preds), dtype=bool)
        for lv in self.levels:
            conf, ok = confidence_and_correct(preds, truths, lv)
            take = (level == 0) & (conf >= self.tau[lv])
            level[take], correct[take] = lv, ok[take]
        return level, correct

    def decide(self, pred: Prediction) -> int:
        """Level to auto-file this item at, or 0 to defer."""
        return next((lv for lv in self.levels if top1(pred, lv)[1] >= self.tau[lv]), 0)
