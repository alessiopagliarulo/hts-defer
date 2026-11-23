"""BM25 retrieval + vote baseline on the time-split protocol (mirror2). No API spend.

uv run python scripts/run_bm25.py --n-test 1500 --k 10
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hts_defer.data.loaders import read_jsonl
from hts_defer.eval.protocol import make_protocol
from hts_defer.eval.report import summarize
from hts_defer.eval.vote import VoteClassifier, fit_temperature
from hts_defer.handoff.risk_control import RiskControlledGate
from hts_defer.retrieval.bm25 import BM25Retriever


def sample(items, n, seed):
    if n <= 0 or n >= len(items):
        return items
    idx = np.random.default_rng(seed).choice(len(items), n, replace=False)
    return [items[i] for i in sorted(idx)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/rulings_mirror2.jsonl")
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--n-cal", type=int, default=1500)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/bm25")
    a = ap.parse_args()

    rulings = [r for r in read_jsonl(Path(a.data)) if r.ruling_date]
    proto = make_protocol(rulings)
    print("protocol:", json.dumps(proto.report))
    t0 = time.time()
    retr = BM25Retriever(proto.train)
    print(f"index built over {len(proto.train)} rulings in {time.time() - t0:.0f}s")

    def hits_for(items):
        return [retr.search(r.description, a.k) for r in items]

    temp_set, gate_set, test = (sample(proto.cal_temp, a.n_cal, 1), sample(proto.cal_gate, a.n_cal, 2),
                                sample(proto.test, a.n_test, 3))
    t0 = time.time()
    h_temp, h_gate, h_test = hits_for(temp_set), hits_for(gate_set), hits_for(test)
    print(f"retrieved {len(temp_set) + len(gate_set) + len(test)} queries in {time.time() - t0:.0f}s")

    T = fit_temperature(h_temp, [r.hts10 for r in temp_set])
    clf = VoteClassifier(T)
    pred = lambda items, hl: [clf.predict(r.description, h) for r, h in zip(items, hl, strict=True)]
    p_gate, p_test = pred(gate_set, h_gate), pred(test, h_test)
    gold = [r.hts10 for r in test]

    res = summarize("bm25-vote", gold, p_test)
    # candidate recall ceiling: gold among retrieved rulings' codes (any rank) at each level
    ceil = {lv: float(np.mean([any(h.ruling.hts10[:lv] == y[:lv] for h in hl) for hl, y in zip(h_test, gold, strict=True)]))
            for lv in (2, 4, 6, 8, 10)}
    res["candidate_recall_ceiling"] = {str(k): v for k, v in ceil.items()}
    res["temperature"] = T
    res["n_cal_gate"] = len(gate_set)
    res["protocol"] = proto.report
    gates = {}
    for level in (10, 6):
        for alpha in (0.05, 0.10, 0.20):
            g = RiskControlledGate(alpha=alpha, level=level).calibrate(p_gate, [r.hts10 for r in gate_set])
            gates[f"level{level}_alpha{alpha}"] = g.evaluate(p_test, gold)
    res["gates"] = gates
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bm25-vote.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("n", "accuracy", "candidate_recall_ceiling", "temperature")}, indent=1))
    print(json.dumps(gates, indent=1))


if __name__ == "__main__":
    main()
