"""Per-system result dicts, a markdown table, and results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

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


def markdown_table(results: list[dict]) -> str:
    head = ["System", "n", *[f"Acc@{lv}" for lv in LEVELS], "$/1k items", "p50 ms", "p95 ms"]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in results:
        accs = [
            f"{a['acc']:.1%} [{a['lo']:.1%}, {a['hi']:.1%}]"
            for a in (r["accuracy"][str(lv)] for lv in LEVELS)
        ]
        cells = [r["name"], str(r["n"]), *accs, f"{r['cost_per_1k_usd']:.2f}",
                 f"{r['latency_p50_ms']:.0f}", f"{r['latency_p95_ms']:.0f}"]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write_results(results: list[dict], out_dir: str | Path = "results") -> str:
    """Write one <name>.json per system plus results.md; return the markdown table."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for r in results:
        (out / f"{r['name']}.json").write_text(json.dumps(r, indent=2))
    table = markdown_table(results)
    (out / "results.md").write_text(table + "\n")
    return table
