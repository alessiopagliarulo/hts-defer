"""Turn results/raw/<arm>_<split>.jsonl into results/*.json, results/results.md and the README table.

Every input is optional: a missing arm, split or file is skipped. Output is deterministic (seeded bootstrap).
Temperature is fitted on cal_temp only, the hand-off gate on cal_gate only, everything reported on test.

Run: uv run python scripts/make_report.py [--raw-dir results/raw --results-dir results --readme README.md]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from hts_defer.eval.experiment import ARMS, ATLAS, RawPred, read_models, to_prediction
from hts_defer.eval.metrics import bootstrap_ci, correct_vector, paired_bootstrap_ci
from hts_defer.eval.report import summarize
from hts_defer.eval.stats import clopper_pearson, mcnemar_exact
from hts_defer.handoff.risk_control import RiskControlledGate, confidence_and_correct
from hts_defer.schema import LEVELS

START, END = "<!-- results:start -->", "<!-- results:end -->"
ALPHAS, GATE_LEVELS, DELTA = (0.10, 0.05, 0.01), (10, 6), 0.05
DUP_THRESHOLDS = ("0.5", "0.6", "0.8")
T_GRID = np.geomspace(0.05, 50.0, 120)
WORDING = "empirically checked under a time split (no formal bound)"


def clean(x):
    """NaN and inf become None so the JSON is valid."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, float | np.floating) and not math.isfinite(x):
        return None
    if isinstance(x, np.generic):
        return x.item()
    return x


def load(raw_dir: Path, arm: str, split: str) -> list[RawPred]:
    p = raw_dir / f"{arm}_{split}.jsonl"
    return read_models(RawPred, p) if p.exists() else []


def fit_temperature(raws: list[RawPred]) -> float:
    """Grid search minimizing NLL of the gold 10-digit code (probability floor 1e-6)."""
    if not raws:
        return 1.0
    rows = []
    for r in raws:
        codes = [c for c, _ in r.candidates]
        s = np.array([v for _, v in r.candidates], dtype=float)
        rows.append((s, codes.index(r.gold) if r.gold in codes else -1))
    nll = []
    for t in T_GRID:
        tot = 0.0
        for s, g in rows:
            if g < 0 or len(s) == 0:
                tot -= math.log(1e-6)
                continue
            x = s / t
            lse = x.max() + math.log(np.exp(x - x.max()).sum())
            tot -= math.log(max(math.exp(x[g] - lse), 1e-6))
        nll.append(tot)
    return float(T_GRID[int(np.argmin(nll))])


def acc_ci(ok: np.ndarray) -> dict:
    if len(ok) == 0:
        return {"n": 0, "acc": None, "lo": None, "hi": None}
    lo, hi = bootstrap_ci(ok)
    return {"n": len(ok), "acc": float(ok.mean()), "lo": lo, "hi": hi}


def dup_ids(dedupe: dict, thr: str) -> set[str] | None:
    """Test ids with a near-duplicate in train at a MinHash threshold (scripts/build_experiment.py layout)."""
    if not dedupe:
        return None
    return set(dedupe["test_near_duplicates_in_train"][thr]["ruling_ids"])  # KeyError = layout changed


def arm_result(arm: str, test: list[RawPred], temp: float, dedupe: dict) -> dict:
    preds = [to_prediction(r, temp) for r in test]
    gold = [r.gold for r in test]
    res = summarize(arm, gold, preds)
    ranked = [[c.hts10 for c in p.candidates] for p in preds]
    pad = np.array([r.gold_padded for r in test])
    ok10 = correct_vector(gold, ranked, 10)
    res["temperature"] = temp
    res["score_kind"] = test[0].score_kind
    res["acc10_unpadded_gold"] = acc_ci(ok10[~pad])
    res["acc10_padded_gold"] = acc_ci(ok10[pad])
    res["recall_ceiling"] = {
        str(lv): float(correct_vector(gold, ranked, lv, k=10**6).mean()) for lv in LEVELS
    }
    ids = np.array([r.ruling_id for r in test])
    for thr in DUP_THRESHOLDS:
        dups = dup_ids(dedupe, thr)
        if dups is None:
            continue
        keep = ~np.isin(ids, list(dups))
        res[f"no_near_dup_{thr}"] = {
            f"acc{lv}": acc_ci(correct_vector(gold, ranked, lv)[keep]) for lv in (10, 6)
        }
    res["atlas_reference"] = ATLAS
    return res


def handoff_rows(cal: list[RawPred], test: list[RawPred], temp: float) -> list[dict]:
    cal_p, test_p = [to_prediction(r, temp) for r in cal], [to_prediction(r, temp) for r in test]
    cal_gold, gold = [r.gold for r in cal], [r.gold for r in test]
    rows = []
    for level in GATE_LEVELS:
        conf, correct = confidence_and_correct(test_p, gold, level)
        for alpha in ALPHAS:
            gate = RiskControlledGate(alpha, DELTA, level).calibrate(cal_p, cal_gold)
            auto = conf >= gate.tau
            n_auto, k_err = int(auto.sum()), int((auto & ~correct).sum())
            lo, hi = clopper_pearson(k_err, n_auto) if n_auto else (None, None)
            rows.append({
                "level": level, "alpha": alpha, "promised_accuracy": 1 - alpha, "tau": gate.tau,
                "calibration_ucb": gate.ucb, "n_auto": n_auto,
                "auto_fraction": n_auto / len(test_p),
                "achieved_accuracy": 1 - k_err / n_auto if n_auto else None,
                "achieved_lo": 1 - hi if n_auto else None, "achieved_hi": 1 - lo if n_auto else None,
                "error_ci_below_alpha": bool(n_auto and hi < alpha),
                "wording": WORDING,
            })
    return rows


def paired(a_name: str, b_name: str, a: list[RawPred], b: list[RawPred], temps: dict, strict: bool) -> dict:
    ia, ib = {r.ruling_id: r for r in a}, {r.ruling_id: r for r in b}
    if strict:
        assert set(ia) == set(ib), f"{a_name} and {b_name} test files hold different rulings"
    ids = [i for i in ia if i in ib]
    out = {"a": a_name, "b": b_name, "n": len(ids), "only_a": len(ia) - len(ids), "only_b": len(ib) - len(ids)}
    gold = [ia[i].gold for i in ids]
    for level in (10, 6):
        ok = []
        for name, d in ((a_name, ia), (b_name, ib)):
            ranked = [[c.hts10 for c in to_prediction(d[i], temps[name]).candidates] for i in ids]
            ok.append(correct_vector(gold, ranked, level))
        diff, lo, hi = paired_bootstrap_ci(ok[0], ok[1])
        out[str(level)] = {
            "acc_a": float(ok[0].mean()), "acc_b": float(ok[1].mean()),
            "diff": diff, "diff_lo": lo, "diff_hi": hi, "mcnemar": mcnemar_exact(ok[0], ok[1]),
        }
    return out


def pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def pct_ci(d: dict | None) -> str:
    return "-" if not d or d.get("acc") is None else f"{pct(d['acc'])} [{pct(d['lo'])}, {pct(d['hi'])}]"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(r) + " |" for r in rows)])


def render(arms: dict, hand: dict, pair: list[dict], loads: list[dict]) -> str:
    parts = []
    if arms:
        rows = [[a, str(r["n"]), *[pct_ci(r["accuracy"][str(lv)]) for lv in LEVELS],
                 pct(r["recall_ceiling"]["10"]), f"{r['cost_per_1k_usd']:.2f}",
                 f"{r['latency_p50_ms']:.0f}"] for a, r in arms.items()]
        rows.append(["ATLAS (published, random split, not comparable)", "-", "-", "-", pct(ATLAS["6"]),
                     "-", pct(ATLAS["10"]), "-", "-", "-"])
        parts += ["### Accuracy on the time-split test set (95% bootstrap CIs)", "",
                  table(["System", "n", *[f"Acc@{lv}" for lv in LEVELS], "Recall ceiling @10",
                         "$/1k items", "p50 ms"], rows), ""]
        pad = [[a, pct_ci(r["acc10_unpadded_gold"]), str(r["acc10_unpadded_gold"]["n"]),
                pct_ci(r["acc10_padded_gold"]), str(r["acc10_padded_gold"]["n"])] for a, r in arms.items()]
        dup = [[a, *[pct_ci(r.get(f"no_near_dup_{t}", {}).get("acc10")) for t in DUP_THRESHOLDS]]
               for a, r in arms.items()]
        parts += ["### 10-digit accuracy on test items with no near-duplicate in train", "",
                  table(["System", *[f"MinHash < {t}" for t in DUP_THRESHOLDS]], dup), "",
                  ("Intervals treat rulings as independent; product families make them somewhat too "
                   "narrow. Paired p-values are not corrected for multiple comparisons."), ""]
        parts += ["### 10-digit accuracy by label type", "",
                  table(["System", "Unpadded gold", "n", "8-digit gold padded with 00", "n"], pad), ""]
    if hand:
        rows = []
        for a, hr in hand.items():
            for h in hr:
                ach = "-" if h["achieved_accuracy"] is None else (
                    f"{pct(h['achieved_accuracy'])} [{pct(h['achieved_lo'])}, {pct(h['achieved_hi'])}]")
                rows.append([a, str(h["level"]), pct(h["promised_accuracy"]), ach,
                             pct(h["auto_fraction"]), str(h["n_auto"]),
                             "yes" if h["error_ci_below_alpha"] else "no"])
        parts += ["### Hand-off: accuracy of auto-filed items", "",
                  (f"Gate calibrated on cal_gate, checked on test. Guarantee is {WORDING}. "
                  "Achieved accuracy has a two-sided 95% Clopper-Pearson interval."), "",
                  table(["System", "Level", "Target (1 - alpha)", "Achieved [95% CI]", "Auto-filed", "n auto",
                         "Error CI below alpha"], rows), ""]
    if pair:
        rows = [[f"{p['a']} vs {p['b']}", str(lv), str(p["n"]), pct(p[lv]["acc_a"]), pct(p[lv]["acc_b"]),
                 f"{p[lv]['diff'] * 100:+.1f} pts [{p[lv]['diff_lo'] * 100:+.1f}, {p[lv]['diff_hi'] * 100:+.1f}]",
                 f"{p[lv]['mcnemar']['b']}/{p[lv]['mcnemar']['c']}", f"{p[lv]['mcnemar']['p_value']:.4f}"]
                for p in pair for lv in ("10", "6")]
        parts += ["### Paired comparison (same test items)", "",
                  table(["Comparison", "Level", "n", "Acc A", "Acc B", "Diff [95% CI]", "b/c", "McNemar p"],
                        rows), ""]
    if loads:
        def num(ld: dict, k: str, fmt: str) -> str:
            return "-" if ld.get(k) is None else format(ld[k], fmt)

        rows = [[ld["name"], num(ld, "p50_ms", ".0f"), num(ld, "p95_ms", ".0f"), num(ld, "rps", ".2f"),
                 num(ld, "usd_per_1k_items", ".2f")] for ld in loads]
        parts += ["### Serving", "", table(["System", "p50 ms", "p95 ms", "req/s", "$/1k items"], rows), ""]
    return "\n".join(parts).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    a = ap.parse_args(argv)
    out = a.results_dir
    out.mkdir(parents=True, exist_ok=True)

    dedupe = {}
    if (out / "dedupe.json").exists():
        dedupe = json.loads((out / "dedupe.json").read_text())
        print("dedupe.json keys:", sorted(dedupe))
        print("near-dup counts:", {t: len(dup_ids(dedupe, t)) for t in DUP_THRESHOLDS})

    arms, temps, hand, tests = {}, {}, {}, {}
    for arm in ARMS:
        test = load(a.raw_dir, arm, "test")
        if not test:
            print("skip (no test file):", arm)
            continue
        tests[arm] = test
        cal_t = load(a.raw_dir, arm, "cal_temp")
        if test[0].score_kind == "loglik" and not cal_t:
            raise SystemExit(f"{arm}: loglik scores need a cal_temp file to fit the temperature")
        temps[arm] = fit_temperature(cal_t) if test[0].score_kind == "loglik" else 1.0
        if temps[arm] in (T_GRID[0], T_GRID[-1]):
            print(f"WARNING {arm}: temperature {temps[arm]} is at the grid edge")
        arms[arm] = arm_result(arm, test, temps[arm], dedupe)
        (out / f"{arm}.json").write_text(json.dumps(clean(arms[arm]), indent=2) + "\n")
        cal_g = load(a.raw_dir, arm, "cal_gate")
        if cal_g:
            hand[arm] = handoff_rows(cal_g, test, temps[arm])
    if hand:
        (out / "handoff.json").write_text(json.dumps(clean(hand), indent=2) + "\n")

    pair = []
    for x, y, strict in (("lora-rag", "lora-norag", True), ("lora-rag", "claude-rag", False),
                         ("lora-rag", "bm25-vote", False)):
        if x in tests and y in tests:
            pair.append(paired(x, y, tests[x], tests[y], temps, strict))
    if pair:
        (out / "paired.json").write_text(json.dumps(clean(pair), indent=2) + "\n")

    loads = []
    for p in sorted(out.glob("loadtest*.json")):
        d = json.loads(p.read_text())
        loads.append({**d, "name": d.get("name") or d.get("label") or p.stem})
    claude = arms.get("claude-rag")
    if loads and claude:
        loads.append({"name": "claude-rag (API)", "p50_ms": claude["latency_p50_ms"],
                      "p95_ms": claude["latency_p95_ms"], "usd_per_1k_items": claude["cost_per_1k_usd"]})

    md = render(arms, hand, pair, loads)
    (out / "results.md").write_text(md)
    if a.readme.exists():
        txt = a.readme.read_text()
        if START in txt and END in txt:
            head, rest = txt.split(START, 1)
            tail = rest.split(END, 1)[1]
            a.readme.write_text(f"{head}{START}\n\n{md}\n{END}{tail}")
        else:
            print("README has no results markers; left untouched")
    print(md)


if __name__ == "__main__":
    main()
