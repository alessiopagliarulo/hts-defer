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
from hts_defer.handoff.cost import COST_BROKER, COST_WRONG, cost_curve, cost_sensitivity
from hts_defer.handoff.hierarchy import BACKOFF_LEVELS, HierarchicalGate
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


def acc_cp(ok: np.ndarray) -> dict:
    """Accuracy with an exact Clopper-Pearson interval: honest for small cells and 0/n or n/n."""
    if len(ok) == 0:
        return {"n": 0, "acc": None, "lo": None, "hi": None, "method": "clopper-pearson"}
    lo, hi = clopper_pearson(int(ok.sum()), len(ok))
    return {"n": len(ok), "acc": float(ok.mean()), "lo": lo, "hi": hi, "method": "clopper-pearson"}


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


def arm_result(arm: str, test: list[RawPred], temp: float, dedupe: dict, validity: dict | None = None) -> dict:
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
    covered = set().union(*(v["ruling_ids"] for v in validity["categories"].values())) if validity else set()
    if validity and not set(ids) <= covered:
        print(f"WARNING {arm}: {len(set(ids) - covered)} test ids missing from gold_validity.json; "
              "skipping the gold-validity section (rerun scripts/gold_validity.py)")
    elif validity:
        res["by_gold_validity"] = {
            cat: {"label": v["label"], **{f"acc{lv}": acc_cp(correct_vector(gold, ranked, lv)[np.isin(
                ids, v["ruling_ids"])]) for lv in (10, 8)}} for cat, v in validity["categories"].items()}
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
                "mode": "single", "level": level, "alpha": alpha, "promised_accuracy": 1 - alpha, "tau": gate.tau,
                "calibration_ucb": gate.ucb, "n_auto": n_auto,
                "auto_fraction": n_auto / len(test_p),
                "achieved_accuracy": 1 - k_err / n_auto if n_auto else None,
                "achieved_lo": 1 - hi if n_auto else None, "achieved_hi": 1 - lo if n_auto else None,
                "error_ci_below_alpha": bool(n_auto and hi < alpha),
                "wording": WORDING,
            })
    for alpha in ALPHAS:
        rows.append(hierarchical_row(cal_p, cal_gold, test_p, gold, alpha))
    return rows


def hierarchical_row(cal_p, cal_gold, test_p, gold, alpha: float) -> dict:
    """Back-off 10 > 8 > 6 > 4: auto-file at the deepest level whose gate passes, else defer."""
    gate = HierarchicalGate(alpha, DELTA, BACKOFF_LEVELS).calibrate(cal_p, cal_gold)
    level, correct = gate.assign(test_p, gold)
    n = len(test_p)

    def achieved(mask: np.ndarray) -> dict:
        n_auto, k_err = int(mask.sum()), int((mask & ~correct).sum())
        lo, hi = clopper_pearson(k_err, n_auto) if n_auto else (None, None)
        return {"n_auto": n_auto, "auto_fraction": n_auto / n if n else None,
                "achieved_accuracy": 1 - k_err / n_auto if n_auto else None,
                "achieved_lo": 1 - hi if n_auto else None, "achieved_hi": 1 - lo if n_auto else None,
                "error_ci_below_alpha": bool(n_auto and hi < alpha)}

    per_level = {str(lv): {"tau": gate.tau[lv], "calibration_ucb": gate.ucb[lv], "n_cal": gate.n_cal[lv],
                           **achieved(level == lv)} for lv in gate.levels}
    return {"mode": "hierarchical", "level": ">".join(map(str, gate.levels)), "alpha": alpha,
            "promised_accuracy": 1 - alpha, **achieved(level > 0), "per_level": per_level,
            "deferred_fraction": float((level == 0).mean()) if n else None,
            "accuracy_meaning": "an item filed at level L counts as correct if its L-digit prefix is right",
            "wording": WORDING}


def cost_report(cal: list[RawPred], test: list[RawPred], temp: float) -> dict:
    """Expected cost per 1,000 test items for each hand-off option; the cheapest is marked.

    A wrong 10-digit auto-filing costs COST_WRONG, a deferred item costs COST_BROKER (one broker
    review). An item the hierarchical gate files at fewer than 10 digits still needs a broker to
    finish the code, so it is charged COST_BROKER (the broker time it saves is not credited), plus
    COST_WRONG if the filed prefix is wrong.
    Thresholds are chosen on cal_gate; costs are measured on test.
    """
    cal_p, test_p = [to_prediction(r, temp) for r in cal], [to_prediction(r, temp) for r in test]
    cal_gold, gold = [r.gold for r in cal], [r.gold for r in test]
    cw, cb, n = COST_WRONG["value"], COST_BROKER["value"], len(test_p)

    def at_tau(tau: float, cw: float = cw, cb: float = cb) -> dict:
        return cost_curve(test_p, gold, cw, cb, level=10, taus=[tau])[1]

    opts = [{"option": "defer everything", **at_tau(math.inf)}]
    for alpha in ALPHAS:
        gate = RiskControlledGate(alpha, DELTA, 10).calibrate(cal_p, cal_gold)
        opts.append({"option": f"10-digit gate, target {pct(1 - alpha)}", "alpha": alpha, **at_tau(gate.tau)})
    for alpha in ALPHAS:
        level, correct = HierarchicalGate(alpha, DELTA, BACKOFF_LEVELS).calibrate(cal_p, cal_gold).assign(
            test_p, gold)
        wrong = 1000 * float(((level > 0) & ~correct).sum()) / n  # a wrong prefix is a wrong filing
        broker = 1000 * float((level != 10).sum()) / n  # deferred, or a partial code a broker must finish
        opts.append({"option": f"hierarchical 10>8>6>4, target {pct(1 - alpha)}", "alpha": alpha,
                     "tau": None, "wrong_filed": wrong, "deferred": broker, "cost": wrong * cw + broker * cb})
    best_tau = cost_curve(cal_p, cal_gold, cw, cb, level=10)[1]["tau"]
    opts.append({"option": "cost-optimal 10-digit threshold (picked on cal_gate)", **at_tau(best_tau)})
    cheapest = min(range(len(opts)), key=lambda i: opts[i]["cost"])
    for i, o in enumerate(opts):
        o["cheapest"] = i == cheapest
        o["defers_all"] = o["deferred"] == 1000

    sens = []
    wrongs, brokers = COST_WRONG["range"], COST_BROKER["range"]
    conf, correct = confidence_and_correct(test_p, gold, 10)
    for (w, b), pt in cost_sensitivity(cal_p, cal_gold, wrongs, brokers, level=10).items():
        t = at_tau(pt["tau"], w, b)
        auto = conf >= pt["tau"]
        # per-item saving vs defer-everything; a saving counts only if its 95% bootstrap CI excludes zero
        diff = 1000 * (np.where(auto, np.where(correct, 0.0, w), b) - b)
        lo, hi = bootstrap_ci(diff)
        sens.append({"cost_wrong": w, "cost_broker": b, "tau": pt["tau"], "auto_fraction":
                     1 - t["deferred"] / 1000, "cost": t["cost"], "defer_all_cost": 1000 * b,
                     "diff_vs_defer_all": float(diff.mean()), "diff_lo": lo, "diff_hi": hi,
                     "auto_filing_saves": bool(hi < 0)})
    return {"n_test": n, "cost_wrong": COST_WRONG, "cost_broker": COST_BROKER, "options": opts,
            "sensitivity": sens}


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


def usd(x: float) -> str:
    """Signed dollars: -$3,438, +$0."""
    return f"{'-' if x < 0 else '+'}${abs(x):,.0f}"


def pct_ci(d: dict | None) -> str:
    return "-" if not d or d.get("acc") is None else f"{pct(d['acc'])} [{pct(d['lo'])}, {pct(d['hi'])}]"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                      *("| " + " | ".join(r) + " |" for r in rows)])


def render(arms: dict, hand: dict, pair: list[dict], loads: list[dict], cost: dict | None = None) -> str:
    parts = []
    if arms:
        rows = [[a, str(r["n"]), *[pct_ci(r["accuracy"][str(lv)]) for lv in LEVELS],
                 pct(r["recall_ceiling"]["10"]), f"{r['cost_per_1k_usd']:.2f}",
                 f"{r['latency_p50_ms']:.0f}"] for a, r in arms.items()]
        rows.append(["ATLAS (published, random split, not comparable)", "-", "-", "-", pct(ATLAS["6"]),
                     "-", pct(ATLAS["10"]), "-", "-", "-"])
        parts += ["### Accuracy on the time-split test set (95% bootstrap CIs)", "",
                  table(["System", "n", *[f"Acc@{lv}" for lv in LEVELS], "Recall ceiling @10",
                         "$/1k items", "p50 ms"], rows), "",
                  ("Acc@k: the top-ranked code is right on its first k digits. Recall ceiling @10: the gold code is "
                   "among the candidates at all. $/1k items and p50 ms: inference cost and median latency."), ""]
        pad = [[a, pct_ci(r["acc10_unpadded_gold"]), str(r["acc10_unpadded_gold"]["n"]),
                pct_ci(r["acc10_padded_gold"]), str(r["acc10_padded_gold"]["n"])] for a, r in arms.items()]
        def dup_cell(r: dict, t: str) -> str:
            d = r.get(f"no_near_dup_{t}", {}).get("acc10")
            return f"{pct_ci(d)}, n={d['n']}" if d else "-"

        dup = [[a, *[dup_cell(r, t) for t in DUP_THRESHOLDS]] for a, r in arms.items()]
        parts += ["### 10-digit accuracy on test items with no near-duplicate in train", "",
                  table(["System", *[f"MinHash < {t}" for t in DUP_THRESHOLDS]], dup), "",
                  ("A column equal to the full test set means no test item had a near-duplicate at that "
                   "threshold. Intervals treat rulings as independent; product families make them somewhat too "
                   "narrow. Paired p-values are not corrected for multiple comparisons."), ""]
        parts += ["### 10-digit accuracy by label type", "",
                  table(["System", "Unpadded gold", "n", "8-digit gold padded with 00", "n"], pad), ""]
        val = [[a, v["label"], str(v["acc10"]["n"]), pct_ci(v["acc10"]), pct_ci(v["acc8"])]
               for a, r in arms.items() for v in r.get("by_gold_validity", {}).values()]
        if val:
            parts += ["### Accuracy by whether the gold code is in the current schedule", "",
                      ("Gold codes are checked against the current USITC schedule (scripts/gold_validity.py). "
                       "A retired gold code can still be the right answer for its ruling date: the code may have been "
                       "renumbered after the ruling, so a miss here may be label drift rather than a model error. "
                       "Intervals are exact two-sided 95% Clopper-Pearson, since several cells are small or 0/n."),
                      "", table(["System", "Gold code", "n", "Acc@10", "Acc@8"], val), ""]
    if hand:
        rows = []
        for a, hr in hand.items():
            for h in (h for h in hr if h["mode"] == "single"):
                ach = "-" if h["achieved_accuracy"] is None else (
                    f"{pct(h['achieved_accuracy'])} [{pct(h['achieved_lo'])}, {pct(h['achieved_hi'])}]")
                rows.append([a, str(h["level"]), pct(h["promised_accuracy"]), ach,
                             pct(h["auto_fraction"]), str(h["n_auto"]),
                             "n/a" if not h["n_auto"] else ("yes" if h["error_ci_below_alpha"] else "no")])
        parts += ["### Hand-off: accuracy of auto-filed items", "",
                  (f"Gate calibrated on cal_gate, checked on test. The accuracy target is {WORDING}. "
                  "Achieved accuracy has a two-sided 95% Clopper-Pearson interval."), "",
                  table(["System", "Level", "Target (1 - alpha)", "Achieved [95% CI]", "Auto-filed", "n auto",
                         "Test error under target? (upper end of two-sided 95% CP)"], rows), ""]
        rows = []
        for a, hr in hand.items():
            for h in (h for h in hr if h["mode"] == "hierarchical"):
                share = ", ".join(f"{lv}: {pct(d['auto_fraction'])}" for lv, d in h["per_level"].items())
                lv_acc = ", ".join(f"{lv}: {pct(d['achieved_accuracy'])}" for lv, d in h["per_level"].items())
                ach = "-" if h["achieved_accuracy"] is None else (
                    f"{pct(h['achieved_accuracy'])} [{pct(h['achieved_lo'])}, {pct(h['achieved_hi'])}]")
                rows.append([a, pct(h["promised_accuracy"]), ach, pct(h["auto_fraction"]), share, lv_acc,
                             pct(h["deferred_fraction"])])
        parts += ["### Hierarchical hand-off: back off 10 > 8 > 6 > 4 digits", "",
                  ("Each item is auto-filed at the deepest level whose gate passes; otherwise it goes to a "
                   "broker. Each level's gate is calibrated on cal_gate items that deeper levels did not file. "
                   "An item filed at L digits counts as correct when its L-digit prefix is right, so the blended accuracy mixes "
                   "granularities. Each level is tested at delta = 0.05 on its own: all four hold together with "
                   "probability at least 0.80 (no correction)."), "",
                  table(["System", "Target", "Achieved [95% CI]", "Auto-filed", "Auto-filed by level",
                         "Accuracy by level", "Deferred"], rows), ""]
    if cost:
        for a, c in cost.items():
            w, b = c["cost_wrong"], c["cost_broker"]
            ties = sum(o["cost"] == min(x["cost"] for x in c["options"]) for o in c["options"]) - 1
            mark = f" (cheapest, tied with {ties} other{'s' * (ties > 1)})" if ties else " (cheapest)"
            rows = [[o["option"] + (mark if o["cheapest"] else ""), f"{o['wrong_filed']:.1f}",
                     f"{o['deferred']:.1f}", f"${o['cost']:,.0f}"] for o in c["options"]]
            parts += [f"### Cost per 1,000 items: {a}", "",
                      (f"A wrong auto-filed code costs ${w['value']:,.0f} ({w['basis']}); a broker review costs "
                       f"${b['value']:,.0f} ({b['basis']}). Sources: README, Cost model. Thresholds are "
                       f"picked on cal_gate, costs are measured on the {c['n_test']} test items."), "",
                      table(["Option", "Wrong auto-filed / 1k", "Sent to broker / 1k", "Expected cost / 1k"],
                            rows), ""]
            rows = [[f"${s['cost_wrong']:,.0f}", f"${s['cost_broker']:,.0f}", pct(s["auto_fraction"]),
                     f"${s['cost']:,.0f}", f"${s['defer_all_cost']:,.0f}",
                     f"{usd(s['diff_vs_defer_all'])} [{usd(s['diff_lo'])}, {usd(s['diff_hi'])}]",
                     "yes" if s["auto_filing_saves"] else "no"] for s in c["sensitivity"]]
            parts += [(f"Sensitivity ({a}): cost-optimal 10-digit threshold for each cost pair, picked on "
                       "cal_gate, costed on test. A saving counts only when its 95% bootstrap CI is below zero. The 9 cost "
                       "pairs are not corrected for multiple comparisons, and the bootstrap resamples test items "
                       "only, holding the cal_gate threshold fixed. These thresholds minimise cost with no error target, so "
                       "they can auto-file items the risk-controlled gate above refuses."), "",
                      table(["Cost of a wrong code", "Cost of a review", "Auto-filed", "Expected cost / 1k",
                             "Defer everything / 1k", "Difference [95% CI]", "Saves (CI below 0)"], rows), ""]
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

    validity = None
    if (out / "gold_validity.json").exists():
        validity = json.loads((out / "gold_validity.json").read_text())

    arms, temps, hand, tests, cal_gates = {}, {}, {}, {}, {}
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
        arms[arm] = arm_result(arm, test, temps[arm], dedupe, validity)
        (out / f"{arm}.json").write_text(json.dumps(clean(arms[arm]), indent=2) + "\n")
        cal_g = cal_gates[arm] = load(a.raw_dir, arm, "cal_gate")
        if cal_g:
            hand[arm] = handoff_rows(cal_g, test, temps[arm])
    cost = {}
    for arm in arms:
        if cal_gates[arm]:
            cost[arm] = cost_report(cal_gates[arm], tests[arm], temps[arm])
    for name, data in (("cost", cost), ("handoff", hand)):
        if data:
            (out / f"{name}.json").write_text(json.dumps(clean(data), indent=2) + "\n")
        else:
            (out / f"{name}.json").unlink(missing_ok=True)  # no stale file from an earlier run

    pair = []
    for x, y, strict in (("lora-rag", "lora-norag", True), ("lora-rag", "claude-rag", False),
                         ("lora-rag", "bm25-vote", False)):
        if x in tests and y in tests:
            pair.append(paired(x, y, tests[x], tests[y], temps, strict))
    if pair:
        (out / "paired.json").write_text(json.dumps(clean(pair), indent=2) + "\n")
    else:
        (out / "paired.json").unlink(missing_ok=True)

    loads = []
    for p in sorted(out.glob("loadtest*.json")):
        d = json.loads(p.read_text())
        loads.append({**d, "name": d.get("name") or d.get("label") or p.stem})
    claude = arms.get("claude-rag")
    if loads and claude:
        loads.append({"name": "claude-rag (API)", "p50_ms": claude["latency_p50_ms"],
                      "p95_ms": claude["latency_p95_ms"], "usd_per_1k_items": claude["cost_per_1k_usd"]})

    md = render(arms, hand, pair, loads, cost)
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
