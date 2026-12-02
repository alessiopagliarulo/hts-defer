"""Claude + retrieved-rulings baseline (arm "claude-rag") on the test subset. Single thread, one process.

ANTHROPIC_API_KEY must be in the environment. The spend cap is cumulative across restarts: finished
items in the output file are skipped and their cost is added back to the cap.

uv run python scripts/run_claude.py --limit 20     # smoke run
uv run python scripts/run_claude.py                # full run, resumes if interrupted
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import anthropic

from hts_defer.eval.baselines import (
    MAX_TOKENS,
    SYSTEM,
    BudgetExceeded,
    ClaudeClassifier,
    Prices,
    SpendCap,
)
from hts_defer.eval.baselines import build_prompt as claude_prompt
from hts_defer.eval.experiment import EXP_DIR, EvalItem, RawPred, raw_path, read_models

ARM, SPLIT = "claude-rag", "test"
RETRYABLE = (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)  # incl. 529
MAX_TRIES = 4


def predict_with_retry(clf: ClaudeClassifier, item: EvalItem):
    for attempt in range(MAX_TRIES):
        try:
            return clf.predict(item.ruling.description, item.hits)
        except RETRYABLE as e:
            if isinstance(e, anthropic.APIConnectionError):  # may have been billed: charge the worst case
                prompt = claude_prompt(item.ruling.description, item.hits)
                clf.cap.add(clf.prices.cost(len(SYSTEM + prompt) // 2 + 1, MAX_TOKENS))
            if attempt == MAX_TRIES - 1:
                raise
            wait = min(60.0, 5.0 * 2**attempt)
            print(f"{type(e).__name__}, retry {attempt + 1}/{MAX_TRIES - 1} in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)


def run(client, items: list[EvalItem], out: Path, model: str, prices: Prices, cap_usd: float, limit: int = 0) -> float:
    """Append one RawPred per new item to `out`. Returns total spend (including earlier runs)."""
    cap = SpendCap(cap_usd)
    done: set[str] = set()
    if out.exists():
        lines = out.read_text(encoding="utf-8").splitlines()
        good = []
        for line in lines:
            try:
                r = RawPred.model_validate_json(line)
            except ValueError:  # torn line from a kill mid-write
                continue
            good.append(line)
            done.add(r.ruling_id)
            cap.add(r.cost_usd)
        if len(good) != len(lines):
            tmp = out.with_suffix(".tmp")
            tmp.write_text("".join(x + "\n" for x in good), encoding="utf-8")
            tmp.replace(out)
    todo = [i for i in items if i.ruling.ruling_id not in done]
    todo = todo[:limit] if limit > 0 else todo
    print(f"{len(done)} done, {len(todo)} to run, spent ${cap.spent_usd:.4f} of ${cap_usd:.2f}")
    clf = ClaudeClassifier(client, model, prices, cap)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for n, item in enumerate(todo, 1):
            p = predict_with_retry(clf, item)
            raw = RawPred(arm=ARM, split=SPLIT, ruling_id=item.ruling.ruling_id, gold=item.ruling.hts10,
                          gold_padded=item.gold_padded, candidates=[(c.hts10, c.prob) for c in p.candidates],
                          score_kind="prob", latency_ms=p.latency_ms, cost_usd=p.cost_usd,
                          cited_ruling_ids=p.cited_ruling_ids)
            f.write(raw.model_dump_json() + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"{n}/{len(todo)} spent ${cap.spent_usd:.4f}")
    return cap.spent_usd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-file", default=str(EXP_DIR / f"eval_{SPLIT}.jsonl"))
    ap.add_argument("--raw-dir", default=None, help="default: results/raw")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    # Standard (non-batch) price of Claude Sonnet 5.5, https://docs.claude.com/en/docs/about-claude/pricing, 2026-12-02
    ap.add_argument("--input-per-mtok", type=float, default=2.0)
    ap.add_argument("--output-per-mtok", type=float, default=10.0)
    ap.add_argument("--cap-usd", type=float, default=15.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    out = raw_path(ARM, SPLIT)
    if a.raw_dir:
        out = Path(a.raw_dir) / out.name
    items = read_models(EvalItem, Path(a.eval_file))
    try:
        spent = run(anthropic.Anthropic(max_retries=0), items, out, a.model, Prices(a.input_per_mtok, a.output_per_mtok),
                    a.cap_usd, a.limit)
    except BudgetExceeded as e:
        print(f"STOPPED, budget: {e}", file=sys.stderr)
        sys.exit(2)
    except RETRYABLE as e:
        print(f"STOPPED after {MAX_TRIES} tries: {type(e).__name__}; re-run to resume", file=sys.stderr)
        sys.exit(3)
    print(f"done, total spend ${spent:.4f}")


if __name__ == "__main__":
    main()
