"""Which test gold codes still exist in the current USITC HTS schedule?

Rulings span many years and the HTS is renumbered over time, so a ruling's gold code may be retired today.
Each test item gets exactly one category:

  valid10          the 10-digit gold is a line in the current schedule. A padded gold (8-digit ruling
                   code + "00") lands here only if the "...00" line itself exists.
  padded_valid8    the ruling gave only 8 digits (gold_padded), there is no "...00" line, but the 8-digit
                   line exists. The gold is valid at the precision the ruling stated; it is not a retirement.
  retired10_valid8 an unpadded 10-digit gold that is gone, while its 8-digit line still exists
                   (a statistical-suffix change).
  retired8         the 8-digit line is gone too (padded or not).

An 8-digit line "exists" if it is an 8-digit row or the prefix of any current 10-digit row (the schedule
writes some 8-digit lines only as a single 10-digit row, e.g. 0101.30.00.00).

Run: uv run python scripts/gold_validity.py [--schedule data/raw/hts/hts_current.json
     --raw results/raw/bm25-vote_test.jsonl --out results/gold_validity.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hts_defer.data.hts_schedule import Schedule
from hts_defer.eval.experiment import RawPred, read_models

CATEGORIES = {
    "valid10": "Valid at 10 digits",
    "padded_valid8": "8-digit gold padded with 00, 8-digit line valid",
    "retired10_valid8": "Retired at 10 digits, 8-digit line valid",
    "retired8": "Retired at 8 digits",
}


def lines8(schedule: Schedule) -> frozenset[str]:
    """8-digit prefixes that exist in the schedule (as an 8-digit row or under a 10-digit row)."""
    return frozenset({c[:8] for c in schedule.codes10})


def categorise(gold: str, padded: bool, schedule: Schedule, prefixes8: frozenset[str]) -> str:
    if schedule.is_valid_code(gold):
        return "valid10"
    if gold[:8] in prefixes8 or schedule.description(gold[:8]) is not None:
        return "padded_valid8" if padded else "retired10_valid8"
    return "retired8"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", type=Path, default=Path("data/raw/hts/hts_current.json"))
    ap.add_argument("--raw", type=Path, default=Path("results/raw/bm25-vote_test.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/gold_validity.json"))
    a = ap.parse_args(argv)
    schedule = Schedule.load(a.schedule)
    prefixes8 = lines8(schedule)
    test = read_models(RawPred, a.raw)
    ids: dict[str, list[str]] = {c: [] for c in CATEGORIES}
    for r in test:
        ids[categorise(r.gold, r.gold_padded, schedule, prefixes8)].append(r.ruling_id)
    out = {"split": "test", "n": len(test), "schedule": a.schedule.name, "categories": {
        c: {"label": label, "n": len(ids[c]), "ruling_ids": ids[c]} for c, label in CATEGORIES.items()}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print({c: v["n"] for c, v in out["categories"].items()}, "of", len(test))


if __name__ == "__main__":
    main()
