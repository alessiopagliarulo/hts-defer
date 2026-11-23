"""Build the {prompt, target} training jsonl from a rulings jsonl (schema.Ruling fields)."""
from __future__ import annotations

import argparse
import json

from hts_defer.schema import Ruling
from hts_defer.train.data import make_records
from hts_defer.train.formatting import EVIDENCE_BUDGET


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rulings", required=True, help="input jsonl, one Ruling per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--evidence-k", type=int, default=3, help="BM25 neighbors as evidence; 0 = none")
    ap.add_argument("--budget", type=int, default=EVIDENCE_BUDGET, help="evidence char budget")
    a = ap.parse_args(argv)
    with open(a.rulings) as f:
        rulings = [Ruling.model_validate_json(line) for line in f if line.strip()]
    records = make_records(rulings, a.evidence_k, a.budget)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    print(f"wrote {len(records)} records to {a.out}")


if __name__ == "__main__":
    main()
