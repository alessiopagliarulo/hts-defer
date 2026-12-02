"""BM25 retrieval + vote baseline: writes RawPred files for arm "bm25-vote" on the three fixed subsets. No API spend.

uv run python scripts/run_bm25.py --data data/processed/rulings_mirror2.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from hts_defer.data.loaders import CODE_RE
from hts_defer.eval.experiment import (
    DATA,
    RAW_DIR,
    RawPred,
    fixed_subsets,
    load_protocol,
    raw_path,
    write_models,
)
from hts_defer.eval.vote import VoteClassifier, fit_temperature
from hts_defer.retrieval.bm25 import BM25Retriever

ARM = "bm25-vote"


def padded_ids(data: Path) -> set[str]:
    """Ruling ids whose source code had 8 digits (same rule as loaders._first_code). Processed files lose this."""
    src = data.parent.parent / "raw" / "mirror2" / "cross_rulings.json"
    out = set()
    for rec in json.loads(src.read_text(encoding="utf-8")):
        m = CODE_RE.findall(rec.get("hts_code", "") or "")
        if m and len(re.sub(r"\D", "", m[0])) == 8:
            out.add(rec["ruling_id"].strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()

    proto = load_protocol(Path(a.data))
    subsets = fixed_subsets(proto)
    padded = padded_ids(Path(a.data))
    retr = BM25Retriever(proto.train)
    hits = {}
    for split, items in subsets.items():
        t0 = time.time()
        hits[split] = [retr.search(r.description, a.k) for r in items]
        print(f"{split}: retrieved {len(items)} queries in {time.time() - t0:.0f}s")

    T = fit_temperature(hits["cal_temp"], [r.hts10 for r in subsets["cal_temp"]])
    clf = VoteClassifier(T)
    print("temperature", T)
    for split, items in subsets.items():
        raws = []
        for r, h in zip(items, hits[split], strict=True):
            p = clf.predict(r.description, h)
            raws.append(RawPred(arm=ARM, split=split, ruling_id=r.ruling_id, gold=r.hts10,
                                gold_padded=r.ruling_id in padded,
                                candidates=[(c.hts10, c.prob) for c in p.candidates], score_kind="prob",
                                latency_ms=p.latency_ms, cited_ruling_ids=p.cited_ruling_ids))
        out = Path(a.raw_dir) / raw_path(ARM, split).name
        write_models(raws, out)
        acc = sum(bool(x.candidates) and x.candidates[0][0] == x.gold for x in raws) / len(raws)
        print(f"{out}: {len(raws)} rows, top-1 acc@10 {acc:.4f}")


if __name__ == "__main__":
    main()
