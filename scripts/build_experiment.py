"""Build every data artifact the experiment arms need (contract: hts_defer/eval/experiment.py).

uv run python scripts/build_experiment.py --data data/processed/rulings_mirror2.jsonl \
    --raw-dir data/raw --out-dir data/exp --results-dir results

Writes into --out-dir: eval_<split>.jsonl, train_rag.jsonl, train_norag.jsonl, train_rulings.jsonl,
codes.txt, dense/ (reused when present). Writes results/dedupe.json (ids and numbers only).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hts_defer.data.hts_schedule import Schedule
from hts_defer.data.loaders import padded_ids
from hts_defer.eval.dedupe import find_near_duplicates, minhash
from hts_defer.eval.experiment import (
    DENSE_MODEL,
    EVIDENCE_K,
    HITS_K,
    SPLITS,
    EvalItem,
    fixed_subsets,
    load_protocol,
    strip,
    write_models,
)
from hts_defer.retrieval.bm25 import BM25Retriever
from hts_defer.retrieval.dense import DenseRetriever, sentence_transformer_embedder
from hts_defer.retrieval.hybrid import hybrid_search_batch
from hts_defer.schema import LEVELS, Hit, prefix
from hts_defer.train.formatting import build_example

DUP_THRESHOLDS = (0.5, 0.6, 0.8)
DUP_GUARD = 0.8  # same as train/data.py make_records


def _tick(label: str, t0: float) -> float:
    now = time.time()
    print(f"[{now - t0:7.1f}s] {label}", flush=True)
    return now


def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def build(data: Path, raw_dir: Path, out_dir: Path, results_dir: Path, embed_fn=None) -> None:
    t = t0 = time.time()
    proto = load_protocol(data)
    subsets = fixed_subsets(proto)
    t = _tick(f"protocol: train={len(proto.train)} " + " ".join(f"{s}={len(v)}" for s, v in subsets.items()), t)

    bm25 = BM25Retriever(proto.train)
    t = _tick("bm25 index", t)
    embed_fn = embed_fn or sentence_transformer_embedder(DENSE_MODEL)
    dense_dir = out_dir / "dense"
    if (dense_dir / "ids.json").exists():
        dense = DenseRetriever.load(dense_dir, proto.train, embed_fn)
        t = _tick("dense embeddings loaded", t)
    else:
        dense = DenseRetriever(proto.train, embed_fn)
        dense.save(dense_dir)
        t = _tick("dense embeddings built and saved", t)

    # one batched pass: train queries first, then each eval split; top EVIDENCE_K + 10 so the
    # self / near-duplicate filter below leaves EVIDENCE_K, exactly like train/data.py
    k = max(HITS_K, EVIDENCE_K + 10)
    queries = [r.description for r in proto.train] + [r.description for s in SPLITS for r in subsets[s]]
    hits = hybrid_search_batch(
        bm25, dense, queries, k=k,
        on_chunk=lambda n: print(f"  retrieved {n}/{len(queries)} ({time.time() - t:.0f}s)", flush=True),
    )
    t = _tick(f"hybrid retrieval for {len(queries)} queries", t)

    padded = padded_ids(raw_dir)
    pos = len(proto.train)
    recall: dict[str, dict[str, float]] = {}
    for s in SPLITS:
        items = []
        for r in subsets[s]:
            h = [Hit(ruling=strip(x.ruling), score=x.score) for x in hits[pos][:HITS_K]]
            items.append(EvalItem(split=s, ruling=strip(r), gold_padded=r.ruling_id in padded, hits=h))
            pos += 1
        write_models(items, out_dir / f"eval_{s}.jsonl")
        recall[s] = {
            str(lv): sum(any(prefix(h.ruling.hts10, lv) == prefix(i.ruling.hts10, lv) for h in i.hits)
                         for i in items) / len(items)
            for lv in LEVELS
        }
    t = _tick("eval files", t)

    mh = {r.ruling_id: minhash(r.description) for r in proto.train}
    rag, norag = [], []
    for r, cand in zip(proto.train, hits, strict=False):  # first len(train) entries are train queries
        evidence = [
            h for h in cand
            if h.ruling.ruling_id != r.ruling_id and mh[r.ruling_id].jaccard(mh[h.ruling.ruling_id]) < DUP_GUARD
        ][:EVIDENCE_K]
        p, tg = build_example(r, evidence)
        rag.append({"prompt": p, "target": tg})
        p0, tg0 = build_example(r, None)
        norag.append({"prompt": p0, "target": tg0})
    write_jsonl(rag, out_dir / "train_rag.jsonl")
    write_jsonl(norag, out_dir / "train_norag.jsonl")
    write_models(proto.train, out_dir / "train_rulings.jsonl")
    schedule = Schedule.load(raw_dir / "hts" / "hts_current.json")
    codes = sorted({r.hts10 for r in proto.train} | set(schedule.codes10))
    (out_dir / "codes.txt").write_text("\n".join(codes) + "\n")
    t = _tick(f"train files + codes.txt ({len(codes)} codes)", t)

    test_dups = {}
    for th in DUP_THRESHOLDS:
        d = find_near_duplicates(proto.train, subsets["test"], th)
        test_dups[str(th)] = {"count": len(d), "ruling_ids": sorted(d)}
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "dedupe.json").write_text(json.dumps({
        "protocol_report": proto.report,
        "subset_sizes": {s: len(v) for s, v in subsets.items()},
        "test_near_duplicates_in_train": test_dups,
        "hybrid_recall_at_hits_k": {"k": HITS_K, "by_split_and_level": recall},
    }, indent=2))
    _tick("dedupe.json", t)
    print(f"total {time.time() - t0:.0f}s")
    print(json.dumps(recall, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    a = ap.parse_args()
    build(a.data, a.raw_dir, a.out_dir, a.results_dir)


if __name__ == "__main__":
    main()
