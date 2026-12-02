"""Run a LoRA arm (trie-constrained beam search) on the fixed eval subsets -> RawPred jsonl.

uv run python scripts/infer_lora.py --model-dir out/lora-rag --arm lora-rag --evidence on

Resumable: ids already in the output are skipped; each line is appended and flushed.
latency_ms is the batch's wall time divided by the batch size.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hts_defer.eval.experiment import (
    EXP_DIR,
    RAW_DIR,
    SPLITS,
    EvalItem,
    RawPred,
    raw_path,
    read_models,
)
from hts_defer.train.beam import BeamFn, evidence, make_hf_beam_fn
from hts_defer.train.codes import CodeTrie
from hts_defer.train.formatting import build_prompt


def done_ids(path: Path) -> set[str]:
    """Ids already written. A torn last line (killed mid-write) is dropped from the file."""
    if not path.exists():
        return set()
    good, ids = [], set()
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        try:
            ids.add(RawPred.model_validate_json(line).ruling_id)
            good.append(line)
        except ValueError:
            pass
    if len(good) != len(lines):  # drop the torn line atomically, so a kill here loses nothing
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(x + "\n" for x in good), encoding="utf-8")
        tmp.replace(path)
    return ids


def run_split(beam_fn: BeamFn, items: list[EvalItem], out: Path, arm: str, with_evidence: bool,
              batch_size: int = 8) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_ids(out)
    todo = [it for it in items if it.ruling.ruling_id not in done]
    t_all = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), batch_size):
            batch = todo[b:b + batch_size]
            evs = [evidence(it.hits, with_evidence) for it in batch]
            t0 = time.perf_counter()
            beams = beam_fn([build_prompt(it.ruling.description, ev or None)
                             for it, ev in zip(batch, evs, strict=True)])
            ms = (time.perf_counter() - t0) * 1000 / len(batch)
            for it, ev, cands in zip(batch, evs, beams, strict=True):
                f.write(RawPred(
                    arm=arm, split=it.split, ruling_id=it.ruling.ruling_id, gold=it.ruling.hts10,
                    gold_padded=it.gold_padded, candidates=cands, score_kind="loglik",
                    latency_ms=ms, cited_ruling_ids=[h.ruling.ruling_id for h in ev],
                ).model_dump_json() + "\n")
            f.flush()
    secs = time.perf_counter() - t_all
    return {"arm": arm, "out": str(out), "skipped": len(done), "done": len(todo),
            "seconds": round(secs, 1), "items_per_s": round(len(todo) / secs, 2) if secs and todo else 0.0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--evidence", choices=("on", "off"), required=True)
    ap.add_argument("--exp-dir", default=str(EXP_DIR))
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--width", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--base-model", help="override the adapter's base model")
    ap.add_argument("--limit", type=int, default=0, help="first N items per split (smoke test)")
    a = ap.parse_args(argv)

    exp = Path(a.exp_dir)
    codes = (exp / "codes.txt").read_text().split()
    beam_fn = make_hf_beam_fn(a.model_dir, CodeTrie(codes), a.base_model, a.width)
    for split in a.splits:
        items = read_models(EvalItem, exp / f"eval_{split}.jsonl")
        items = items[:a.limit] if a.limit else items
        out = Path(a.raw_dir) / raw_path(a.arm, split).name
        print(json.dumps(run_split(beam_fn, items, out, a.arm, a.evidence == "on", a.batch_size)),
              flush=True)


if __name__ == "__main__":
    main()
