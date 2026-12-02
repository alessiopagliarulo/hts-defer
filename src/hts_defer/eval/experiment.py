"""Shared experiment contract for the resume-numbers run. Do not change without the orchestrator.

Every arm is scored on the SAME fixed subsets of the time-split protocol:
  cal_temp (tune softmax temperature) -> cal_gate (calibrate hand-off gate) -> test (report).
Pipeline:
  scripts/build_experiment.py  -> data/exp/eval_<split>.jsonl (EvalItem), train_{rag,norag}.jsonl,
                                  codes.txt, dense/ ; results/dedupe.json
  arm runners                  -> results/raw/<arm>_<split>.jsonl (RawPred)
  scripts/make_report.py       -> results/<arm>.json, paired.json, handoff.json, results.md, README table
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, TypeVar

import numpy as np
from pydantic import BaseModel

from hts_defer.data.loaders import read_jsonl as read_rulings
from hts_defer.eval.protocol import Protocol, make_protocol
from hts_defer.schema import Candidate, Hit, Prediction, Ruling

DATA = Path("data/processed/rulings_mirror2.jsonl")
EXP_DIR = Path("data/exp")  # gitignored; never commit (mirror2 has no license)
DENSE_DIR = EXP_DIR / "dense"  # DenseRetriever.save() of the train rulings
RAW_DIR = Path("results/raw")  # committed: ids, codes and scores only, no descriptions
SPLITS = ("cal_temp", "cal_gate", "test")
SIZES = {"cal_temp": 1000, "cal_gate": 1500, "test": 400}
SEEDS = {"cal_temp": 1, "cal_gate": 2, "test": 3}
ARMS = ("bm25-vote", "claude-rag", "lora-rag", "lora-norag")
EVIDENCE_K = 3  # hits shown in the LoRA prompt (train and inference)
HITS_K = 10  # hits stored per EvalItem (Claude evidence, recall ceiling)
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
ATLAS = {"6": 0.575, "10": 0.40}  # ATLAS (arXiv 2509.18400) published, random split; reference only

T = TypeVar("T", bound=BaseModel)


def sample(items: list, n: int, seed: int) -> list:
    if n <= 0 or n >= len(items):
        return items
    idx = np.random.default_rng(seed).choice(len(items), n, replace=False)
    return [items[i] for i in sorted(idx)]


def load_protocol(path: Path = DATA) -> Protocol:
    return make_protocol([r for r in read_rulings(Path(path)) if r.ruling_date])


def fixed_subsets(proto: Protocol) -> dict[str, list[Ruling]]:
    return {s: sample(getattr(proto, s), SIZES[s], SEEDS[s]) for s in SPLITS}


def strip(r: Ruling) -> Ruling:
    """Ruling without its long text, for compact files."""
    return r.model_copy(update={"text": ""})


class EvalItem(BaseModel):
    split: str
    ruling: Ruling  # text stripped
    gold_padded: bool  # source code was 8 digits and got "00" appended (checklist item 2)
    hits: list[Hit]  # hybrid retriever top-HITS_K over proto.train, rulings text stripped


class RawPred(BaseModel):
    arm: str
    split: str
    ruling_id: str
    gold: str
    gold_padded: bool
    candidates: list[tuple[str, float]]  # (hts10, score) best first
    score_kind: Literal["prob", "loglik"]  # prob: already sums to 1; loglik: softmax(s / T) in report
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    cited_ruling_ids: list[str] = []


def write_models(items: Iterable[BaseModel], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(m.model_dump_json() + "\n" for m in items)


def read_models(cls: type[T], path: Path) -> list[T]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [cls.model_validate_json(x) for x in lines if x.strip()]


def raw_path(arm: str, split: str) -> Path:
    return RAW_DIR / f"{arm}_{split}.jsonl"


def to_prediction(raw: RawPred, temperature: float = 1.0) -> Prediction:
    """Candidates as probabilities. loglik scores get softmax(s / temperature)."""
    if not raw.candidates:
        return Prediction(candidates=[], latency_ms=raw.latency_ms, cost_usd=raw.cost_usd)
    codes = [c for c, _ in raw.candidates]
    if raw.score_kind == "prob":
        z = sum(s for _, s in raw.candidates) or 1.0
        probs = [s / z for _, s in raw.candidates]
    else:
        x = [s / temperature for _, s in raw.candidates]
        m = max(x)
        e = [math.exp(v - m) for v in x]
        probs = [v / sum(e) for v in e]
    cands = sorted((Candidate(hts10=c, prob=p) for c, p in zip(codes, probs, strict=True)),
                   key=lambda c: -c.prob)
    return Prediction(candidates=cands, cited_ruling_ids=raw.cited_ruling_ids,
                      latency_ms=raw.latency_ms, cost_usd=raw.cost_usd)
