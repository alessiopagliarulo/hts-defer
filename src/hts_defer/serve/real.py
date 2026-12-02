"""The real service: hybrid retrieval + the lora-rag adapter (beam search) + the calibrated gate."""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI

from hts_defer.data.loaders import read_jsonl
from hts_defer.eval.experiment import DENSE_MODEL, EVIDENCE_K
from hts_defer.handoff.risk_control import top1
from hts_defer.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    sentence_transformer_embedder,
)
from hts_defer.serve.app import create_app
from hts_defer.train.beam import BeamClassifier, make_hf_beam_fn
from hts_defer.train.codes import CodeTrie


def build_real_app(exp_dir: str | Path, model_dir: str | Path, tau: float, level: int = 10,
                   width: int = 10, temperature: float = 1.0) -> FastAPI:
    """tau and temperature come from the report (cal_gate / cal_temp), never from test data."""
    exp = Path(exp_dir)
    rulings = read_jsonl(exp / "train_rulings.jsonl")
    retriever = HybridRetriever(BM25Retriever(rulings), DenseRetriever.load(
        exp / "dense", rulings, sentence_transformer_embedder(DENSE_MODEL)))
    trie = CodeTrie((exp / "codes.txt").read_text().split())
    beam, lock = make_hf_beam_fn(str(model_dir), trie, width=width), threading.Lock()

    def locked_beam(*args, **kwargs):  # HF generate is not thread-safe; serialize on the one GPU
        with lock:
            return beam(*args, **kwargs)

    clf = BeamClassifier(locked_beam, temperature)
    return create_app(retriever, clf, lambda p: "auto" if top1(p, level)[1] >= tau else "defer",
                      top_k=EVIDENCE_K)
