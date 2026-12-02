"""Trie-constrained beam search over valid HTS codes: the LoRA arms' candidate generator.

The model decodes 10 digits + EOS, and at each step may only emit a digit that continues a valid
code prefix (so candidates are never limited to the retrieved rulings' codes). The beam score with
length_penalty=0 is the summed log-prob of code + EOS under the model (masking does not renormalize).
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from hts_defer.eval.experiment import EVIDENCE_K
from hts_defer.schema import Candidate, Hit, Prediction
from hts_defer.train.codes import CodeTrie
from hts_defer.train.formatting import build_prompt

# prompts -> per prompt, (hts10, loglik) best first
BeamFn = Callable[[list[str]], list[list[tuple[str, float]]]]
TARGET_TOKENS = 11  # 10 digits + EOS, as scripts/train_lora.py builds the target


def make_allowed_fn(
    trie: CodeTrie, digit_ids: dict[str, int], eos_id: int, prompt_len: int
) -> Callable[[int, Sequence[int]], list[int]]:
    """prefix_allowed_tokens_fn for HF generate. `prompt_len` is the (left-padded) input width, so
    input_ids[prompt_len:] are the generated tokens. A full code, or anything off the trie (a
    finished or dead beam), may only emit EOS."""
    to_digit = {i: d for d, i in digit_ids.items()}

    def allowed(batch_id: int, input_ids: Sequence[int]) -> list[int]:
        gen = input_ids[prompt_len:]
        gen = gen.tolist() if hasattr(gen, "tolist") else list(gen)
        if any(t not in to_digit for t in gen):
            return [eos_id]
        return [digit_ids[d] for d in trie.valid_next_digits("".join(to_digit[t] for t in gen))] or [
            eos_id
        ]

    return allowed


def clean_beams(
    codes: list[str], scores: list[float], trie: CodeTrie
) -> list[tuple[str, float]]:
    """Drop beams that are not valid codes or have non-finite scores, dedupe, sort best first."""
    best: dict[str, float] = {}
    for c, s in zip(codes, scores, strict=True):
        if c in trie and math.isfinite(s) and s > best.get(c, -math.inf):
            best[c] = s
    return sorted(best.items(), key=lambda x: -x[1])


def evidence(hits: list[Hit] | None, with_evidence: bool, k: int = EVIDENCE_K) -> list[Hit]:
    return list(hits or [])[:k] if with_evidence else []


class BeamClassifier:
    """Implements interfaces.Classifier: probs = softmax(loglik / temperature) over the beams.

    with_evidence: put the top EVIDENCE_K hits in the prompt (lora-rag) or none (lora-norag); must
    match how the adapter was trained. Cited ids are the hits shown in the prompt."""

    def __init__(self, beam_fn: BeamFn, temperature: float = 1.0, with_evidence: bool = True):
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.beam_fn, self.temperature, self.with_evidence = beam_fn, temperature, with_evidence

    def predict(self, description: str, hits: list[Hit]) -> Prediction:
        t0 = time.perf_counter()
        ev = evidence(hits, self.with_evidence)
        beams = self.beam_fn([build_prompt(description, ev or None)])[0]
        cands: list[Candidate] = []
        if beams:
            x = [s / self.temperature for _, s in beams]
            m = max(x)
            e = [math.exp(v - m) for v in x]
            cands = sorted((Candidate(hts10=c, prob=v / sum(e)) for (c, _), v in zip(beams, e, strict=True)),
                           key=lambda c: -c.prob)
        return Prediction(candidates=cands, cited_ruling_ids=[h.ruling.ruling_id for h in ev],
                          latency_ms=(time.perf_counter() - t0) * 1000)


def train_max_len(model_dir: str | Path, default: int = 1024) -> int:
    cfg = Path(model_dir) / "train_config.json"
    return json.loads(cfg.read_text()).get("max_len", default) if cfg.exists() else default


def make_hf_beam_fn(  # pragma: no cover
    model_dir: str, trie: CodeTrie, base_model: str | None = None, width: int = 10,
    max_len: int | None = None,
) -> BeamFn:
    """Load a LoRA adapter dir (or full model dir) and return a batched BeamFn. Needs the `train`
    extra. max_len defaults to the adapter's train_config.json, so truncation matches training."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    max_len = max_len or train_max_len(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    adapter_cfg = Path(model_dir) / "adapter_config.json"
    if adapter_cfg.exists():
        from peft import PeftModel

        base = base_model or json.loads(adapter_cfg.read_text())["base_model_name_or_path"]
        tok = AutoTokenizer.from_pretrained(base)
        model = PeftModel.from_pretrained(
            AutoModelForCausalLM.from_pretrained(base, dtype=dtype), model_dir
        ).merge_and_unload()  # merged weights: same outputs, faster decode
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)
    model.to(device).eval()

    digit_ids = {}
    for d in "0123456789":
        ids = tok(d, add_special_tokens=False)["input_ids"]
        if len(ids) != 1:
            raise ValueError(f"tokenizer splits digit {d!r} into {ids}; beam search needs 1 token/digit")
        digit_ids[d] = ids[0]
    sample = "0123456789"
    if tok(sample, add_special_tokens=False)["input_ids"] != [digit_ids[d] for d in sample]:
        raise ValueError("tokenizer does not split a 10-digit code digit by digit")
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    keep = max_len - TARGET_TOKENS
    # replace the model's own config: generate() merges it in, and e.g. repetition_penalty would
    # distort the log-probs
    model.generation_config = gen_cfg = GenerationConfig(
        num_beams=width, num_return_sequences=width, max_new_tokens=TARGET_TOKENS, do_sample=False,
        length_penalty=0.0, early_stopping=True, eos_token_id=eos, pad_token_id=pad,
        return_dict_in_generate=True, output_scores=True)

    @torch.no_grad()
    def beam(prompts: list[str]) -> list[list[tuple[str, float]]]:
        rows = [ids[-keep:] for ids in tok(prompts, add_special_tokens=True)["input_ids"]]
        n = max(len(r) for r in rows)
        ids = torch.tensor([[pad] * (n - len(r)) + r for r in rows], device=device)  # left pad
        mask = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in rows], device=device)
        out = model.generate(
            input_ids=ids, attention_mask=mask, generation_config=gen_cfg,
            prefix_allowed_tokens_fn=make_allowed_fn(trie, digit_ids, eos, n))
        to_digit = {i: d for d, i in digit_ids.items()}
        codes = ["".join(to_digit.get(t, "") for t in seq[n:].tolist()) for seq in out.sequences]
        scores = out.sequences_scores.float().tolist()
        return [clean_beams(codes[i * width:(i + 1) * width], scores[i * width:(i + 1) * width], trie)
                for i in range(len(prompts))]

    return beam
