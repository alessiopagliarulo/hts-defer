"""HFClassifier: ranks candidate codes by the fine-tuned model's sequence log-likelihood."""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

from hts_defer.schema import Candidate, Hit, Prediction
from hts_defer.train.codes import CodeTrie
from hts_defer.train.formatting import build_prompt

# (prompt, candidate target strings) -> one summed log-likelihood per candidate
ScoreFn = Callable[[str, list[str]], list[float]]


class HFClassifier:
    """Implements interfaces.Classifier.

    Probabilities are softmax(loglik / temperature) over the proposed candidates only. They feed a
    conformal / selective-prediction gate, so `temperature` must be tuned on a held-out calibration
    set (e.g. minimize NLL there) and never on test data; raw likelihoods are overconfident.
    """

    def __init__(self, score_fn: ScoreFn, trie: CodeTrie, k: int = 10, temperature: float = 1.0):
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.score_fn, self.trie, self.k, self.temperature = score_fn, trie, k, temperature

    def predict(self, description: str, hits: list[Hit]) -> Prediction:
        t0 = time.perf_counter()
        codes = self.trie.candidate_codes([h.ruling.hts10 for h in hits], self.k)
        cands: list[Candidate] = []
        if codes:
            logits = [s / self.temperature for s in self.score_fn(build_prompt(description, hits), codes)]
            m = max(logits)
            exps = [math.exp(x - m) for x in logits]
            z = sum(exps)
            cands = sorted(
                (Candidate(hts10=c, prob=e / z) for c, e in zip(codes, exps, strict=True)),
                key=lambda c: -c.prob,
            )
        return Prediction(
            candidates=cands,
            cited_ruling_ids=[h.ruling.ruling_id for h in hits],
            latency_ms=(time.perf_counter() - t0) * 1000,
        )


def make_hf_score_fn(model_dir: str, base_model: str | None = None) -> ScoreFn:  # pragma: no cover
    """Load a LoRA adapter dir (or a full model dir) lazily and return a ScoreFn. Needs the
    `train` extra. Tokenizes prompt and target separately, exactly as scripts/train_lora.py does."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_cfg = Path(model_dir) / "adapter_config.json"
    if adapter_cfg.exists():
        from peft import PeftModel

        base = base_model or json.loads(adapter_cfg.read_text())["base_model_name_or_path"]
        tok = AutoTokenizer.from_pretrained(base)
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), model_dir)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForCausalLM.from_pretrained(model_dir)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    @torch.no_grad()
    def score(prompt: str, candidates: list[str]) -> list[float]:
        p = tok(prompt, add_special_tokens=True)["input_ids"]
        rows = [(p, tok(c, add_special_tokens=False)["input_ids"]) for c in candidates]
        n = max(len(p) + len(t) for p, t in rows)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.tensor([p + t + [pad] * (n - len(p) - len(t)) for p, t in rows], device=device)
        mask = torch.tensor([[1] * (len(p) + len(t)) + [0] * (n - len(p) - len(t)) for p, t in rows],
                            device=device)
        logp = model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)
        out = []
        for i, (p, t) in enumerate(rows):
            pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=device)
            out.append(logp[i, pos, torch.tensor(t, device=device)].sum().item())
        return out

    return score
