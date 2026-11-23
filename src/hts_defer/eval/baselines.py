"""Claude baseline classifier. The client is injected; prices and the spend cap come from the caller."""
from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from hts_defer.schema import Candidate, Hit, Prediction

MAX_CANDIDATES = 5
MAX_TOKENS = 600


class MessagesAPI(Protocol):
    def create(self, **kwargs: Any) -> Any: ...


class LLMClient(Protocol):
    """Shape of anthropic.Anthropic(): client.messages.create(...) -> .content[0].text, .usage."""

    messages: MessagesAPI


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Prices:
    """USD per million tokens. Supplied by the caller; check the provider's current price list."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6


class SpendCap:
    """Cumulative USD tracker. `check` raises BudgetExceeded before a call that could pass the cap."""

    def __init__(self, cap_usd: float):
        self.cap_usd = cap_usd
        self.spent_usd = 0.0

    def check(self, worst_case_usd: float) -> None:
        if self.spent_usd + worst_case_usd > self.cap_usd:
            raise BudgetExceeded(
                f"spent ${self.spent_usd:.4f} + worst case ${worst_case_usd:.4f} > cap ${self.cap_usd:.4f}"
            )

    def add(self, usd: float) -> None:
        self.spent_usd += usd


SYSTEM = (
    "You classify products under the US Harmonized Tariff Schedule (HTS). "
    "Reply with JSON only: "
    '{"candidates": [{"hts10": "<10 digits, no dots>", "confidence": <0..1>}, ...], '
    '"cited_ruling_ids": ["<ids of evidence rulings you relied on>"]}. '
    f"Give up to {MAX_CANDIDATES} candidates, best first."
)


def build_prompt(description: str, hits: list[Hit]) -> str:
    parts = [f"Product description:\n{description}"]
    if hits:
        parts.append("Evidence: prior CBP rulings (id | HTS code | description)")
        parts += [f"{h.ruling.ruling_id} | {h.ruling.hts10} | {h.ruling.description}" for h in hits]
    return "\n".join(parts)


def parse_candidates(text: str) -> tuple[list[Candidate], list[str]]:
    """Parse the model reply into (candidates summing to 1, cited ids). Malformed parts are dropped."""
    start = text.find("{")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else (None, 0)
    except json.JSONDecodeError:
        return [], []
    if not isinstance(obj, dict):
        return [], []
    scores: dict[str, float] = {}
    raw = obj.get("candidates")
    for c in raw if isinstance(raw, list) else []:
        if not isinstance(c, dict):
            continue
        code = re.sub(r"[.\s]", "", str(c.get("hts10", "")))
        try:
            conf = float(c.get("confidence"))
        except (TypeError, ValueError):
            continue
        if re.fullmatch(r"\d{10}", code) and math.isfinite(conf) and conf >= 0 and code not in scores:
            scores[code] = conf
    scores = dict(sorted(scores.items(), key=lambda kv: -kv[1])[:MAX_CANDIDATES])
    total = sum(scores.values())
    cands = [
        Candidate(hts10=k, prob=v / total if total > 0 else 1 / len(scores)) for k, v in scores.items()
    ]
    cited = obj.get("cited_ruling_ids")
    return cands, [str(x) for x in cited] if isinstance(cited, list) else []


class ClaudeClassifier:
    def __init__(self, client: LLMClient, model: str, prices: Prices, cap: SpendCap):
        self.client, self.model, self.prices, self.cap = client, model, prices, cap

    def predict(self, description: str, hits: list[Hit]) -> Prediction:
        prompt = build_prompt(description, hits)
        # shortcut: ~3 chars per token estimate, plus full max_tokens output; swap in a token counter if too loose
        self.cap.check(self.prices.cost(len(SYSTEM + prompt) // 3 + 1, MAX_TOKENS))
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = (time.perf_counter() - t0) * 1000
        cost = self.prices.cost(resp.usage.input_tokens, resp.usage.output_tokens)
        self.cap.add(cost)
        text = "".join(getattr(b, "text", "") for b in resp.content)
        cands, cited = parse_candidates(text)
        known = {h.ruling.ruling_id for h in hits}
        return Prediction(
            candidates=cands,
            cited_ruling_ids=[c for c in cited if c in known],
            cost_usd=cost,
            latency_ms=latency_ms,
        )
