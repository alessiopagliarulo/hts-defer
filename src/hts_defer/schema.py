"""Shared data contract. Every lane codes against these types. Do not change without the orchestrator."""
from __future__ import annotations

from datetime import date

from pydantic import BaseModel

# HTS code prefix lengths in digits: chapter, heading, subheading (HS6), statistical (8), full (10).
LEVELS: tuple[int, ...] = (2, 4, 6, 8, 10)


class Ruling(BaseModel):
    """One customs ruling: a product description and the HTS code assigned to it."""

    ruling_id: str
    ruling_date: date | None = None  # None if the data source has no date
    description: str  # product description (the model input)
    hts10: str  # 10 digits, no dots, e.g. "8518220000"
    text: str = ""  # full ruling text / reasoning, used as retrieval evidence


class Hit(BaseModel):
    """A retrieved ruling with its retrieval score (higher is better)."""

    ruling: Ruling
    score: float


class Candidate(BaseModel):
    """One candidate HTS code (10 digits) with a probability-like score. Scores over a prediction sum to 1."""

    hts10: str
    prob: float


class Prediction(BaseModel):
    """Classifier output: candidates sorted by prob descending, plus the rulings that grounded it."""

    candidates: list[Candidate]
    cited_ruling_ids: list[str] = []
    cost_usd: float = 0.0
    latency_ms: float = 0.0


def prefix(code: str, n: int) -> str:
    """First n digits of a 10-digit code. n must be in LEVELS."""
    if n not in LEVELS:
        raise ValueError(f"level {n} not in {LEVELS}")
    return code[:n]
