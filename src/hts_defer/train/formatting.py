"""Prompt/target construction. Used by BOTH training and inference so the two cannot drift."""
from __future__ import annotations

from hts_defer.schema import Hit, Ruling

HEADER = "Classify the product into a 10-digit US HTS code."
EVIDENCE_BUDGET = 2000  # chars of retrieved evidence per prompt (~700 tokens)
SNIPPET_CHARS = 300  # max chars of one evidence ruling


def build_prompt(description: str, hits: list[Hit] | None = None, budget: int = EVIDENCE_BUDGET) -> str:
    """Prompt ending in 'HTS code:\\n'. Evidence (if any) comes before the product so that a
    left-truncation at max_len drops evidence first. The evidence block is omitted when no hits."""
    parts = [HEADER]
    lines: list[str] = []
    used = 0
    for h in hits or []:
        line = f"- {h.ruling.hts10} | {' '.join(h.ruling.description.split())[:SNIPPET_CHARS]}"
        if used + len(line) > budget:
            break
        lines.append(line)
        used += len(line) + 1
    if lines:
        parts.append("Similar past rulings:\n" + "\n".join(lines))
    parts.append(f"Product: {' '.join(description.split())}")
    parts.append("HTS code:\n")
    return "\n\n".join(parts)


def build_target(hts10: str) -> str:
    if len(hts10) != 10 or not hts10.isdigit():
        raise ValueError(f"hts10 must be 10 digits, got {hts10!r}")
    return hts10


def training_evidence(ruling: Ruling, hits: list[Hit]) -> list[Hit]:
    """Leakage guard: a ruling must never be shown as evidence for itself."""
    return [h for h in hits if h.ruling.ruling_id != ruling.ruling_id]


def build_example(
    ruling: Ruling, hits: list[Hit] | None = None, budget: int = EVIDENCE_BUDGET
) -> tuple[str, str]:
    """(prompt, target) for one training ruling; `hits` are its retrieved neighbors."""
    evidence = training_evidence(ruling, hits) if hits else None
    return build_prompt(ruling.description, evidence, budget), build_target(ruling.hts10)
