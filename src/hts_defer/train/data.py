"""Build {prompt, target} training records from rulings, with BM25 neighbors as evidence."""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from hts_defer.schema import Hit, Ruling
from hts_defer.train.formatting import EVIDENCE_BUDGET, build_example


def _tok(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def make_records(
    rulings: list[Ruling], evidence_k: int = 3, budget: int = EVIDENCE_BUDGET
) -> list[dict[str, str]]:
    """One record per ruling. evidence_k=0 trains without evidence. The ruling itself is excluded
    from its own evidence by build_example. shortcut: O(n^2) BM25 scoring, fine to ~50k rulings."""
    bm25 = BM25Okapi([_tok(r.description) for r in rulings]) if evidence_k else None
    out = []
    for r in rulings:
        hits = None
        if bm25:
            scores = bm25.get_scores(_tok(r.description))
            top = sorted(range(len(rulings)), key=lambda i: -scores[i])[: evidence_k + 1]
            hits = [Hit(ruling=rulings[i], score=float(scores[i])) for i in top]
            hits = [h for h in hits if h.ruling.ruling_id != r.ruling_id][:evidence_k]
        prompt, target = build_example(r, hits, budget)
        out.append({"prompt": prompt, "target": target})
    return out
