"""Near-duplicate detection between train and test with MinHash over word 3-shingles."""
from __future__ import annotations

import re

from datasketch import MinHash, MinHashLSH

from hts_defer.schema import Ruling

NUM_PERM = 128


def _minhash(description: str) -> MinHash:
    words = re.findall(r"\w+", description.lower())
    # descriptions under 3 words get one shingle so they can still match exactly
    shingles = {" ".join(words[i : i + 3]) for i in range(max(1, len(words) - 2))}
    m = MinHash(num_perm=NUM_PERM)
    for s in shingles:
        m.update(s.encode())
    return m


minhash = _minhash  # public alias for other lanes


def find_near_duplicates(
    train: list[Ruling], test: list[Ruling], threshold: float = 0.8
) -> dict[str, list[str]]:
    """Map each test ruling_id that has near-duplicates in train to those train ruling_ids."""
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    for i, r in enumerate(train):
        lsh.insert(str(i), _minhash(r.description))
    out: dict[str, list[str]] = {}
    for r in test:
        hits = sorted(int(k) for k in lsh.query(_minhash(r.description)))
        if hits:
            out[r.ruling_id] = [train[i].ruling_id for i in hits]
    return out

