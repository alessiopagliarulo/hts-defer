"""Near-duplicate detection between train and test with MinHash over word 3-shingles."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from datasketch import MinHash, MinHashLSH

from hts_defer.schema import Ruling

NUM_PERM = 128


@dataclass
class DedupeReport:
    n_removed: int  # train rulings dropped
    n_test_with_dup: int
    test_fraction_with_dup: float
    # test ruling_id -> train ruling_ids that are near-duplicates of it
    duplicates: dict[str, list[str]] = field(default_factory=dict)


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


def remove_near_duplicates(
    train: list[Ruling], test: list[Ruling], threshold: float = 0.8
) -> tuple[list[Ruling], DedupeReport]:
    """Drop train rulings that are near-duplicates of any test ruling."""
    dups = find_near_duplicates(train, test, threshold)
    drop = {rid for ids in dups.values() for rid in ids}
    clean = [r for r in train if r.ruling_id not in drop]
    return clean, DedupeReport(
        n_removed=len(train) - len(clean),
        n_test_with_dup=len(dups),
        test_fraction_with_dup=len(dups) / len(test) if test else 0.0,
        duplicates=dups,
    )


def leakage_fraction(train: list[Ruling], test: list[Ruling], threshold: float = 0.8) -> float:
    """Fraction of test items with a near-duplicate in train (call on any split to quantify leakage)."""
    if not test:
        return 0.0
    return len(find_near_duplicates(train, test, threshold)) / len(test)
