from datetime import date

import pytest

from hts_defer.eval.dedupe import leakage_fraction, remove_near_duplicates
from hts_defer.eval.splits import random_split, time_split
from hts_defer.schema import Ruling


def R(i, desc, d=None):
    return Ruling(ruling_id=f"R{i}", ruling_date=d, description=desc, hts10="8518220000")


def test_random_split_sizes_disjoint_and_seeded():
    rs = [R(i, f"item {i}") for i in range(20)]
    tr, va, te = random_split(rs, 3, 4, seed=1)
    assert (len(tr), len(va), len(te)) == (13, 3, 4)
    assert len({r.ruling_id for r in tr + va + te}) == 20
    assert [r.ruling_id for r in te] == [r.ruling_id for r in random_split(rs, 3, 4, seed=1)[2]]


def test_time_split_newest_in_test():
    rs = [R(i, "x", date(2000 + i, 1, 1)) for i in (5, 1, 9, 3, 7)]
    tr, te = time_split(rs, test_fraction=0.4)
    assert {r.ruling_date.year for r in te} == {2007, 2009}
    assert max(r.ruling_date for r in tr) < min(r.ruling_date for r in te)
    tr, te = time_split(rs, cutoff=date(2006, 1, 1))
    assert len(te) == 2


def test_time_split_requires_dates():
    with pytest.raises(ValueError, match="dates"):
        time_split([R(1, "x", date(2020, 1, 1)), R(2, "y")], test_fraction=0.5)


BASE = "stainless steel insulated water bottle with a screw top lid and carry handle for hiking"


def test_dedupe_finds_planted_duplicate_and_keeps_distinct():
    train = [
        R(1, BASE + " in blue"),
        R(2, "cotton knit crew neck t-shirt for men sold in packs of three with printed logo"),
        R(3, "lithium ion battery pack for power tools rated eighteen volts with charger"),
    ]
    test = [R(10, BASE + " in red"), R(11, "ceramic coffee mug with glazed finish and painted handle")]
    clean, rep = remove_near_duplicates(train, test, threshold=0.7)
    assert [r.ruling_id for r in clean] == ["R2", "R3"]
    assert rep.n_removed == 1 and rep.duplicates == {"R10": ["R1"]}
    assert rep.test_fraction_with_dup == 0.5
    assert leakage_fraction(train, test, threshold=0.7) == 0.5
    assert leakage_fraction(train, [], 0.7) == 0.0
