from datetime import date

import pytest

from hts_defer.eval.dedupe import find_near_duplicates
from hts_defer.eval.splits import time_split
from hts_defer.schema import Ruling


def R(i, desc, d=None):
    return Ruling(ruling_id=f"R{i}", ruling_date=d, description=desc, hts10="8518220000")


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
    assert find_near_duplicates(train, test, threshold=0.7) == {"R10": ["R1"]}
    assert find_near_duplicates(train, [], threshold=0.7) == {}
