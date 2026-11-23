from datetime import date, timedelta

import pytest

from hts_defer.eval.protocol import make_protocol
from hts_defer.schema import Ruling


def _r(i, desc, d):
    return Ruling(ruling_id=f"r{i}", ruling_date=d, description=desc, hts10="8518220000")


def _items(n):
    base = date(2010, 1, 1)
    return [_r(i, f"unique product number {i} widget gadget thing {i * 7}", base + timedelta(days=i)) for i in range(n)]


def test_time_order_and_disjoint():
    p = make_protocol(_items(200))
    assert max(r.ruling_date for r in p.train) < min(r.ruling_date for r in p.cal_temp + p.cal_gate + p.test)
    assert max(r.ruling_date for r in p.cal_temp) < min(r.ruling_date for r in p.cal_gate)
    assert max(r.ruling_date for r in p.cal_gate) < min(r.ruling_date for r in p.test)
    ids = [r.ruling_id for s in (p.train, p.cal_temp, p.cal_gate, p.test) for r in s]
    assert len(ids) == len(set(ids))


def test_twins_of_train_are_dropped_from_eval_sets():
    items = _items(200)
    twin_desc = "stainless steel insulated travel mug with lid and handle"
    items[5] = _r(5, twin_desc, items[5].ruling_date)  # in train
    for idx in (150, 170, 195):  # one each in cal_temp, cal_gate, test
        items[idx] = _r(idx, twin_desc, items[idx].ruling_date)
    p = make_protocol(items)
    for s in (p.cal_temp, p.cal_gate, p.test):
        assert all(r.description != twin_desc for r in s)
    assert sum(p.report[k]["dropped_dup"] for k in ("cal_temp", "cal_gate", "test")) == 3


def test_requires_dates_and_valid_fractions():
    items = _items(50)
    items[0] = Ruling(ruling_id="x", description="d", hts10="8518220000")
    with pytest.raises(ValueError):
        make_protocol(items)
    with pytest.raises(ValueError):
        make_protocol(_items(50), test_frac=0.9)
