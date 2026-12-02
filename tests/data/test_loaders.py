from datetime import date
from pathlib import Path

from hts_defer.data.hts_schedule import Schedule, fraction_in_schedule
from hts_defer.data.loaders import (
    load_hscodecomp,
    load_mirror1,
    load_mirror2,
    parse_codes,
    process_all,
    read_jsonl,
)

FIX = Path(__file__).parent / "fixtures"
RAW = FIX / "raw"


def test_parse_codes_normalizes():
    assert parse_codes("8477.10.9015; 8480.71.8045") == ["8477109015", "8480718045"]
    assert parse_codes("6810.99.00") == ["6810990000"]  # 8 digits padded
    assert parse_codes("7117199000") == ["7117199000"]
    assert parse_codes("3701.XX.XXXX") == [] and parse_codes("6110.11") == []


def test_mirror1():
    r = load_mirror1(RAW)
    assert [x.ruling_id for x in r.rulings] == [
        "m1-train-00000", "m1-train-00001", "m1-train-00002", "m1-validation-00000", "m1-test-00000"]
    first = r.rulings[0]
    assert (first.hts10, first.description, first.text, first.ruling_date) == (
        "8477109015", "a horizontal injection molding machine", "Machine is under 8477.", None)
    assert r.rulings[1].hts10 == "8481909085"  # trailing spaces before newline tolerated
    assert r.rulings[2].hts10 == "6913905000" and r.padded == 1
    assert r.skipped == 3 and r.multi_code == 2  # bad answer, no usable code, invalid json line


def test_mirror2():
    r = load_mirror2(RAW)
    assert [x.ruling_id for x in r.rulings] == ["NY I84264", "NY N234044", "HQ H1"]
    a, b, c = r.rulings
    assert a.ruling_date == date(2002, 8, 12) and a.text.startswith("CLA-2")
    assert b.hts10 == "6307909800" and b.text == "Made up textile articles."  # falls back to reasoning
    assert c.ruling_date is None and c.description == "boots" and c.hts10 == "6403996000"
    assert (r.skipped, r.multi_code, r.padded) == (1, 1, 2)


def test_hscodecomp_and_process_all(tmp_path):
    assert load_hscodecomp(RAW).rulings[0].hts10 == "7117199000"
    out = process_all(FIX)  # fixtures dir has raw/ but no processed/ yet; written into the fixture dir
    try:
        assert len(read_jsonl(FIX / "processed" / "rulings_mirror2.jsonl")) == len(out["mirror2"].rulings)
    finally:
        for p in (FIX / "processed").glob("*"):
            p.unlink()
        (FIX / "processed").rmdir()


def test_schedule():
    s = Schedule.load(FIX / "hts_schedule.json")
    assert s.is_valid_code("0101300000") and s.is_valid_code("0101210010")
    assert not s.is_valid_code("0101210000")  # 8-digit line has stat-suffix children, no bare "00" code
    assert s.description("0101.30.00.00") == "Asses"
    assert s.description("0101210010", full=True) == "Live horses: > Horses: > Purebred breeding animals > Males"
    assert s.children("0101") == ["01012100", "0101300000"]
    assert s.children("0101.21.00") == ["0101210010", "0101210020"]
    assert s.children("01") == ["0101", "0102"]


def test_fraction_in_schedule():
    s = Schedule.load(FIX / "hts_schedule.json")
    rulings = load_mirror1(RAW).rulings
    assert fraction_in_schedule(rulings, s) == 0.0
    assert fraction_in_schedule([], s) == 0.0


def test_padded_ids():
    from hts_defer.data.loaders import padded_ids

    # N234044 and H1 (kept despite a bad date) have 8-digit codes; the skipped row is not listed
    assert padded_ids(RAW) == {"NY N234044", "HQ H1"}
