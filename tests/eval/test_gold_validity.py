import importlib.util
import json
from pathlib import Path

from hts_defer.data.hts_schedule import Schedule
from hts_defer.eval.experiment import RawPred, write_models

spec = importlib.util.spec_from_file_location(
    "gold_validity", Path(__file__).resolve().parents[2] / "scripts" / "gold_validity.py"
)
gv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gv)

ROWS = [
    {"htsno": "0101", "indent": 0, "description": "Horses"},
    {"htsno": "0101.21.00", "indent": 1, "description": "Breeding"},
    {"htsno": "0101.21.00.10", "indent": 2, "description": "Males"},
    {"htsno": "0101.21.00.20", "indent": 2, "description": "Females"},
    {"htsno": "0101.30.00.00", "indent": 1, "description": "Asses"},  # 8-digit line only as a 10-digit row
    {"htsno": "0102.10.00", "indent": 1, "description": "8-digit line with no 10-digit child"},
]


def pred(rid: str, gold: str, padded: bool) -> RawPred:
    return RawPred(arm="bm25-vote", split="test", ruling_id=rid, gold=gold, gold_padded=padded,
                   candidates=[(gold, 1.0)], score_kind="prob")


CASES = [
    ("a", "0101210010", False, "valid10"),
    ("b", "0101300000", True, "valid10"),  # padded, but the ...00 line exists
    ("c", "0101210000", True, "padded_valid8"),  # padded, 8-digit line exists, no ...00 line
    ("d", "0102100000", True, "padded_valid8"),
    ("e", "0101210030", False, "retired10_valid8"),
    ("f", "0101300010", False, "retired10_valid8"),  # 8-digit prefix exists via 0101.30.00.00
    ("g", "0199990010", False, "retired8"),
    ("h", "0199990000", True, "retired8"),  # padded and its 8-digit line is gone too
]


def test_categorise():
    s = Schedule(ROWS)
    lines8 = gv.lines8(s)
    for _, gold, padded, want in CASES:
        assert gv.categorise(gold, padded, s, lines8) == want, gold


def test_main_writes_ids(tmp_path):
    sched = tmp_path / "hts.json"
    sched.write_text(json.dumps(ROWS))
    raw = tmp_path / "bm25-vote_test.jsonl"
    write_models([pred(r, g, p) for r, g, p, _ in CASES], raw)
    out = tmp_path / "gold_validity.json"
    gv.main(["--schedule", str(sched), "--raw", str(raw), "--out", str(out)])
    d = json.loads(out.read_text())
    assert d["split"] == "test" and d["n"] == len(CASES)
    assert list(d["categories"]) == list(gv.CATEGORIES)
    got = {k: v["ruling_ids"] for k, v in d["categories"].items()}
    assert got == {"valid10": ["a", "b"], "padded_valid8": ["c", "d"], "retired10_valid8": ["e", "f"],
                   "retired8": ["g", "h"]}
    assert all(v["n"] == len(v["ruling_ids"]) and v["label"] for v in d["categories"].values())
