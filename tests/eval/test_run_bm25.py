import hashlib
import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path

from hts_defer.data import loaders
from hts_defer.eval.experiment import SPLITS, RawPred, fixed_subsets, load_protocol, read_models

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("run_bm25", ROOT / "scripts/run_bm25.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def _word(i: int, j: int) -> str:
    return hashlib.md5(f"{i}-{j}".encode()).hexdigest()[:6]


def _raw_mirror2(n: int = 80) -> list[dict]:
    """The mirror2 fixture rows plus n dated rows (alternating 8- and 10-digit codes), so the protocol has data."""
    recs = json.loads((ROOT / "tests/data/fixtures/raw/mirror2/cross_rulings.json").read_text())
    for i in range(n):
        d = date(2005, 1, 1) + timedelta(days=30 * i)
        code = f"{6100 + i % 5}.90.{i % 7:02d}" + ("" if i % 2 else f"{i % 9:02d}")
        recs.append({"ruling_id": f"NY G{i:03d}", "date": d.strftime("%b %d, %Y"),
                     "full_description": " ".join(_word(i, j) for j in range(6)) + f" {_word(i % 5, 99)}",
                     "hts_code": code, "original_ruling_text": f"text {i}"})
    # Same id twice, newest date so it lands in test: the kept row has a 10-digit code, a skipped row
    # (empty description) has an 8-digit one. Only the loader's rule gets gold_padded right here.
    late = (date(2005, 1, 1) + timedelta(days=30 * n)).strftime("%b %d, %Y")
    recs.append({"ruling_id": "NY DUP", "date": late, "full_description": "", "short_product_description": "",
                 "hts_code": "6101.90.00"})
    recs.append({"ruling_id": "NY DUP", "date": late, "full_description": "late duplicate id widget",
                 "hts_code": "6101.90.0010"})
    return recs


def test_main_writes_one_file_per_split_with_loader_padding(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    (data_dir / "raw" / "mirror2").mkdir(parents=True)
    (data_dir / "raw" / "mirror2" / "cross_rulings.json").write_text(json.dumps(_raw_mirror2()))
    loaders.process_all(data_dir)
    data, out = data_dir / "processed" / "rulings_mirror2.jsonl", tmp_path / "raw_out"
    monkeypatch.setattr(sys, "argv", ["run_bm25.py", "--data", str(data), "--raw-dir", str(out)])

    rb.main()

    subsets = fixed_subsets(load_protocol(data))
    padded = loaders.padded_ids(data_dir / "raw")
    assert sorted(p.name for p in out.iterdir()) == sorted(f"{rb.ARM}_{s}.jsonl" for s in SPLITS)
    rows = []
    for s in SPLITS:
        preds = read_models(RawPred, out / f"{rb.ARM}_{s}.jsonl")
        assert len(preds) == len(subsets[s]) > 0
        assert [p.ruling_id for p in preds] == [r.ruling_id for r in subsets[s]]
        assert all(p.split == s and p.arm == rb.ARM and p.score_kind == "prob" for p in preds)
        rows += preds
    assert all(p.gold_padded == (p.ruling_id in padded) for p in rows)
    assert {p.gold_padded for p in rows} == {True, False}  # both kinds exercised
    dup = [p for p in rows if p.ruling_id == "NY DUP"]
    assert len(dup) == 1 and dup[0].split == "test" and not dup[0].gold_padded
