import importlib.util
import re
import shutil
from pathlib import Path

from hts_defer.data.loaders import LOADERS

ROOT = Path(__file__).parents[2]
FIX = ROOT / "tests/data/fixtures"
spec = importlib.util.spec_from_file_location("audit_data", ROOT / "scripts/audit_data.py")
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)


def test_rows_per_source_match_loaders(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    shutil.copytree(FIX / "raw", raw)
    shutil.copy(raw / "mirror2" / "cross_rulings.json", raw / "mirror2" / "cross_rulings_filtered.json")
    (raw / "hts").mkdir()
    shutil.copy(FIX / "hts_schedule.json", raw / "hts" / "hts_current.json")
    real = ad.agreement
    monkeypatch.setattr(ad, "agreement", lambda m1, m2: real(m1, m2, n=len(m1)))  # default n=200 > fixture

    report = ad.build_report(tmp_path)

    rows = dict(re.findall(r"^- (\w+): (\d+ / \d+ / \d+ / \d+ / \d+)$", report, re.MULTILINE))
    assert set(rows) == set(LOADERS)
    for name, load in LOADERS.items():
        res = load(FIX / "raw")
        n_raw, parsed, skipped, multi, padded = map(int, rows[name].split(" / "))
        assert (parsed, skipped, multi, padded) == (len(res.rulings), res.skipped, res.multi_code, res.padded)
        assert n_raw == parsed + skipped
