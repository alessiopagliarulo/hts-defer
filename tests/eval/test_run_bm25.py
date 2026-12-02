import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_bm25", Path(__file__).parents[2] / "scripts/run_bm25.py"
)
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)


def test_padded_ids_marks_only_8_digit_source_codes(tmp_path):
    (tmp_path / "raw" / "mirror2").mkdir(parents=True)
    (tmp_path / "processed").mkdir()
    recs = [
        {"ruling_id": " N1 ", "hts_code": "8518.22.00"},
        {"ruling_id": "N2", "hts_code": "8518.22.0000"},
        {"ruling_id": "N3", "hts_code": "8518220000"},
        {"ruling_id": "N4", "hts_code": "85182200"},
        {"ruling_id": "N5", "hts_code": None},
    ]
    (tmp_path / "raw" / "mirror2" / "cross_rulings.json").write_text(json.dumps(recs))
    assert rb.padded_ids(tmp_path / "processed" / "rulings_mirror2.jsonl") == {"N1", "N4"}
