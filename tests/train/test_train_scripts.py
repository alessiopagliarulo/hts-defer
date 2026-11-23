import json
import subprocess
import sys
from pathlib import Path

from hts_defer.schema import Ruling
from hts_defer.train.formatting import build_prompt

ROOT = Path(__file__).resolve().parents[2]


def run(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args],
                          check=False, capture_output=True, text=True)


def test_make_train_jsonl_round_trip(tmp_path):
    rulings = [
        Ruling(ruling_id="a", description="steel hex bolt", hts10="7318150000"),
        Ruling(ruling_id="b", description="steel hex nut", hts10="7318160000"),
        Ruling(ruling_id="c", description="bluetooth speaker", hts10="8518220000"),
    ]
    src, out = tmp_path / "r.jsonl", tmp_path / "t.jsonl"
    src.write_text("\n".join(r.model_dump_json() for r in rulings))
    res = run("make_train_jsonl.py", "--rulings", str(src), "--out", str(out), "--evidence-k", "1")
    assert res.returncode == 0, res.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["target"] for r in rows] == [r.hts10 for r in rulings]
    assert rows[0]["prompt"].count("steel hex bolt") == 1  # self not in own evidence
    assert "7318160000 | steel hex nut" in rows[0]["prompt"]  # nearest neighbor is
    nodes = run("make_train_jsonl.py", "--rulings", str(src), "--out", str(out), "--evidence-k", "0")
    assert nodes.returncode == 0
    assert json.loads(out.read_text().splitlines()[0])["prompt"] == build_prompt("steel hex bolt")


def test_train_lora_dry_run(tmp_path):
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"prompt": "p" * 30, "target": "7318150000"}) + "\n")
    res = run("train_lora.py", "--train-file", str(f), "--dry-run", "--seed", "7")
    assert res.returncode == 0, res.stderr
    assert "examples: 1" in res.stdout and '"seed": 7' in res.stdout
    assert "no model loaded" in res.stdout


def test_train_lora_dry_run_rejects_bad_file(tmp_path):
    f = tmp_path / "bad.jsonl"
    f.write_text('{"prompt": "x"}\n')
    assert run("train_lora.py", "--train-file", str(f), "--dry-run").returncode != 0
