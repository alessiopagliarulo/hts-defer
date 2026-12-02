import hashlib
import importlib.util
import json
import shutil
from datetime import date, timedelta
from pathlib import Path

from retrieval.fixtures import fake_embed

from hts_defer.eval.experiment import EVIDENCE_K, HITS_K, EvalItem, read_models, write_models
from hts_defer.schema import Ruling

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("build_experiment", ROOT / "scripts" / "build_experiment.py")
be = importlib.util.module_from_spec(spec)
spec.loader.exec_module(be)


def _word(i: int, j: int) -> str:
    return hashlib.md5(f"{i}-{j}".encode()).hexdigest()[:6]


def test_build_writes_every_artifact(tmp_path):
    rulings = [
        Ruling(ruling_id=f"R{i:03d}", ruling_date=date(2010, 1, 1) + timedelta(days=30 * i),
               description=" ".join(_word(i, j) for j in range(8)), hts10=f"{6100 + i % 7}000000",
               text=f"text {i}")
        for i in range(120)
    ]
    # a train-era twin of R000's description, to exercise the near-duplicate evidence filter
    rulings.append(rulings[0].model_copy(update={"ruling_id": "TWIN", "ruling_date": date(2010, 1, 2)}))
    data = tmp_path / "r.jsonl"
    write_models(rulings, data)
    raw = tmp_path / "raw"
    (raw / "hts").mkdir(parents=True)
    shutil.copy(ROOT / "tests/data/fixtures/hts_schedule.json", raw / "hts" / "hts_current.json")
    shutil.copytree(ROOT / "tests/data/fixtures/raw/mirror2", raw / "mirror2")
    out, res = tmp_path / "exp", tmp_path / "results"

    be.build(data, raw, out, res, embed_fn=fake_embed)
    be.build(data, raw, out, res, embed_fn=fake_embed)  # second run reuses dense/

    items = read_models(EvalItem, out / "eval_test.jsonl")
    assert items and all(i.ruling.text == "" and len(i.hits) == HITS_K for i in items)
    assert all(h.ruling.text == "" for h in items[0].hits)
    rag = [json.loads(x) for x in (out / "train_rag.jsonl").read_text().splitlines()]
    norag = [json.loads(x) for x in (out / "train_norag.jsonl").read_text().splitlines()]
    train = [json.loads(x) for x in (out / "train_rulings.jsonl").read_text().splitlines()]
    assert len(rag) == len(norag) == len(train)
    assert [r["target"] for r in rag] == [r["target"] for r in norag] == [r["hts10"] for r in train]
    assert all("Similar past rulings" not in r["prompt"] for r in norag)
    assert any("Similar past rulings" in r["prompt"] for r in rag)
    assert all(r["prompt"].count("\n- ") <= EVIDENCE_K for r in rag)
    first = rag[[r["ruling_id"] for r in train].index("R000")]["prompt"]
    assert "\n- " + rulings[0].hts10 + " | " + rulings[0].description not in first  # twin not shown
    codes = (out / "codes.txt").read_text().split()
    assert codes == sorted(codes) and "0101300000" in codes
    d = json.loads((res / "dedupe.json").read_text())
    assert set(d["test_near_duplicates_in_train"]) == {"0.5", "0.6", "0.8"}
    assert set(d["hybrid_recall_at_hits_k"]["by_split_and_level"]["test"]) == {"2", "4", "6", "8", "10"}
