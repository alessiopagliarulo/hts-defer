import importlib.util
import json
from pathlib import Path

import numpy as np

from hts_defer.eval.experiment import RawPred, write_models

spec = importlib.util.spec_from_file_location(
    "make_report", Path(__file__).resolve().parents[2] / "scripts" / "make_report.py"
)
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

CODES = [f"{i:04d}{i % 7:02d}0000" for i in range(1000, 1012)]


def raws(arm, split, n, kind, seed, strong=0.95):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        gold = CODES[i % len(CODES)]
        others = [c for c in CODES if c != gold]
        top = gold if rng.random() < strong else others[int(rng.integers(len(others)))]
        cands = [top, *others[:3]] if top == gold else [top, gold, *others[:2]]
        cands = list(dict.fromkeys(cands))
        if kind == "prob":
            s = list(np.array([0.6, 0.2, 0.1, 0.1][: len(cands)]) / sum([0.6, 0.2, 0.1, 0.1][: len(cands)]))
        else:
            s = [-1.0 - 3 * j - float(rng.random()) for j in range(len(cands))]
        out.append(RawPred(arm=arm, split=split, ruling_id=f"{split}-{i}", gold=gold,
                           gold_padded=i % 4 == 0, candidates=list(zip(cands, s, strict=True)),
                           score_kind=kind, latency_ms=10.0 + i % 5, cost_usd=0.001))
    return out


def setup(tmp_path, test_seed=3):
    raw = tmp_path / "raw"
    for arm, kind in (("bm25-vote", "prob"), ("lora-rag", "loglik"), ("lora-norag", "loglik")):
        for split, n in (("cal_temp", 120), ("cal_gate", 300), ("test", 80)):
            seed = (test_seed if split == "test" else 1) + len(arm)
            write_models(raws(arm, split, n, kind, seed), raw / f"{arm}_{split}.jsonl")
    res = tmp_path / "results"
    res.mkdir(parents=True)
    (res / "dedupe.json").write_text(json.dumps({"test_near_duplicates_in_train": {
        "0.5": {"count": 2, "ruling_ids": ["test-0", "test-1"]},
        "0.6": {"count": 1, "ruling_ids": ["test-0"]}, "0.8": {"count": 0, "ruling_ids": []}}}))
    (res / "loadtest_gpu.json").write_text(json.dumps(
        {"name": "lora gpu", "p50_ms": 120.0, "p95_ms": 300.0, "rps": 9.5, "usd_per_1k_items": 0.12}))
    readme = tmp_path / "README.md"
    readme.write_text("# Title\n\nintro\n\n<!-- results:start -->\nold\n<!-- results:end -->\n\nfooter\n")
    return raw, res, readme


def run(tmp_path, **kw):
    raw, res, readme = setup(tmp_path, **kw)
    mr.main(["--raw-dir", str(raw), "--results-dir", str(res), "--readme", str(readme)])
    return res, readme


def no_nan(txt: str):
    return json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_end_to_end(tmp_path, capsys):
    res, readme = run(tmp_path)
    for f in ("bm25-vote", "lora-rag", "lora-norag", "handoff", "paired", "cost"):
        no_nan((res / f"{f}.json").read_text())
    assert not (res / "claude-rag.json").exists()  # missing arm is skipped
    lora = json.loads((res / "lora-rag.json").read_text())
    assert lora["n"] == 80 and lora["score_kind"] == "loglik"
    assert lora["acc10_unpadded_gold"]["n"] + lora["acc10_padded_gold"]["n"] == 80
    assert lora["recall_ceiling"]["10"] >= lora["accuracy"]["10"]["acc"]
    assert lora["no_near_dup_0.5"]["acc10"]["n"] == 78 and lora["no_near_dup_0.6"]["acc10"]["n"] == 79
    hand = json.loads((res / "handoff.json").read_text())
    assert len(hand["lora-rag"]) == 9 and hand["lora-rag"][0]["wording"].startswith("empirically checked")
    hier = [h for h in hand["lora-rag"] if h["mode"] == "hierarchical"]
    assert [h["alpha"] for h in hier] == [0.1, 0.05, 0.01] and set(hier[0]["per_level"]) == {"10", "8", "6", "4"}
    assert sum(d["n_auto"] for d in hier[0]["per_level"].values()) == hier[0]["n_auto"]
    cost = no_nan((res / "cost.json").read_text())["lora-rag"]
    assert sum(o["cheapest"] for o in cost["options"]) == 1
    assert cost["options"][0]["option"] == "defer everything" and cost["options"][0]["deferred"] == 1000
    cheapest = next(o for o in cost["options"] if o["cheapest"])
    assert cheapest["cost"] == min(o["cost"] for o in cost["options"])
    assert len(cost["sensitivity"]) == 9 and cost["cost_wrong"]["sources"] is not None
    paired = json.loads((res / "paired.json").read_text())
    assert paired[0]["a"] == "lora-rag" and paired[0]["b"] == "lora-norag" and "mcnemar" in paired[0]["10"]
    text = readme.read_text()
    assert text.startswith("# Title\n\nintro\n\n<!-- results:start -->")
    assert text.endswith("<!-- results:end -->\n\nfooter\n") and "\nold\n" not in text
    assert "Hierarchical hand-off" in text
    assert "ATLAS (published, random split, not comparable)" in text and "lora gpu" in text
    assert (res / "results.md").read_text() in text
    print(text)


def test_deterministic(tmp_path):
    res, readme = run(tmp_path)
    first = {p.name: p.read_text() for p in res.glob("*.json")} | {"README": readme.read_text()}
    raw = tmp_path / "raw"
    mr.main(["--raw-dir", str(raw), "--results-dir", str(res), "--readme", str(readme)])
    assert first == {p.name: p.read_text() for p in res.glob("*.json")} | {"README": readme.read_text()}


VALIDITY = {"split": "test", "n": 80, "categories": {
    "valid10": {"label": "Valid at 10 digits", "n": 60, "ruling_ids": [f"test-{i}" for i in range(60)]},
    "padded_valid8": {"label": "Padded, 8-digit line valid", "n": 0, "ruling_ids": []},
    "retired10_valid8": {"label": "Retired at 10, 8 valid", "n": 15, "ruling_ids": [f"test-{i}" for i in range(60, 75)]},
    "retired8": {"label": "Retired at 8 digits", "n": 5, "ruling_ids": [f"test-{i}" for i in range(75, 80)]},
}}


def test_gold_validity_section(tmp_path):
    raw, res, readme = setup(tmp_path)
    (res / "gold_validity.json").write_text(json.dumps(VALIDITY))
    mr.main(["--raw-dir", str(raw), "--results-dir", str(res), "--readme", str(readme)])
    lora = no_nan((res / "lora-rag.json").read_text())
    by = lora["by_gold_validity"]
    assert list(by) == list(VALIDITY["categories"])
    assert [by[c]["acc10"]["n"] for c in by] == [60, 0, 15, 5]
    assert by["valid10"]["acc8"]["n"] == 60 and by["padded_valid8"]["acc10"]["acc"] is None
    assert by["retired8"]["label"] == "Retired at 8 digits"
    text = readme.read_text()
    assert "### Accuracy by whether the gold code is in the current schedule" in text
    assert "still be the right answer for its ruling date" in text
    assert "| lora-rag | Retired at 10, 8 valid | 15 |" in text


def test_no_gold_validity_leaves_output_unchanged(tmp_path):
    res_a, readme_a = run(tmp_path / "a")
    raw, res_b, readme_b = setup(tmp_path / "b")
    (res_b / "gold_validity.json").write_text(json.dumps(VALIDITY))
    mr.main(["--raw-dir", str(raw), "--results-dir", str(res_b), "--readme", str(readme_b)])
    assert "gold code is in the current schedule" not in readme_a.read_text()
    assert "by_gold_validity" not in json.loads((res_a / "lora-rag.json").read_text())
    # removing the section from the with-file output gives back the without-file output exactly
    lora_b = json.loads((res_b / "lora-rag.json").read_text())
    del lora_b["by_gold_validity"]
    assert json.dumps(lora_b, indent=2) + "\n" == (res_a / "lora-rag.json").read_text()
    md_a, md_b = (res_a / "results.md").read_text(), (res_b / "results.md").read_text()
    head = "### Accuracy by whether the gold code is in the current schedule"
    start = md_b.index(head)
    end = md_b.index("### ", start + len(head))
    assert md_b[:start] + md_b[end:] == md_a


def test_temperature_uses_cal_temp_only(tmp_path):
    res1, _ = run(tmp_path / "a", test_seed=3)
    res2, _ = run(tmp_path / "b", test_seed=99)
    t1 = json.loads((res1 / "lora-rag.json").read_text())["temperature"]
    t2 = json.loads((res2 / "lora-rag.json").read_text())["temperature"]
    assert t1 == t2
    assert json.loads((res1 / "bm25-vote.json").read_text())["temperature"] == 1.0
    # changing cal_temp does change it
    cal = mr.load(tmp_path / "a" / "raw", "lora-rag", "cal_temp")
    flat = [r.model_copy(update={"candidates": [(c, s * 5) for c, s in r.candidates]}) for r in cal]
    assert mr.fit_temperature(flat) != mr.fit_temperature(cal)


def test_stale_gold_validity_is_skipped_not_silently_empty(tmp_path, capsys):
    raw, res, readme = setup(tmp_path)
    (res / "gold_validity.json").write_text(json.dumps({"n": 1, "categories": {
        "valid10": {"label": "Valid at 10 digits", "ruling_ids": ["not-a-test-id"]}}}))
    mr.main(["--raw-dir", str(raw), "--results-dir", str(res), "--readme", str(readme)])
    assert "by_gold_validity" not in json.loads((res / "lora-rag.json").read_text())
    assert "missing from gold_validity.json" in capsys.readouterr().out
