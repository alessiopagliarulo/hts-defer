import importlib.util
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hts_defer.eval.experiment import EVIDENCE_K
from hts_defer.retrieval import DenseRetriever
from hts_defer.schema import Ruling
from hts_defer.serve import real

RULINGS = [Ruling(ruling_id=f"r{i}", description=d, hts10=c) for i, (d, c) in enumerate([
    ("wireless bluetooth earbuds", "8518300090"), ("steel hex bolt", "7318150000"),
    ("bluetooth speaker", "8518220000"), ("cotton t-shirt", "6109100012"),
    ("ceramic mug", "6912004800")])]


def fake_embed(texts):
    return np.array([[len(t), t.count("e") + 1.0, 1.0] for t in texts], dtype=np.float32)


@pytest.fixture
def exp(tmp_path, monkeypatch):
    (tmp_path / "train_rulings.jsonl").write_text("\n".join(r.model_dump_json() for r in RULINGS))
    (tmp_path / "codes.txt").write_text("\n".join(r.hts10 for r in RULINGS) + "\n")
    DenseRetriever(RULINGS, fake_embed).save(tmp_path / "dense")
    monkeypatch.setattr(real, "sentence_transformer_embedder", lambda name: fake_embed)
    prompts = []

    def fake_make(model_dir, trie, width=10):
        assert "8518300090" in trie and width == 4

        def beam(ps):
            prompts.extend(ps)
            return [[("8518300090", -0.1), ("8518220000", -3.0)] for _ in ps]
        return beam

    monkeypatch.setattr(real, "make_hf_beam_fn", fake_make)
    return tmp_path, prompts


@pytest.mark.parametrize("tau,decision", [(0.5, "auto"), (0.99, "defer")])
def test_build_real_app_wiring(exp, tau, decision):
    d, prompts = exp
    app = real.build_real_app(d, "out/lora-rag", tau=tau, level=10, width=4, temperature=1.0)
    r = TestClient(app).post("/classify", json={"description": "bluetooth earbuds"}).json()
    assert r["code"] == "8518300090" and r["decision"] == decision
    assert len(r["cited_rulings"]) == EVIDENCE_K  # create_app passes at least EVIDENCE_K hits
    assert prompts[-1].count("\n- ") == EVIDENCE_K  # evidence is in the prompt


def test_gate_level_sums_probs_by_prefix(exp):
    d, _ = exp
    # both beams share heading 8518, so at level 4 the top-1 prob is 1.0
    app = real.build_real_app(d, "m", tau=0.999, level=4, width=4, temperature=1.0)
    r = TestClient(app).post("/classify", json={"description": "earbuds"}).json()
    assert r["decision"] == "auto"


def test_main_switches_on_model_dir(monkeypatch):
    import hts_defer.serve.__main__ as m

    monkeypatch.delenv("MODEL_DIR", raising=False)
    assert TestClient(m.make_app()).get("/health").status_code == 200
    monkeypatch.setenv("MODEL_DIR", "out/lora-rag")
    monkeypatch.delenv("TAU", raising=False)
    with pytest.raises(SystemExit, match="TAU"):
        m.make_app()
    got = {}
    monkeypatch.setenv("TAU", "0.8")
    monkeypatch.setenv("TEMPERATURE", "2.5")
    monkeypatch.setattr(real, "build_real_app", lambda *a: got.setdefault("args", a))
    m.make_app()
    assert got["args"] == ("data/exp", "out/lora-rag", 0.8, 10, 10, 2.5)


def _loadtest():
    path = Path(__file__).parents[2] / "scripts" / "loadtest.py"
    spec = importlib.util.spec_from_file_location("loadtest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_loadtest_cost():
    r = _loadtest().add_cost({"rps": 2.0, "requests": 10, "errors": 0}, 0.8)
    assert r["usd_per_hour"] == 0.8 and abs(r["usd_per_1k_items"] - 0.8 / 7200 * 1000) < 1e-12
    # failed requests are not served items: half failing doubles the cost per item
    r = _loadtest().add_cost({"rps": 2.0, "requests": 10, "errors": 5}, 0.8)
    assert abs(r["usd_per_1k_items"] - 0.8 / 3600 * 1000) < 1e-12
    assert _loadtest().add_cost({"rps": 0.0, "requests": 0, "errors": 0}, 0.8)["usd_per_1k_items"] is None
