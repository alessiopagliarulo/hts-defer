import importlib.util
import math
from pathlib import Path

import pytest

from hts_defer.eval.experiment import EVIDENCE_K, EvalItem, RawPred, read_models
from hts_defer.schema import Hit, Ruling
from hts_defer.train.beam import BeamClassifier, clean_beams, make_allowed_fn, train_max_len
from hts_defer.train.codes import CodeTrie
from hts_defer.train.formatting import build_prompt

CODES = ["8518300090", "8518220000", "7318150000"]
DIGITS = {d: 100 + int(d) for d in "0123456789"}  # fake tokenizer ids
EOS, PROMPT = 2, [7, 7, 7]


def ids(s):
    return PROMPT + [DIGITS[d] for d in s]


def hits(n):
    return [Hit(ruling=Ruling(ruling_id=f"r{i}", description=f"thing {i}", hts10=CODES[i % 3]),
                score=1.0) for i in range(n)]


def test_allowed_fn_follows_trie_then_eos():
    f = make_allowed_fn(CodeTrie(CODES), DIGITS, EOS, len(PROMPT))
    assert f(0, PROMPT) == [DIGITS["7"], DIGITS["8"]]
    assert f(0, ids("851")) == [DIGITS["8"]]
    assert f(0, ids("8518")) == [DIGITS["2"], DIGITS["3"]]
    assert f(0, ids("8518300090")) == [EOS]  # full code: only EOS
    assert f(0, ids("9")) == [EOS]  # off the trie (dead beam): never an empty list
    assert f(0, ids("8518300090") + [EOS, EOS]) == [EOS]  # finished beam


def test_clean_beams_drops_invalid_dedupes_sorts():
    trie = CodeTrie(CODES)
    out = clean_beams(["7318150000", "8518300090", "999", "8518300090", "8518220000"],
                      [-3.0, -1.0, -0.1, -2.0, -math.inf], trie)
    assert out == [("8518300090", -1.0), ("7318150000", -3.0)]


def test_beam_classifier_softmax_temperature_and_evidence():
    seen = []

    def beam_fn(prompts):
        seen.extend(prompts)
        return [[("8518300090", -1.0), ("8518220000", -3.0)] for _ in prompts]

    h = hits(5)
    sharp = BeamClassifier(beam_fn, temperature=0.5).predict("earbuds", h)
    flat = BeamClassifier(beam_fn, temperature=100).predict("earbuds", h)
    assert seen[0] == build_prompt("earbuds", h[:EVIDENCE_K])
    assert sharp.cited_ruling_ids == [x.ruling.ruling_id for x in h[:EVIDENCE_K]]
    assert sharp.candidates[0].hts10 == "8518300090"
    assert abs(sum(c.prob for c in sharp.candidates) - 1) < 1e-9
    assert sharp.candidates[0].prob > flat.candidates[0].prob
    p = math.exp(-1 / 0.5) / (math.exp(-1 / 0.5) + math.exp(-3 / 0.5))
    assert abs(sharp.candidates[0].prob - p) < 1e-9

    nor = BeamClassifier(beam_fn, with_evidence=False).predict("earbuds", h)
    assert seen[-1] == build_prompt("earbuds") and nor.cited_ruling_ids == []


def test_beam_classifier_empty_and_bad_temperature():
    assert BeamClassifier(lambda ps: [[] for _ in ps]).predict("x", []).candidates == []
    with pytest.raises(ValueError):
        BeamClassifier(lambda ps: [], temperature=0)


def test_train_max_len(tmp_path):
    assert train_max_len(tmp_path) == 1024
    (tmp_path / "train_config.json").write_text('{"max_len": 512}')
    assert train_max_len(tmp_path) == 512


def _infer():
    path = Path(__file__).parents[2] / "scripts" / "infer_lora.py"
    spec = importlib.util.spec_from_file_location("infer_lora", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_infer_run_split_writes_rawpreds_and_resumes(tmp_path):
    mod = _infer()
    items = [EvalItem(split="test", ruling=Ruling(ruling_id=f"q{i}", description=f"prod {i}",
                                                  hts10=CODES[i % 3]),
                      gold_padded=i == 1, hits=hits(5)) for i in range(5)]
    calls = []

    def beam_fn(prompts):
        calls.append(prompts)
        return [[(CODES[0], -0.5), (CODES[1], -2.0)] for _ in prompts]

    out = tmp_path / "raw" / "lora-rag_test.jsonl"
    r = mod.run_split(beam_fn, items[:3], out, "lora-rag", True, batch_size=2)
    assert r["done"] == 3 and [len(c) for c in calls] == [2, 1]
    out.write_text(out.read_text() + '{"arm": "lora-rag", "spl')  # torn line from a kill
    calls.clear()
    r = mod.run_split(beam_fn, items, out, "lora-rag", True, batch_size=2)
    assert r["skipped"] == 3 and r["done"] == 2 and [len(c) for c in calls] == [2]
    preds = read_models(RawPred, out)
    assert [p.ruling_id for p in preds] == [f"q{i}" for i in range(5)]
    p = preds[1]
    assert p.score_kind == "loglik" and p.gold == CODES[1] and p.gold_padded
    assert p.candidates == [(CODES[0], -0.5), (CODES[1], -2.0)] and p.latency_ms >= 0
    assert p.cited_ruling_ids == ["r0", "r1", "r2"]
    assert calls[0][0] == build_prompt("prod 3", items[3].hits[:EVIDENCE_K])

    out2 = tmp_path / "raw" / "lora-norag_test.jsonl"
    calls.clear()
    mod.run_split(beam_fn, items[:1], out2, "lora-norag", False)
    assert calls[0][0] == build_prompt("prod 0") and read_models(RawPred, out2)[0].cited_ruling_ids == []
