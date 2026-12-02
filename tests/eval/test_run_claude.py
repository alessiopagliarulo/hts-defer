import importlib.util
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx
import pytest

from hts_defer.eval.baselines import BudgetExceeded, Prices
from hts_defer.eval.experiment import EvalItem, RawPred, read_models, write_models
from hts_defer.schema import Hit, Ruling

spec = importlib.util.spec_from_file_location(
    "run_claude", Path(__file__).parents[2] / "scripts/run_claude.py"
)
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

PRICES = Prices(input_per_mtok=1000.0, output_per_mtok=1000.0)  # test numbers: a call costs $0.015
REPLY = '{"candidates": [{"hts10": "8518220000", "confidence": 1}], "cited_ruling_ids": ["H1"]}'


def item(i: int) -> EvalItem:
    hit = Hit(ruling=Ruling(ruling_id="H1", description="speaker", hts10="8518220000"), score=1.0)
    r = Ruling(ruling_id=f"R{i}", description="a speaker", hts10="8518220000")
    return EvalItem(split="test", ruling=r, gold_padded=False, hits=[hit])


class FakeClient:
    def __init__(self, fail_first=0):
        self.messages, self.calls, self.fail_first = self, 0, fail_first

    def create(self, **kw):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "http://x"))
        return SimpleNamespace(
            content=[SimpleNamespace(text=REPLY)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(rc.time, "sleep", lambda s: None)


def test_output_shape(tmp_path):
    out = tmp_path / "claude-rag_test.jsonl"
    spent = rc.run(FakeClient(), [item(1)], out, "m", PRICES, cap_usd=100)
    (r,) = read_models(RawPred, out)
    assert (r.arm, r.split, r.ruling_id, r.gold) == ("claude-rag", "test", "R1", "8518220000")
    assert r.score_kind == "prob" and r.candidates == [("8518220000", 1.0)]
    assert r.cited_ruling_ids == ["H1"] and r.latency_ms >= 0
    assert r.cost_usd == pytest.approx(0.015) and spent == pytest.approx(0.015)


def test_resume_skips_done(tmp_path):
    out = tmp_path / "o.jsonl"
    items = [item(i) for i in range(3)]
    rc.run(FakeClient(), items, out, "m", PRICES, cap_usd=100, limit=1)
    client = FakeClient()
    spent = rc.run(client, items, out, "m", PRICES, cap_usd=100)
    assert client.calls == 2
    assert [r.ruling_id for r in read_models(RawPred, out)] == ["R0", "R1", "R2"]
    assert spent == pytest.approx(0.045)


def test_cap_is_cumulative_across_restarts(tmp_path):
    prior = RawPred(arm="claude-rag", split="test", ruling_id="R0", gold="8518220000",
                    gold_padded=False, candidates=[], score_kind="prob", cost_usd=100.0)
    out = tmp_path / "o.jsonl"
    write_models([prior], out)
    client = FakeClient()
    with pytest.raises(BudgetExceeded):  # a fresh run would pass this cap
        rc.run(client, [item(0), item(1)], out, "m", PRICES, cap_usd=100.5)
    assert client.calls == 0
    rc.run(FakeClient(), [item(1)], tmp_path / "fresh.jsonl", "m", PRICES, cap_usd=100.5)


def test_retries_retryable_error(tmp_path):
    client = FakeClient(fail_first=3)
    rc.run(client, [item(1)], tmp_path / "o.jsonl", "m", PRICES, cap_usd=100)
    assert client.calls == 4


def test_gives_up_after_four_tries(tmp_path):
    client = FakeClient(fail_first=4)
    with pytest.raises(anthropic.APIConnectionError):
        rc.run(client, [item(1)], tmp_path / "o.jsonl", "m", PRICES, cap_usd=100)
    assert client.calls == 4


def test_other_errors_stop_at_once(tmp_path):
    class Boom(FakeClient):
        def create(self, **kw):
            self.calls += 1
            raise ValueError("bad")

    boom = Boom()
    with pytest.raises(ValueError):
        rc.run(boom, [item(1)], tmp_path / "o.jsonl", "m", PRICES, cap_usd=100)
    assert boom.calls == 1
