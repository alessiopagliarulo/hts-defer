import json
from types import SimpleNamespace

import pytest

from hts_defer.eval.baselines import BudgetExceeded, ClaudeClassifier, Prices, SpendCap
from hts_defer.eval.report import summarize, write_results
from hts_defer.schema import Hit, Ruling

PRICES = Prices(input_per_mtok=1.0, output_per_mtok=5.0)  # test numbers, not real prices


class FakeClient:
    def __init__(self, text, in_tok=1000, out_tok=100):
        self.text, self.in_tok, self.out_tok, self.calls = text, in_tok, out_tok, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(
            content=[SimpleNamespace(text=self.text)],
            usage=SimpleNamespace(input_tokens=self.in_tok, output_tokens=self.out_tok),
        )


def clf(text, cap=1.0, **kw):
    return ClaudeClassifier(FakeClient(text, **kw), "some-model", PRICES, SpendCap(cap))


GOOD = (
    'Sure:\n```json\n{"candidates": [{"hts10": "8518.22.0000", "confidence": 3},'
    ' {"hts10": "8518210000", "confidence": 1}], "cited_ruling_ids": ["R1", "ZZ"]}\n```'
)
HITS = [Hit(ruling=Ruling(ruling_id="R1", description="speaker", hts10="8518220000"), score=1.0)]


def test_parse_normalises_and_cites_only_known_ids():
    c = clf(GOOD)
    p = c.predict("a speaker", HITS)
    assert [x.hts10 for x in p.candidates] == ["8518220000", "8518210000"]
    assert [x.prob for x in p.candidates] == pytest.approx([0.75, 0.25])
    assert p.cited_ruling_ids == ["R1"]
    assert "R1 | 8518220000" in c.client.calls[0]["messages"][0]["content"]
    assert c.client.calls[0]["model"] == "some-model"


def test_malformed_codes_dropped_and_garbage_gives_empty():
    bad = '{"candidates": [{"hts10": "12345", "confidence": 0.9}, {"hts10": "8518220000", "confidence": "x"},' \
          ' {"hts10": "8518220000", "confidence": 0.5}, "junk"]}'
    assert [x.hts10 for x in clf(bad).predict("d", []).candidates] == ["8518220000"]
    for text in ["no json here", "{broken", "[1,2]", '{"candidates": "nope"}', ""]:
        assert clf(text).predict("d", []).candidates == []


def test_cost_and_latency_recorded_and_accumulated():
    c = clf(GOOD, in_tok=1000, out_tok=100)
    p = c.predict("d", [])
    assert p.cost_usd == pytest.approx((1000 * 1.0 + 100 * 5.0) / 1e6)
    assert p.latency_ms >= 0
    c.predict("d", [])
    assert c.cap.spent_usd == pytest.approx(2 * p.cost_usd)


def test_spend_cap_blocks_before_call():
    c = clf(GOOD, cap=0.0001)  # worst case (600 output tokens = $0.003) exceeds this
    with pytest.raises(BudgetExceeded):
        c.predict("d", [])
    assert c.client.calls == []


def test_spend_cap_requires_value():
    with pytest.raises(TypeError):
        SpendCap()


def test_report_summary_and_files(tmp_path):
    c = clf(GOOD)
    gold = ["8518220000", "8518210000"]
    res = summarize("claude", gold, [c.predict("d", []) for _ in gold], n_boot=100)
    assert res["accuracy"]["10"]["acc"] == 0.5 and res["accuracy"]["2"]["acc"] == 1.0
    assert res["cost_per_1k_usd"] == pytest.approx(1.5)  # $0.0015 per item
    table = write_results([res], tmp_path / "results")
    assert table.startswith("| System") and "claude" in table
    assert json.loads((tmp_path / "results" / "claude.json").read_text())["n"] == 2
    assert (tmp_path / "results" / "results.md").exists()
