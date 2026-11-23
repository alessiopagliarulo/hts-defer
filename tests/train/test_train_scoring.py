import pytest

from hts_defer.schema import Hit, Ruling
from hts_defer.train.codes import CodeTrie
from hts_defer.train.formatting import build_prompt
from hts_defer.train.scoring import HFClassifier

CODES = ["7318150000", "7318150020", "7318160000", "7318290000", "8518220000"]
HITS = [
    Hit(ruling=Ruling(ruling_id="r1", description="bolt", hts10="7318150000"), score=2.0),
    Hit(ruling=Ruling(ruling_id="r2", description="nut", hts10="7318160000"), score=1.0),
]


def fake(prompt, cands):
    fake.prompts.append(prompt)
    return [-float(i) * 2 for i in range(len(cands))][::-1]  # arbitrary, unsorted scores


fake.prompts = []


def clf(**kw):
    return HFClassifier(fake, CodeTrie(CODES), **kw)


def test_prediction_shape():
    p = clf(k=10).predict("a bolt", HITS)
    probs = [c.prob for c in p.candidates]
    assert sum(probs) == pytest.approx(1.0)
    assert probs == sorted(probs, reverse=True)
    assert {c.hts10 for c in p.candidates} == {"7318150000", "7318150020", "7318160000"}
    assert p.cited_ruling_ids == ["r1", "r2"]
    assert p.latency_ms >= 0
    assert fake.prompts[-1] == build_prompt("a bolt", HITS)


def test_temperature_changes_sharpness():
    cold = clf(temperature=0.5).predict("a bolt", HITS).candidates[0].prob
    hot = clf(temperature=5.0).predict("a bolt", HITS).candidates[0].prob
    assert cold > hot


def test_no_candidates_and_bad_temperature():
    assert clf().predict("x", []).candidates == []
    with pytest.raises(ValueError):
        clf(temperature=0)
