import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hts_defer.schema import Candidate, Hit, Prediction, Ruling
from hts_defer.serve.app import create_app
from hts_defer.serve.stubs import StubClassifier, StubRetriever, threshold_decide


@pytest.fixture
def client():
    return TestClient(create_app(StubRetriever(), StubClassifier(), threshold_decide))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_classify_happy_path(client):
    r = client.post("/classify", json={"description": "wireless bluetooth earbuds with charging case"})
    assert r.status_code == 200
    d = r.json()
    assert d["code"] == "8518300090" and len(d["code"]) == 10
    assert d["decision"] == "auto"
    assert 1 <= len(d["candidates"]) <= 5
    assert d["candidates"][0]["hts10"] == d["code"]
    assert d["latency_ms"] >= 0


def test_cited_rulings_present(client):
    d = client.post("/classify", json={"description": "ceramic coffee mug"}).json()
    top = [h.ruling.ruling_id for h in StubRetriever().search("ceramic coffee mug", k=3)]
    assert top[0] == "NY-STUB-5"
    assert [c["id"] for c in d["cited_rulings"]] == top
    assert all(c["id"] and c["description"] for c in d["cited_rulings"])


def test_vague_input_goes_to_broker(client):
    d = client.post("/classify", json={"description": "thing"}).json()
    assert d["decision"] == "defer"


@pytest.mark.parametrize("body", [{}, {"description": ""}, {"description": "x" * 2001},
                                  {"description": 5}, {"description": "   "}])
def test_validation_errors(client, body):
    assert client.post("/classify", json=body).status_code in (400, 422)


def test_decision_routing_follows_decide_fn():
    for verdict in ("auto", "defer"):
        app = create_app(StubRetriever(), StubClassifier(), lambda p, v=verdict: v)
        d = TestClient(app).post("/classify", json={"description": "mug"}).json()
        assert d["decision"] == verdict


def test_threshold_decide():
    def p(x):
        return Prediction(candidates=[Candidate(hts10="1" * 10, prob=x)])
    assert threshold_decide(p(0.7)) == "auto"
    assert threshold_decide(p(0.69)) == "defer"


def test_errors_do_not_leak_traceback():
    class Boom:
        def search(self, query, k=10):
            raise RuntimeError("secret internal path /srv/x")
    app = create_app(Boom(), StubClassifier(), threshold_decide)
    r = TestClient(app, raise_server_exceptions=False).post("/classify", json={"description": "a"})
    assert r.status_code == 500
    assert "secret" not in r.text and "Traceback" not in r.text


def test_cited_ids_unknown_to_retriever_are_dropped():
    class C:
        def predict(self, description, hits):
            return Prediction(candidates=[Candidate(hts10="1" * 10, prob=1.0)],
                              cited_ruling_ids=["nope", hits[0].ruling.ruling_id])
    class R:
        def search(self, query, k=10):
            return [Hit(ruling=Ruling(ruling_id="r1", description="d", hts10="1" * 10), score=1.0)]
    d = TestClient(create_app(R(), C(), threshold_decide)).post(
        "/classify", json={"description": "a"}).json()
    assert [c["id"] for c in d["cited_rulings"]] == ["r1"]


def test_demo_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "AUTO-FILE" in r.text and "SEND TO BROKER" in r.text
    assert 'src="http' not in r.text  # no external CDN


def _loadtest():
    path = Path(__file__).parents[2] / "scripts" / "loadtest.py"
    spec = importlib.util.spec_from_file_location("loadtest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_percentile():
    pct = _loadtest().percentile
    xs = list(range(1, 101))
    assert (pct(xs, 50), pct(xs, 95), pct(xs, 99), pct(xs, 100)) == (50, 95, 99, 100)
    assert pct([3.0], 99) == 3.0 and pct([], 50) == 0.0
    assert pct([5, 1, 3], 50) == 3  # unsorted input


def test_oversized_body_rejected_before_parsing(client):
    r = client.post("/classify", content=b"x" * 20_000, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_body_without_length_rejected(client):
    r = client.post("/classify", content=iter([b'{"description": "speaker"}']),
                    headers={"content-type": "application/json"})
    assert r.status_code == 411
