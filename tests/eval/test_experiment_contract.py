from hts_defer.eval.experiment import RawPred, read_models, to_prediction, write_models


def raw(kind, cands):
    return RawPred(arm="a", split="test", ruling_id="r", gold="1" * 10, gold_padded=False,
                   candidates=cands, score_kind=kind)


def test_loglik_softmax_with_temperature_and_roundtrip(tmp_path):
    r = raw("loglik", [("1" * 10, -1.0), ("2" * 10, -3.0)])
    sharp, flat = to_prediction(r, 0.5), to_prediction(r, 100.0)
    assert sharp.candidates[0].hts10 == "1" * 10 and sharp.candidates[0].prob > flat.candidates[0].prob
    assert abs(sum(c.prob for c in flat.candidates) - 1) < 1e-9
    write_models([r], tmp_path / "x.jsonl")
    assert read_models(RawPred, tmp_path / "x.jsonl") == [r]


def test_prob_kind_renormalizes_and_empty_is_empty():
    p = to_prediction(raw("prob", [("1" * 10, 2.0), ("2" * 10, 2.0)]))
    assert [c.prob for c in p.candidates] == [0.5, 0.5]
    assert to_prediction(raw("prob", [])).candidates == []
