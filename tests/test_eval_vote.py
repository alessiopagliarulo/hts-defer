from hts_defer.eval.vote import VoteClassifier, fit_temperature, vote_probs
from hts_defer.schema import Hit, Ruling


def hit(code, score):
    return Hit(ruling=Ruling(ruling_id=f"{code}{score}", description="d", hts10=code), score=score)


def test_probs_sum_to_one_and_top_wins():
    hits = [hit("1111111111", 10), hit("2222222222", 5), hit("1111111111", 4)]
    p = vote_probs(hits, 2.0)
    assert abs(sum(p.values()) - 1) < 1e-9 and max(p, key=p.get) == "1111111111"


def test_empty_hits_gives_no_candidates():
    assert VoteClassifier().predict("x", []).candidates == []


def test_fit_temperature_prefers_sharp_when_top_hit_is_right():
    lists = [[hit("1111111111", 10), hit("2222222222", 1)]] * 5
    assert fit_temperature(lists, ["1111111111"] * 5) == 0.5
