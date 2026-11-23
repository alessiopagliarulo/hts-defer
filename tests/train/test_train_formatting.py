import pytest

from hts_defer.schema import Hit, Ruling
from hts_defer.train.formatting import build_example, build_prompt, build_target, training_evidence


def R(i, desc="a steel bolt", code="7318150000"):
    return Ruling(ruling_id=i, description=desc, hts10=code)


def H(r):
    return Hit(ruling=r, score=1.0)


def test_deterministic_and_no_evidence_block_without_hits():
    assert build_prompt("a  bolt") == build_prompt("a bolt")
    assert "Similar past rulings" not in build_prompt("a bolt")
    assert "Similar past rulings" not in build_prompt("a bolt", [])
    assert build_prompt("a bolt").endswith("HTS code:\n")


def test_train_inference_parity():
    r, other = R("A", "a bolt"), R("B", "a nut", "7318160000")
    prompt, target = build_example(r, [H(other)])
    assert prompt == build_prompt("a bolt", [H(other)])
    assert target == "7318150000"


def test_evidence_excludes_the_ruling_itself():
    r, other = R("A", "UNIQUE-SELF-TEXT"), R("B", "a nut", "7318160000")
    assert [h.ruling.ruling_id for h in training_evidence(r, [H(r), H(other)])] == ["B"]
    prompt, _ = build_example(r, [H(r), H(other)])
    assert prompt.count("UNIQUE-SELF-TEXT") == 1  # only as the product, not as evidence
    assert "7318160000" in prompt


def test_budget_truncates_evidence():
    hits = [H(R(str(i), "x" * 100, "7318150000")) for i in range(50)]
    p = build_prompt("a bolt", hits, budget=500)
    assert 0 < p.count("- 7318150000 |") <= 5
    assert "Product: a bolt" in p


def test_target_validation():
    with pytest.raises(ValueError):
        build_target("8518.22")
