from hts_defer.train.codes import CodeTrie

CODES = ["7318150000", "7318150020", "7318160000", "7318290000", "8518220000"]


def test_valid_next_digits():
    t = CodeTrie(CODES)
    assert t.valid_next_digits("") == ["7", "8"]
    assert t.valid_next_digits("7318") == ["1", "2"]
    assert t.valid_next_digits("73181") == ["5", "6"]
    assert t.valid_next_digits("9") == []
    assert t.valid_next_digits("8518220000") == []


def test_contains():
    t = CodeTrie(CODES)
    assert "7318150000" in t and "7318150" not in t and "1234567890" not in t


def test_candidates_hits_first_then_siblings_capped():
    t = CodeTrie(CODES)
    got = t.candidate_codes(["8518220000", "7318150000"], k=10)
    assert got == ["8518220000", "7318150000", "7318150020"]  # sibling shares 6-digit prefix
    assert t.candidate_codes(["8518220000", "7318150000"], k=2) == got[:2]
    assert t.candidate_codes(["7318150000"], k=1) == ["7318150000"]


def test_candidates_drop_unknown_and_dedupe():
    t = CodeTrie(CODES)
    got = t.candidate_codes(["0000000000", "7318290000", "7318290000"], k=5)
    assert got == ["7318290000"]
    assert t.candidate_codes([], k=5) == []
