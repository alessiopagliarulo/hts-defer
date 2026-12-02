import pytest

from hts_defer.eval.stats import clopper_pearson, mcnemar_exact


def test_mcnemar_known_values():
    a = [True] * 1 + [False] * 9
    b = [False] * 1 + [True] * 9
    r = mcnemar_exact(a, b)
    assert (r["b"], r["c"], r["n"]) == (1, 9, 10)
    assert r["p_value"] == pytest.approx(2 * 11 / 1024)
    assert mcnemar_exact([True, False], [False, True])["p_value"] == 1.0
    assert mcnemar_exact([True] * 3, [True] * 3) == {"b": 0, "c": 0, "n": 0, "p_value": 1.0}
    assert mcnemar_exact([False] * 5, [True] * 5)["p_value"] == pytest.approx(0.0625)


def test_clopper_pearson_known_values():
    # scipy.stats.binomtest(k, n).proportion_ci(method="exact")
    lo, hi = clopper_pearson(5, 10)
    assert (lo, hi) == (pytest.approx(0.187086, abs=1e-4), pytest.approx(0.812914, abs=1e-4))
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.308498, abs=1e-4)
    lo, hi = clopper_pearson(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.691502, abs=1e-4)
    assert clopper_pearson(0, 0) == (0.0, 1.0)
