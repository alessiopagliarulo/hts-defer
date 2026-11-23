import pytest

from hts_defer.schema import prefix


def test_prefix():
    assert prefix("8518220000", 6) == "851822"
    with pytest.raises(ValueError):
        prefix("8518220000", 5)
