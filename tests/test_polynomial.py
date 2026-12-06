import pytest
from math333 import horner


def test_horner():
    assert horner([2, -6, 2, -1], 3) == 5
    assert horner([4], 100) == 4
    assert horner([1, 0, 1], 1j) == 0


def test_empty():
    with pytest.raises(ValueError):
        horner([], 1)
