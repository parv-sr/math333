import numpy as np
import pytest
from math333 import lagrange, neville, divided_difference

DATA = [(1.0, 0.7651977), (1.3, 0.6200860), (1.6, 0.4554022), (1.9, 0.2818186), (2.2, 0.1103623)]


def test_lecture():
    p = divided_difference(DATA)
    assert p(1.5) == pytest.approx(0.5118200, abs=1e-7)
    assert lagrange(DATA, 1.5).value == pytest.approx(p(1.5))
    assert neville(DATA, 1.5).value == pytest.approx(p(1.5))
    assert p.coefficients == pytest.approx([0.7651977, -0.4837057, -0.1087339, 0.0658784, 0.0018251], abs=1e-7)
    assert np.isnan(p.table[0, 1])


@pytest.mark.parametrize("method", [lagrange, neville])
def test_nodes(method):
    for x, y in DATA:
        assert method(DATA, x).value == pytest.approx(y)
    assert method([(1, 7)], 9).value == 7
    with pytest.raises(ValueError):
        method([(1, 2), (1, 3)], 1)


def test_newton_nodes():
    p = divided_difference(DATA)
    for x, y in DATA:
        assert p(x) == pytest.approx(y)
    assert divided_difference([(1, 7)])(9) == 7
    with pytest.raises(ValueError):
        divided_difference([])


def test_show(capsys):
    divided_difference(DATA).show()
    neville(DATA, 1.5).show()
    lagrange(DATA, 1.5).show()
    out = capsys.readouterr().out
    assert "P(x)" in out and "P(1.5)" in out
