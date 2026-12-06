from math import cos, sin, exp
import pytest
from math333 import bisection, fixed_point, newton, secant, false_position, muller


def f(x: float) -> float:
    return cos(x) - x


def df(x: float) -> float:
    return -sin(x) - 1


@pytest.mark.parametrize("result", [
    bisection(f, 0, 1),
    fixed_point(cos, 0.5),
    newton(f, df, 0.5),
    secant(f, 0.5, 1),
    false_position(f, 0.5, 1)
])
def test_real_roots(result) -> None:
    assert result.converged
    assert result.root == pytest.approx(0.7390851332151607, abs=1e-6)
    assert result.iterations == len(result.history)
    assert result.history[-1].p == result.root


def test_original_bisection() -> None:
    def f(x: float) -> float:
        return exp(x) - 2 - cos(exp(x) - 2)

    result = bisection(f, 0.5, 1.5, tol=1e-8)
    assert result.converged
    assert abs(f(result.root)) < 1e-7
    assert result.history[-1].error <= 1e-8


def test_bisection_endpoint() -> None:
    result = bisection(lambda x: x - 1, 1, 2)
    assert result.root == 1
    assert result.iterations == 0


def test_bisection_invalid_interval() -> None:
    with pytest.raises(ValueError):
        bisection(lambda x: x**2 + 1, -1, 1)


def test_bisection_iteration_limit() -> None:
    result = bisection(lambda x: x**2 - 2, 1, 2, max_iter=1)
    assert not result.converged
    assert result.iterations == 1
    assert result.root == 1.5


def test_newton_zero_derivative() -> None:
    result = newton(lambda x: x**2 + 1, lambda x: 2*x, 0)
    assert not result.converged
    assert result.iterations == 0


def test_secant_zero_denominator() -> None:
    result = secant(lambda x: x**2 + 1, -1, 1)
    assert not result.converged


def test_muller_complex() -> None:
    result = muller(lambda x: x**2 + 1, -1, 0, 1)
    assert result.converged
    assert abs(result.root**2 + 1) < 1e-8


def test_muller_original() -> None:
    def f(x: complex) -> complex:
        return x**5 - 3*x**3 + 3.2234*x + 1

    for p0, p1, p2 in [(4.4, 4.5, 5.0), (0.0, 0.5, 1.0), (-2.0, -1.5, -1.0), (1.0, 1.5, 2.0)]:
        result = muller(f, p0, p1, p2)
        assert result.converged
        assert result.residual < 1e-8


def test_fixed_point_limit() -> None:
    result = fixed_point(lambda x: x + 1, 0, max_iter=3)
    assert not result.converged
    assert result.root == 3
    assert result.iterations == 3


def test_show(capsys) -> None:
    result = bisection(f, 0, 1)
    result.show()
    assert "Converged: True" in capsys.readouterr().out


def test_nonfinite() -> None:
    with pytest.raises(ValueError):
        bisection(lambda x: float("nan"), 0, 1)


def test_newton_stagnation() -> None:
    result = newton(lambda x: 1, lambda x: 1e30, 1)
    assert not result.converged
