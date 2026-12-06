import math
import pytest
import numpy as np
from math333 import forward_difference, backward_difference, central_difference, endpoint_difference, second_difference, difference_error_bound, tabulated_function, plot_error


@pytest.mark.parametrize("h, expected", [(0.1, 0.5406722), (0.05, 0.5479795), (0.01, 0.5540180)])
def test_lecture_forward(h, expected):
    p = forward_difference(math.log, 1.8, h)
    assert p == pytest.approx(expected, abs=1e-7)
    assert abs(p - 1/1.8) <= difference_error_bound(h, 1/1.8**2, "forward")


def test_lecture_tabulated():
    f = tabulated_function([(1.8, 10.889365), (1.9, 12.703199), (2.0, 14.778112), (2.1, 17.148957), (2.2, 19.855030)])
    exact = 3*math.exp(2)
    assert exact - endpoint_difference(f, 2, 0.1) == pytest.approx(0.135, abs=0.001)
    assert exact - endpoint_difference(f, 2, -0.1) == pytest.approx(0.113, abs=0.001)
    assert exact - central_difference(f, 2, 0.1) == pytest.approx(-0.0616, abs=0.0001)
    assert exact - central_difference(f, 2, 0.2) == pytest.approx(-0.247, abs=0.001)
    with pytest.raises(ValueError):
        f(2.05)


def test_quadratic():
    f = lambda x: x**2
    assert central_difference(f, 2, 0.1) == pytest.approx(4)
    assert endpoint_difference(f, 2, 0.1) == pytest.approx(4)
    assert endpoint_difference(f, 2, -0.1) == pytest.approx(4)
    assert second_difference(f, 2, 0.1) == pytest.approx(2)
    assert backward_difference(f, 2, 0.1) == pytest.approx(3.9)


@pytest.mark.parametrize("method", [forward_difference, backward_difference, central_difference, endpoint_difference, second_difference])
def test_zero_step(method):
    with pytest.raises(ValueError):
        method(math.exp, 1, 0)


def test_error_plot():
    import matplotlib.pyplot as plt
    xs = np.linspace(0, 1, 11)
    actual = np.exp(xs)
    forward = [forward_difference(math.exp, x, 0.1) for x in xs]
    central = [central_difference(math.exp, x, 0.1) for x in xs]
    ax = plot_error(xs, forward, actual, label="Forward")
    plot_error(xs, central, actual, label="Central", ax=ax)
    assert len(ax.lines) == 2
    assert np.all(ax.lines[1].get_ydata() < ax.lines[0].get_ydata())
    plt.close(ax.figure)
