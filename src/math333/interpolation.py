from typing import List, Tuple, Sequence
import numpy as np
from .results import InterpolationResult, NewtonPolynomial


def _unpack(data: Sequence[Tuple[float, float]]) -> Tuple[List[float], List[float]]:
    if len(data) == 0:
        raise ValueError("Expected at least one point")

    xs = []
    ys = []
    for x, y in data:
        xs.append(float(x))
        ys.append(float(y))

    if len(set(xs)) != len(xs):
        raise ValueError("Interpolation nodes must be distinct")
    if not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
        raise ValueError("Interpolation data must be finite")

    return xs, ys


def lagrange(data: Sequence[Tuple[float, float]], x: float) -> InterpolationResult:
    xs, ys = _unpack(data)
    approximation = 0.0
    terms: List[float] = []

    for k in range(len(xs)):
        product = 1.0
        for j in range(len(xs)):
            if j == k:
                continue

            numerator = x - xs[j]
            denominator = xs[k] - xs[j]
            product *= numerator / denominator

        term = ys[k]*product
        terms.append(term)
        approximation += term

    return InterpolationResult("Lagrange", x, approximation, xs, terms=terms)


def neville(data: Sequence[Tuple[float, float]], x: float) -> InterpolationResult:
    xs, ys = _unpack(data)
    n = len(xs)
    states: np.ndarray = np.full((n, n), np.nan)

    for i in range(n):
        states[i][0] = ys[i]

    for j in range(1, n):
        for i in range(j, n):
            numerator = ((x - xs[i-j])*states[i][j-1]) - ((x - xs[i])*states[i-1][j-1])
            denominator = xs[i] - xs[i-j]
            states[i][j] = numerator / denominator

    return InterpolationResult("Neville", x, float(states[-1][-1]), xs, table=states)


def divided_difference(data: Sequence[Tuple[float, float]]) -> NewtonPolynomial:
    xs, ys = _unpack(data)
    n = len(xs)
    states: np.ndarray = np.full((n, n), np.nan)

    for i in range(n):
        states[i][0] = ys[i]

    for i in range(1, n):
        for j in range(1, i+1):
            numerator = states[i][j-1] - states[i-1][j-1]
            denominator = xs[i] - xs[i-j]
            states[i][j] = numerator / denominator

    coefficients = [float(states[i][i]) for i in range(n)]
    return NewtonPolynomial(xs, coefficients, states)
