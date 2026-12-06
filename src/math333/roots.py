import math
import cmath
from typing import Callable, List, TypeVar
from .results import RootIteration, RootResult

T = TypeVar("T", bound=float | complex)


def _evaluate(f: Callable[[T], T], p: T) -> T:
    if not cmath.isfinite(p):
        raise ValueError("Non-finite approximation")

    value = f(p)
    if not cmath.isfinite(value):
        raise ValueError("Non-finite function value")

    return value

def _validate(tol: float, max_iter: int) -> None:
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("Tolerance must be positive and finite")

    if max_iter < 1:
        raise ValueError("Maximum iterations must be positive")


def _bracket(f_a: float, f_b: float) -> None:
    if (f_a < 0) == (f_b < 0):
        raise ValueError("Cannot work with f(a) and f(b) being of the same sign")


def bisection(
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-6,
        max_iter: int = 1000
) -> RootResult:
    _validate(tol, max_iter)

    if a >= b:
        raise ValueError("Expected a < b")

    method = "Bisection"
    history: List[RootIteration] = []
    f_a = _evaluate(f, a)
    f_b = _evaluate(f, b)

    if f_a == 0:
        return RootResult(method, a, f_a, history, True, "Exact root")
    if f_b == 0:
        return RootResult(method, b, f_b, history, True, "Exact root")

    _bracket(f_a, f_b)

    for i in range(1, max_iter + 1):
        p = (a + b) / 2
        f_p = _evaluate(f, p)
        error = (b - a) / 2

        history.append(RootIteration(i, p, f_p, error, (a, b)))

        if f_p == 0 or error <= tol:
            return RootResult(method, p, f_p, history, True, "Exact root" if f_p == 0 else "Interval tolerance reached")

        if p == a or p == b:
            return RootResult(method, p, f_p, history, False, "Floating-point stagnation")

        if (f_a < 0) != (f_p < 0):
            b = p
        else:
            a = p
            f_a = f_p

    return RootResult(method, p, f_p, history, False, "Maximum iterations reached")


def fixed_point(
        g: Callable[[float], float],
        x0: float,
        tol: float = 1e-6,
        max_iter: int = 1000
) -> RootResult:
    _validate(tol, max_iter)

    method = "Fixed Point"
    history: List[RootIteration] = []
    p0 = x0
    p = _evaluate(g, p0)

    if p == p0:
        return RootResult(method, p0, 0.0, history, True, "Exact fixed point")

    for i in range(1, max_iter + 1):
        p_next = _evaluate(g, p)
        f_p = p_next - p
        error = abs(p - p0)

        history.append(RootIteration(i, p, f_p, error))

        if f_p == 0 or error <= tol:
            return RootResult(method, p, f_p, history, True, "Exact fixed point" if f_p == 0 else "Step tolerance reached")

        if i < max_iter:
            p0 = p
            p = p_next

    return RootResult(method, p, f_p, history, False, "Maximum iterations reached")


def newton(
        f: Callable[[float], float],
        df: Callable[[float], float],
        x0: float,
        tol: float = 1e-6,
        max_iter: int = 1000
) -> RootResult:
    _validate(tol, max_iter)

    method = "Newton-Raphson"
    history: List[RootIteration] = []
    p0 = x0
    f_p0 = _evaluate(f, p0)

    if f_p0 == 0:
        return RootResult(method, p0, f_p0, history, True, "Exact root")

    for i in range(1, max_iter + 1):
        denom = _evaluate(df, p0)
        if denom == 0:
            return RootResult(method, p0, f_p0, history, False, "Zero derivative")

        p = p0 - f_p0/denom
        f_p = _evaluate(f, p)
        error = abs(p - p0)

        history.append(RootIteration(i, p, f_p, error))

        if p == p0 and f_p != 0:
            return RootResult(method, p, f_p, history, False, "Floating-point stagnation")

        if f_p == 0 or error <= tol:
            return RootResult(method, p, f_p, history, True, "Exact root" if f_p == 0 else "Step tolerance reached")

        p0 = p
        f_p0 = f_p

    return RootResult(method, p, f_p, history, False, "Maximum iterations reached")


def secant(
        f: Callable[[float], float],
        x0: float,
        x1: float,
        tol: float = 1e-6,
        max_iter: int = 1000
) -> RootResult:
    _validate(tol, max_iter)

    method = "Secant"
    history: List[RootIteration] = []
    p0 = x0
    p1 = x1
    f_p0 = _evaluate(f, p0)
    f_p1 = _evaluate(f, p1)

    if f_p0 == 0:
        return RootResult(method, p0, f_p0, history, True, "Exact root")
    if f_p1 == 0:
        return RootResult(method, p1, f_p1, history, True, "Exact root")

    for i in range(1, max_iter + 1):
        denom = f_p1 - f_p0
        if denom == 0:
            return RootResult(method, p1, f_p1, history, False, "Zero denominator")

        p = p1 - (f_p1*(p1 - p0))/denom
        f_p = _evaluate(f, p)
        error = abs(p - p1)

        history.append(RootIteration(i, p, f_p, error))

        if p == p1 and f_p != 0:
            return RootResult(method, p, f_p, history, False, "Floating-point stagnation")

        if f_p == 0 or error <= tol:
            return RootResult(method, p, f_p, history, True, "Exact root" if f_p == 0 else "Step tolerance reached")

        p0 = p1
        p1 = p
        f_p0 = f_p1
        f_p1 = f_p

    return RootResult(method, p, f_p, history, False, "Maximum iterations reached")


def false_position(
        f: Callable[[float], float],
        a: float,
        b: float,
        tol: float = 1e-6,
        max_iter: int = 1000
) -> RootResult:
    _validate(tol, max_iter)

    if a >= b:
        raise ValueError("Expected a < b")

    method = "False Position"
    history: List[RootIteration] = []
    f_a = _evaluate(f, a)
    f_b = _evaluate(f, b)
    p0 = b

    if f_a == 0:
        return RootResult(method, a, f_a, history, True, "Exact root")
    if f_b == 0:
        return RootResult(method, b, f_b, history, True, "Exact root")

    _bracket(f_a, f_b)

    for i in range(1, max_iter + 1):
        denom = f_b - f_a
        if denom == 0:
            return RootResult(method, p0, _evaluate(f, p0), history, False, "Zero denominator")

        p = b - (f_b*(b - a))/denom
        f_p = _evaluate(f, p)
        error = abs(p - p0)

        history.append(RootIteration(i, p, f_p, error, (a, b)))

        if f_p == 0 or (i > 1 and error <= tol and abs(f_p) <= tol):
            return RootResult(method, p, f_p, history, True, "Exact root" if f_p == 0 else "Step and residual tolerances reached")

        if p == a or p == b:
            return RootResult(method, p, f_p, history, False, "Floating-point stagnation")

        if (f_a < 0) != (f_p < 0):
            b = p
            f_b = f_p
        else:
            a = p
            f_a = f_p

        p0 = p

    return RootResult(method, p, f_p, history, False, "Maximum iterations reached")


def muller(
        f: Callable[[complex], complex],
        x0: complex,
        x1: complex,
        x2: complex,
        tol: float = 1e-6,
        max_iter: int = 1000
) -> RootResult:
    _validate(tol, max_iter)

    method = "Muller"
    history: List[RootIteration] = []
    p0, p1, p2 = complex(x0), complex(x1), complex(x2)
    f_p0, f_p1, f_p2 = _evaluate(f, p0), _evaluate(f, p1), _evaluate(f, p2)

    for p, f_p in [(p0, f_p0), (p1, f_p1), (p2, f_p2)]:
        if f_p == 0:
            return RootResult(method, p, f_p, history, True, "Exact root")

    for i in range(1, max_iter + 1):
        h1 = p1 - p0
        h2 = p2 - p1

        if h1 == 0 or h2 == 0 or h1 + h2 == 0:
            return RootResult(method, p2, f_p2, history, False, "Repeated interpolation points")

        delta1 = (f_p1 - f_p0) / h1
        delta2 = (f_p2 - f_p1) / h2
        d = (delta2 - delta1) / (h2 + h1)

        b = delta2 + h2*d
        disc = cmath.sqrt(b**2 - 4*f_p2*d)
        E = b + disc if abs(b + disc) >= abs(b - disc) else b - disc

        if E == 0:
            return RootResult(method, p2, f_p2, history, False, "Zero denominator")

        h = (-2*f_p2)/E
        p = p2 + h
        f_p = _evaluate(f, p)
        error = abs(h)

        history.append(RootIteration(i, p, f_p, error))

        if p == p2 and f_p != 0:
            return RootResult(method, p, f_p, history, False, "Floating-point stagnation")

        if f_p == 0 or error <= tol:
            return RootResult(method, p, f_p, history, True, "Exact root" if f_p == 0 else "Step tolerance reached")

        p0 = p1
        p1 = p2
        p2 = p
        f_p0 = f_p1
        f_p1 = f_p2
        f_p2 = f_p

    return RootResult(method, p, f_p, history, False, "Maximum iterations reached")
