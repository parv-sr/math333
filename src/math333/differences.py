import math
from typing import Callable, Sequence, Tuple


def _validate(h: float) -> None:
    if not math.isfinite(h) or h == 0:
        raise ValueError("Step size must be finite and nonzero")


def forward_difference(f: Callable[[float], float], x: float, h: float) -> float:
    _validate(h)
    return (f(x + h) - f(x)) / h


def backward_difference(f: Callable[[float], float], x: float, h: float) -> float:
    return forward_difference(f, x, -abs(h))


def central_difference(f: Callable[[float], float], x: float, h: float) -> float:
    _validate(h)
    return (f(x + h) - f(x - h)) / (2*h)


def endpoint_difference(f: Callable[[float], float], x: float, h: float) -> float:
    _validate(h)
    return (-3*f(x) + 4*f(x + h) - f(x + 2*h)) / (2*h)


def second_difference(f: Callable[[float], float], x: float, h: float) -> float:
    _validate(h)
    return (f(x + h) - 2*f(x) + f(x - h)) / h**2


def difference_error_bound(
        h: float,
        M: float,
        method: str = "central",
        epsilon: float = 0.0
) -> float:
    _validate(h)
    if not math.isfinite(M) or M < 0 or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Error bounds must be nonnegative and finite")

    h = abs(h)
    if method in ("forward", "backward"):
        return M*h/2 + 2*epsilon/h
    if method == "central":
        return M*h**2/6 + epsilon/h
    if method == "endpoint":
        return M*h**2/3 + 4*epsilon/h
    if method == "second":
        return M*h**2/12 + 4*epsilon/h**2

    raise ValueError("Unknown difference method")


def tabulated_function(data: Sequence[Tuple[float, float]], tol: float = 1e-12) -> Callable[[float], float]:
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be nonnegative and finite")
    points = list(data)
    if not points:
        raise ValueError("Expected at least one point")

    def f(x: float) -> float:
        matches = []
        for x_i, y_i in points:
            if math.isclose(x, x_i, rel_tol=0.0, abs_tol=tol):
                matches.append(y_i)

        if len(matches) != 1:
            raise ValueError(f"Expected exactly one tabulated value for x = {x}")

        return matches[0]

    return f
