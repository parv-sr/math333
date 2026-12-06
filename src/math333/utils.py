from typing import Callable, Sequence, Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from .results import RootResult


def print_table(headers: Sequence[str], rows: Sequence[Sequence], precision: int = 8) -> None:
    formatted = []
    widths = [len(h) for h in headers]

    for row in rows:
        if len(row) != len(headers):
            raise ValueError("Row length must match headers")
        values = []
        for i, v in enumerate(row):
            value = "" if v is None else f"{v:.{precision}g}" if isinstance(v, (float, complex, np.floating, np.complexfloating)) else str(v)
            values.append(value)
            widths[i] = max(widths[i], len(value))
        formatted.append(values)

    print("  ".join(f"{h:>{w}}" for h, w in zip(headers, widths)))
    for row in formatted:
        print("  ".join(f"{v:>{w}}" for v, w in zip(row, widths)))


def plot_function(
        f: Callable[[float], float],
        a: float,
        b: float,
        n: int = 200,
        ax: Optional[Axes] = None
) -> Axes:
    if n < 2 or a >= b:
        raise ValueError("Expected a < b and at least two points")

    if ax is None:
        _, ax = plt.subplots()

    xs = np.linspace(a, b, n)
    ys = [f(float(x)) for x in xs]
    ax.plot(xs, ys, label="f(x)")
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    return ax


def plot_convergence(result: RootResult, ax: Optional[Axes] = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots()

    ax.plot([i.i for i in result.history], [i.error for i in result.history], marker="o", label=result.method)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error estimate")
    ax.legend()
    return ax


def plot_error(
        xs: Sequence[float],
        approximations: Sequence[float],
        actual: Sequence[float],
        label: str = "Absolute error",
        ax: Optional[Axes] = None
) -> Axes:
    if len(xs) != len(approximations) or len(xs) != len(actual):
        raise ValueError("Input lengths must match")
    if ax is None:
        _, ax = plt.subplots()

    errors = [abs(p-y) for p, y in zip(approximations, actual)]
    ax.plot(xs, errors, marker="o", label=label)
    ax.set_xlabel("x")
    ax.set_ylabel("Absolute error")
    ax.legend()
    return ax
