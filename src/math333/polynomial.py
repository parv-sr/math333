from typing import Sequence
from .results import Number


def horner(coefficients: Sequence[Number], x: Number, show: bool = False) -> Number:
    if len(coefficients) == 0:
        raise ValueError("Expected at least one coefficient")

    p = coefficients[0]
    if show:
        print(f"b0: {p}")

    for i in range(1, len(coefficients)):
        p = p*x + coefficients[i]
        if show:
            print(f"b{i}: {p}")

    return p
