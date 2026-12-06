"""
This is approximation for a cubic polynomial only.
"""
import math
from typing import Dict, List, Tuple
import numpy as np

class Bisection:
    def __init__(self, coefficients: Dict[str, float], interval: Tuple[int], iterations: int = 1000, tolerance: float = 1e-1) -> None:
        self.coefficients = coefficients
        self.interval = interval
        self.iterations = iterations
        self.tolerance = tolerance

        if self._get_sign(self.f(interval[0])) == self._get_sign(self.f(interval[1])):
            raise RuntimeError("Cannot work with f(a) and f(b) being of same sign!")

    def _get_sign(self, x: float) -> float:
        return math.copysign(1.0, x)
    """
    def f(self, x: float) -> float:
        a: float = self.coefficients["a"]
        b: float = self.coefficients["b"]
        c: float = self.coefficients["c"]
        d: float = self.coefficients["d"]

        return (a * (x**3)) + (b * (x**2)) + (c*x) + d
    """

    def f(self, x: float) -> float:
        return np.exp(x) - 2 - np.cos(np.exp(x) - 2)

    def solve(self) -> float:
        a_k = self.interval[0]
        b_k = self.interval[1]
        p_k = (a_k + b_k) / 2

        for i in range(self.iterations):
            left = self.f(a_k)
            right = self.f(b_k)
            mid = self.f(p_k)

            if self._get_sign(mid) == self._get_sign(right) and self._get_sign(mid) != self._get_sign(left):
                b_k = p_k
            elif self._get_sign(mid) != self._get_sign(right) and self._get_sign(mid) == self._get_sign(left):
                a_k = p_k
            p_k = (a_k + b_k) / 2

            if self.f(p_k) <= self.tolerance:
                return p_k, i



def main() -> None:
    coeff = {
        "a" : 4,
        "b" : 4,
        "c" : 0,
        "d" : -10,
    }
    interval = (0.5, 1.5)

    b = Bisection(coefficients=coeff, interval=interval)
    sol = b.solve()
    print(f"x: {sol[0]}\nIterations: {sol[1]}")


if __name__ == "__main__":
    main()
