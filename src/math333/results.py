from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

Number = float | complex

@dataclass
class RootIteration:
    i: int
    p: Number
    f_p: Number
    error: float
    interval: Optional[Tuple[float, float]] = None


@dataclass
class RootResult:
    method: str
    root: Number
    f_p: Number
    history: List[RootIteration]
    converged: bool
    reason: str

    @property
    def iterations(self) -> int:
        return len(self.history)

    @property
    def residual(self) -> float:
        return abs(self.f_p)

    def __str__(self) -> str:
        return (f"{self.method}\nRoot: {self.root}\nIterations: {self.iterations}\n"
                f"Residual: {self.residual:.6e}\nConverged: {self.converged}\nReason: {self.reason}")

    def show(self, precision: int = 8) -> None:
        bracketed = any(i.interval is not None for i in self.history)
        width = max(18, 2*precision + 12)

        print(self._header(bracketed, width))
        for i in self.history:
            row = f"{i.i:>4}"
            if bracketed and i.interval is not None:
                a, b = i.interval
                row += f" {a:>{width}.{precision}g} {b:>{width}.{precision}g}"

            row += f" {i.p:>{width}.{precision}g} {i.f_p:>{width}.{precision}g} {i.error:>{width}.{precision}g}"
            print(row)

        print(f"\n{self}")

    def _header(self, bracketed: bool, width: int) -> str:
        header = f"{'i':>4}"
        if bracketed:
            header += f" {'a':>{width}} {'b':>{width}}"

        label = "g(p) - p" if self.method == "Fixed Point" else "f(p)"
        return header + f" {'p':>{width}} {label:>{width}} {'Error':>{width}}"


@dataclass
class InterpolationResult:
    method: str
    x: float
    value: float
    nodes: List[float]
    table: Optional["np.ndarray"] = None
    terms: Optional[List[float]] = None

    def show(self, precision: int = 8) -> None:
        from .utils import print_table

        print(self.method)
        if self.table is not None:
            rows = []
            for i in range(len(self.nodes)):
                rows.append([self.nodes[i], *self.table[i, :i+1], *([None]*(len(self.nodes)-i-1))])
            print_table(["x", *[f"Q{j}" for j in range(len(self.nodes))]], rows, precision)
        if self.terms is not None:
            print_table(["x", "y_k L_k(x)"], list(zip(self.nodes, self.terms)), precision)

        print(f"P({self.x}) = {self.value:.{precision}g}")


@dataclass
class NewtonPolynomial:
    nodes: List[float]
    coefficients: List[float]
    table: "np.ndarray"

    def __call__(self, x: float) -> float:
        p = self.coefficients[-1]
        for i in range(len(self.coefficients)-2, -1, -1):
            p = self.coefficients[i] + (x - self.nodes[i])*p

        return p

    def __str__(self) -> str:
        expression = f"{self.coefficients[0]:.8g}"
        product = ""
        for i in range(1, len(self.coefficients)):
            product += f"(x - {self.nodes[i-1]:g})"
            a = self.coefficients[i]
            expression += f" {'+' if a >= 0 else '-'} {abs(a):.8g}{product}"

        return expression

    def show(self, precision: int = 8) -> None:
        from .utils import print_table

        rows = []
        for i in range(len(self.nodes)):
            rows.append([self.nodes[i], *self.table[i, :i+1], *([None]*(len(self.nodes)-i-1))])

        print_table(["x", *[f"F{j}" for j in range(len(self.nodes))]], rows, precision)
        print(f"\nP(x) = {self}")
