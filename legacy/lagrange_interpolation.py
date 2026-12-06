from typing import List, Optional
from dataclasses import dataclass

class Polynomial:
    def __init__(self, coefficients: List[float]) -> None:
        self.coeff = coefficients
        self._deg: int = self.coeff - 1


class Point:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y

    def __str__(self) -> str:
        return f"({self.x}, {self.y})"

class LagrangeDelta:
    def __init__(self, k: int) -> None:
        self.k = k     # index of the point to be excluded

    def __call__(self, value: float, data: List[Point]) -> float:
        product = 1

        for i in range(len(data)):
            if data[self.k].x == data[i].x:
                continue

            numerator = value - data[i].x
            denominator = data[self.k].x - data[i].x
            
            product *= numerator / denominator

        return product
    
    @classmethod
    def construct(cls, k: int) -> "LagrangeDelta":
        return LagrangeDelta(k)

class LagrangianInterpolation:
    def __init__(
            self, 
            data: List[Point], 
            x: float, 
            iterations: int = 5000,
            function_approximation: bool = False
    ) -> None:
        self.data = data
        self.x = x
        self.iterations = iterations
        self.func = function_approximation

    def _f(self, x: float) -> float:
        if x == 0:
            raise ZeroDivisionError

        return 1/x


    def interpolate(self, show: bool = False) -> float:
        approximation: float = 0
        deltas: List[LagrangeDelta] = []

        for i in range(len(self.data)):
            d = LagrangeDelta.construct(k=self.data.index(self.data[i]))
            deltas.append(d)
            del d

        if self.func:
            for i in range(len(self.data)):
                approximation += deltas[i](self.x, self.data) * self._f(self.data[i].x)
        else:
            for i in range(len(self.data)):
                approximation += deltas[i](self.x, self.data) * self.data[i].y
        if show:
            print(f"Point pair Approximation P({self.x}) = {approximation}" if not self.func else f"Function Approximation P({self.x}) = {approximation}")

        return approximation



if __name__ == "__main__":
    @dataclass
    class InterpolateInput:
        data: List[Point]
        x: float

    points = InterpolateInput([
        Point(0, 1), 
        Point(0.1111, 1.1175), 
        Point(0.2222, 1.2488), 
        Point(0.3333, 1.3956),
        Point(0.4444, 1.5596),
        Point(0.5555, 1.7429),
        Point(0.6667, 1.9427),
        Point(0.7778, 2.1766),
        Point(0.8889, 2.4324),
        Point(1, 2.7183)
    ], x=0.5)
    L1 = LagrangianInterpolation(data=points.data, x=points.x)
    L1.interpolate(show=True)



