from typing import List, Tuple
import numpy as np

class Neville:
    def __init__(self, data: List[Tuple[float]]) -> None:
        self.x = []
        self.y = []

        for i in data:
            self.x.append(i[0])
            self.y.append(i[1])

    def __call__(self, x: float, show: bool = False) -> np.ndarray:
        n = len(self.x)
        states: np.ndarray = np.zeros((n, n))

        for i in range(n):
            states[i][0] = self.y[i]

        for j in range(1, n):
            for i in range(j, n):
                numerator = ((x - self.x[i-j]) * states[i][j-1]) - ((x - self.x[i]) * states[i-1][j-1])
                denominator = self.x[i] - self.x[i-j]
                states[i][j] = numerator / denominator

        if show:
            print(states)

        return states

if __name__ == "__main__":
    def _f(x: float) -> float:
        return np.sqrt(x)
    
    data = [(x, _f(x)) for x in range(4)]

    N = Neville(data=data)
    N(3, show=True)
