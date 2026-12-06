import numpy as np

class NewtonRaphson:
    def __init__(self, p0: float, iterr: int = 5000, error_tolerance: float = 1e-6) -> None:
        self.p0 = p0
        self.iter = iterr
        self.tol = error_tolerance

    def _f(self, x: float) -> float:
        return np.cos(x) - x

    def _f_prime(self, x: float) -> float:
        return -np.sin(x) - 1

    def run(self) -> float:
        p = self.p0
        P_n: float = 0
        for i in range(self.iter):
            P_n = p - self._f(p)/self._f_prime(p)

            if abs(P_n - p) < self.tol:
                print(f"Newton Iterations: {i}")
                return P_n

            p = P_n

        return P_n


class SecantMethod:
    def __init__(self, p0: float, p1: float, iterr: int = 5000, error_tolerance: float = 1e-6) -> None:
        self.p0 = p0
        self.p1 = p1
        self.iter = iterr
        self.tol = error_tolerance

    def _f(self, x: float) -> float:
        return np.cos(x) - x

    def run(self) -> float:
        p_n_1 = self.p1
        p_n_2 = self.p0
        P_n: float = 0
        for i in range(self.iter):
            denom = self._f(p_n_1) - self._f(p_n_2)
            P_n = p_n_1 - ((self._f(p_n_1)*(p_n_1 - p_n_2)/denom))

            if abs(P_n - p_n_1) < self.tol:
                print(f"Secant Iterations: {i}")
                return P_n

            p_n_2 = p_n_1
            p_n_1 = P_n

        return P_n

class FalsePosition(SecantMethod):
    def __init__(self, p0: float, p1: float):
        super().__init__(p0, p1)

        if not self._f(p0)*self._f(p1) < 0:
            raise ValueError("Initial guess requirement not met")

    def run(self) -> float:
        p_n_1 = self.p1
        p_n_2 = self.p0
        P_n: float = 0
        for i in range(self.iter):
            denom = self._f(p_n_1) - self._f(p_n_2)
            P_n = p_n_1 - ((self._f(p_n_1)*(p_n_1 - p_n_2)/denom))

            if abs(P_n - p_n_1) < self.tol:
                print(f"False Position Iterations: {i}")
                return P_n
                
            if self._f(P_n) * self._f(p_n_1) < 0:
                p_n_2 = p_n_1
                p_n_1 = P_n    
            elif self._f(P_n) * self._f(p_n_2) < 0:
                p_n_1 = P_n

        return P_n


def main() -> None:
    N = NewtonRaphson(p0=np.pi/4)
    S = SecantMethod(p0=0.5, p1=np.pi/4)
    F = FalsePosition(p0=0.5, p1=np.pi/4)
    print(f"Newton Method - P: {N.run()}")
    print(f"Secant Method - P: {S.run()}")
    print(f"False Position method - P: {F.run()}")

if __name__ == "__main__":
    main()
    

        
