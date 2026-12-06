import math
from typing import List

class Complex:
    def __init__(self, re: float, im: float = 0.0) -> None:
        self.re = float(re)
        self.im = float(im)

    @staticmethod
    def _convert_to_complex(other: int | float) -> "Complex":
        if isinstance(other, (int, float)):
            return Complex(float(other))
        if isinstance(other, Complex):
            return other
        return NotImplemented

    def __str__(self) -> str:
        eps = 1e-12

        re = 0.0 if abs(self.re) < eps else self.re
        im = 0.0 if abs(self.im) < eps else self.im

        if im == 0.0:
            return f"{re}"
        
        if re == 0.0:
            return f"{im}i"

        return f"{re} + {im}i" if im > 0 else f"{re} - {abs(im)}i"

    def __repr__(self) -> str:
        return f"Complex(re={self.re}, im={self.im})"
    
    def __abs__(self) -> float:
        return math.hypot(self.re, self.im)

    def sqrt(self) -> "Complex":
        mag = abs(self)
        u = math.sqrt(max(0.0, (mag + self.re) / 2))
        v = math.sqrt(max(0.0, (mag - self.re) / 2))

        if self.im < 0.0:
            return Complex(u, -v)
        else:
            return Complex(u, v)

    def __pow__(self, other, modulo=None) -> "Complex":
        if isinstance(other, (int, float)):
            p = float(other)
        elif isinstance(other, Complex) and other.im == 0.0:
            p = other.re
        else:
            return NotImplemented
        
        if self.re == 0.0 and self.im == 0.0:
            if p == 0:
                return Complex(1.0, 0.0)
            elif p > 0:
                return Complex(0.0, 0.0)
            raise ZeroDivisionError("0.0 cannot be raised to a negative power")

        r = abs(self)
        theta = math.atan2(self.im, self.re)

        r_pow = r**p
        angle = p * theta

        return Complex(r_pow * math.cos(angle), r_pow * math.sin(angle))

    def __eq__(self, other) -> bool:
        other = self._convert_to_complex(other)
        if other is NotImplemented:
            return False
        return self.re == other.re and self.im == other.im

    def __add__(self, other) -> "Complex":
        other = self._convert_to_complex(other)
        return Complex(self.re + other.re, self.im + other.im)
    
    def __sub__(self, other) -> "Complex":
        other = self._convert_to_complex(other)
        return Complex(self.re - other.re, self.im - other.im)    
  
    def __mul__(self, other) -> "Complex":
        other = self._convert_to_complex(other)

        real = (self.re * other.re) - (self.im * other.im)
        imag = (self.re * other.im) + (self.im * other.re)
        return Complex(real, imag)
    
    def __truediv__(self, other) -> "Complex":
        other = self._convert_to_complex(other)

        denom = (other.re)**2 + (other.im)**2
        real = ((self.re * other.re) + (self.im * other.im)) / denom
        imag = ((self.im * other.re) - (self.re * other.im)) / denom
        return Complex(real, imag)
    
    def __neg__(self) -> "Complex":
        """obj -> -obj"""
        return Complex(-self.re, -self.im)

      # Reflected Methods---------------
    
    def __radd__(self, other) -> "Complex":
        other = self._convert_to_complex(other)
        return self.__add__(other)

    def __rsub__(self, other) -> "Complex":
        other = self._convert_to_complex(other)
        real = other.re - self.re
        imag = other.im - self.im
        return Complex(real, imag)

    def __rmul__(self, other) -> "Complex":
        other = self._convert_to_complex(other)
        return self.__mul__(other)
    
    def __rtruediv__(self, other) -> "Complex":
        other = self._convert_to_complex(other)
        return other.__truediv__(self)



class MullerMethod:
    def __init__(self, initial_guesses: List[Complex], iterations: int = 5000, tolerance: float = 1e-6) -> None:
        self.p0 = Complex._convert_to_complex(initial_guesses[0])
        self.p1 = Complex._convert_to_complex(initial_guesses[1])
        self.p2 = Complex._convert_to_complex(initial_guesses[2])

        self.iterations = iterations
        self.tolerance = tolerance

    def _f(self, x: Complex) -> Complex:
        return x**5 + - 3*x**3 + 3.2234*x + 1
    
    def approximate(self, print_result: bool = False) -> Complex:
        h1: Complex = self.p1 - self.p0
        h2: Complex = self.p2 - self.p1
        delta1: Complex = (self._f(self.p1) - self._f(self.p0)) / h1
        delta2: Complex = (self._f(self.p2) - self._f(self.p1)) / h2
        d: Complex = (delta2 - delta1) / (h2 + h1)

        for i in range(self.iterations):
            b = delta2 + h2*d
            disc = (b**2 - 4*self._f(self.p2)*d).sqrt()

            if abs(b - disc) < abs(b + disc):
                E = b + disc
            else:
                E = b - disc

            h = (-2*self._f(self.p2))/E
            p = self.p2 + h

            if abs(h) < self.tolerance:
                if print_result:
                    print(f"Root: {p}\nIterations: {i}")
                return p
            
            self.p0 = self.p1
            self.p1 = self.p2
            self.p2 = p

            h1 = self.p1 - self.p0
            h2 = self.p2 - self.p1
            delta1 = (self._f(self.p1) - self._f(self.p0)) / h1
            delta2 = (self._f(self.p2) - self._f(self.p1)) / h2
            d = (delta2 - delta1) / (h2 + h1)

        return self.p2


if __name__ ==  "__main__":
    for guesses in [
    [4.4, 4.5, 5.0],
    [0.0, 0.5, 1.0],
    [-2.0, -1.5, -1.0],
    [1.0, 1.5, 2.0],]:
        m = MullerMethod(guesses)
        root = m.approximate()
        print(f"Guesses: {guesses}")
        print(f"Root: {root}")
        print(f"Residual: {abs(m._f(root)):.3e}")
