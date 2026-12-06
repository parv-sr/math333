# math333

A lightweight Python library for numerical methods, with textbook algorithms, intermediate results and plotting utilities.

## Installation

```bash
pip install math333
```

## Root finding

```python
from math333 import newton

f = lambda x: x**2 - 2
df = lambda x: 2*x

result = newton(f, df, x0=1)
result.show()
print(result.root)
```

| Function | Method |
| --- | --- |
| `bisection(f, a, b)` | Bisection |
| `fixed_point(g, x0)` | Fixed-point iteration, solving `g(x) = x` |
| `newton(f, df, x0)` | Newton-Raphson |
| `secant(f, x0, x1)` | Secant |
| `false_position(f, a, b)` | Regula falsi |
| `muller(f, x0, x1, x2)` | Muller's method (supports complex roots) |

All accept `tol=1e-6` and `max_iter=1000` and return a `RootResult` with `root`, `iterations`, `history`, `residual`, `converged`, `reason`, `method` and `f_p`. `show(precision=8)` prints the iteration table. Each `RootIteration` contains `i`, `p`, `f_p`, `error` and optional `interval`. For fixed point, `f_p` represents `g(p) - p`. Check `converged` and the residual before using a root.

## Polynomials and interpolation

```python
from math333 import horner, lagrange, neville, divided_difference

print(horner([1, -3, 2], 4, show=True))

data = [(0, 1), (1, 2), (2, 5)]
lagrange(data, 1.5).show()
neville(data, 1.5).show()

P = divided_difference(data)
P.show()
print(P(1.5))
```

| Function | Returns |
| --- | --- |
| `horner(coefficients, x, show=False)` | Polynomial value; coefficients in descending degree |
| `lagrange(data, x)` | `InterpolationResult` with `.value` and `.terms` |
| `neville(data, x)` | `InterpolationResult` with `.value` and `.table` |
| `divided_difference(data)` | Callable `NewtonPolynomial` with `.coefficients`, `.nodes`, `.table` |

Use distinct `(x, y)` pairs. Interpolation results also expose `.method`, `.x`, `.nodes` and `.show(precision=8)`. Newton polynomial coefficients are in Newton basis order, not ordinary power order; call `P(x)` to evaluate and `P.show(precision=8)` to print its table and expression.

## Numerical differentiation

```python
from math333 import forward_difference, central_difference
from math import exp

print(forward_difference(exp, 1, 0.1))
print(central_difference(exp, 1, 0.1))
```

| Function | Method |
| --- | --- |
| `forward_difference(f, x, h)` | Two-point first derivative |
| `backward_difference(f, x, h)` | Two-point backward first derivative |
| `central_difference(f, x, h)` | Three-point midpoint first derivative |
| `endpoint_difference(f, x, h)` | Three-point endpoint first derivative |
| `second_difference(f, x, h)` | Three-point midpoint second derivative |
| `difference_error_bound(h, M, method="central", epsilon=0.0)` | Truncation and round-off error bound |
| `tabulated_function(data, tol=1e-12)` | Callable lookup for given `(x, y)` pairs |

Use nonzero `h`. Negative `h` reverses forward and endpoint stencils. Error bounds use `method="forward"`, `"backward"`, `"central"`, `"endpoint"` or `"second"`; `M` bounds the absolute second, third or fourth derivative as appropriate (second for forward/backward, third for central/endpoint, fourth for second), and `epsilon` bounds function evaluation errors. Tabulated functions do not interpolate missing values.

## Plotting and printing

| Function | Purpose |
| --- | --- |
| `print_table(headers, rows, precision=8)` | Print aligned columns |
| `plot_function(f, a, b, n=200, ax=None)` | Plot a function |
| `plot_convergence(result, ax=None)` | Plot iteration error estimates |
| `plot_error(xs, approximations, actual, label="Absolute error", ax=None)` | Plot absolute errors |

Plot functions return Matplotlib `Axes`; pass an existing `ax` to overlay curves.

```python
from math333 import plot_function
import matplotlib.pyplot as plt

plot_function(lambda x: x**2 - 2, -2, 2)
plt.show()
```

## License

Copyright 2026 Parv Sharma. Licensed under the [Apache License, Version 2.0](LICENSE).
