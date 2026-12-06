import numpy as np
import matplotlib.pyplot as plt
from math333 import forward_difference, central_difference, print_table, plot_error


def main() -> None:
    h = 0.1
    xs = np.linspace(0, 1, 11)
    actual = np.exp(xs)
    forward = [forward_difference(np.exp, x, h) for x in xs]
    central = [central_difference(np.exp, x, h) for x in xs]

    rows = []
    for x, y, p, q in zip(xs, actual, forward, central):
        rows.append([x, y, p, q, abs(y-p), abs(y-q)])

    print_table(["x", "Exact", "Forward", "Central", "Forward Error", "Central Error"], rows)
    ax = plot_error(xs, forward, actual, label="Forward")
    plot_error(xs, central, actual, label="Central", ax=ax)
    plt.show()


if __name__ == "__main__":
    main()
