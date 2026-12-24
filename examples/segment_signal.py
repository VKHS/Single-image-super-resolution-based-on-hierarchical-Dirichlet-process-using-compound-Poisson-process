"""Find the change points of a signal, with their probabilities: the sampler of the method on other data.

    python examples/segment_signal.py                      a synthetic signal and the flow of the Nile
    python examples/segment_signal.py values.csv           the last column of your own table

The Nile series is the yearly flow at Aswan, 1871 to 1970, a classic of the change-point literature (Cobb, Biometrika
1978): the flow drops at the end of the 19th century.  Without a C compiler the sampler runs in Python, several times slower.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from dwt_hdpcpp import segment


def show(name, y, s, first=0):
    n, count = np.unique(s.segments, return_counts=True)
    print(f"{name}: {len(y)} values, most likely {n[count.argmax()]} segments (probability {count.max() / count.sum():.2f})")
    for t, p in s.changes():
        print(f"  change at {first + t}: {s.mean[max(t - 3, 0)]:.4g} -> {s.mean[min(t + 3, len(y) - 1)]:.4g}, probability {p:.2f}")


def last_column(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    return np.array([float(r[-1]) for r in rows[1:]])


if len(sys.argv) > 1:
    y = last_column(sys.argv[1])
    show(sys.argv[1], y, segment(y))
else:
    rng = np.random.default_rng(3)
    levels, lengths = [0, 2, 1, 2, 0], [40, 25, 30, 15, 50]                     # level 2 and level 0 come back
    y = np.repeat(levels, lengths) + 0.5 * rng.standard_normal(sum(lengths))
    print("true changes:", np.cumsum(lengths)[:-1])
    show("synthetic signal", y, segment(y))
    print()
    show("Nile", y := last_column(Path(__file__).parent / "data" / "nile.csv"), segment(y), first=1871)
