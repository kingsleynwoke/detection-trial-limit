"""Recompute the finite-sample optimality certificate without using the search code."""

import csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parent


def read(name):
    with open(ROOT / "results" / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def verify():
    data = np.load(ROOT / "cache/main.npz")
    t = data["t"]
    a = data["a"]
    c = data["c"]
    r = read("minimax_lower")
    assert len(r) == 8
    dates = np.array([float(x["latest"]) for x in r[:-1]])
    assert np.array_equal(dates, [1.75, 5.25, 9.25, 14, 19.25, 24.25, 31.75])
    w = np.ones_like(t)
    masses = []
    for i, x in enumerate(r):
        s = 0 if not i else dates[i - 1]
        l = float(x["lower"])
        u = float(x["upper"])
        assert s == float(x["previous"]) and s < l <= u < 40 and u - l < 1
        if i < 7:
            assert dates[i] < u <= dates[i] + 0.25
        live = t > s
        k = int(4 * s)
        depth = a[live, k].astype(float)
        half = c[live, k].astype(float)
        miss = 1 - ndtr(1.2816 + np.log(depth / 0.00318) / 0.4) * ndtr(
            1.2816 + np.log(half / 0.020) / 0.4
        )
        w[live] *= miss
        mass = np.sum(w[(t >= l) & (t <= u)]) / len(t)
        assert abs(mass - float(x["witness_mass"])) < 1e-12
        masses.append(mass)
    # Independent window scan by right endpoint, with a direct sum for each witness.
    j = np.argsort(t[t < 40])
    ts = t[t < 40][j]
    ww = w[t < 40][j].astype(np.longdouble)
    cs = np.r_[np.longdouble(0), np.cumsum(ww)]
    right = cs[1:] - cs[np.searchsorted(ts, ts - 1, side="right")]
    assert min(masses[:7]) > masses[-1] + 1e-6
    assert abs(float(right.max() / len(t)) - masses[-1]) < 1e-12
    # In fact the maximising interval is exactly the last witness on the sample.
    jmax = right.argmax()
    assert ts[jmax] == u and ts[np.searchsorted(ts, u - 1, side="right")] == l
    print("Seven-return optimum on design sample", masses[-1])
    print("Smallest earlier witness", min(masses[:-1]))
    return masses


if __name__ == "__main__":
    verify()
