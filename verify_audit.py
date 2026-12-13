"""Recompute the limiting log products directly, without bins or conditional sums."""

import numpy as np
from scipy.special import ndtr
from model import cache
from check_article import read


def check():
    original = [0, 1.75, 5.25, 9.25, 14.0, 19.25, 24.25, 31.75]
    new = [0, 1.75, 5.25, 9.25, 14.0, 19.5, 25.75, 32.5]
    eight = [0, 1.75, 4.75, 8.5, 12.75, 17.75, 22.75, 27.75, 32.75]
    lower = [0, 2, 6, 10.75, 16.5, 22.75, 29.75]
    endpoints = [2.25, 6.25, 11, 16.75, 23, 30, 40]
    table = read("audit_families")
    first = [
        (dates, float(r["start"]), float(r["end"]), rate, mix, float(r["log_e"]))
        for dates, rate, mix, r in zip(
            [original, eight, list(range(0, 40, 2)), np.arange(160) / 4],
            [-0.1, -0.1, -0.1, 0.18],
            [0, 0.03, 0, 1],
            table,
        )
    ]
    second = [(new, 31.499, 32.5, -0.1, 0, float(read("followup")[0]["upper_log_min"]))]
    for i, r in enumerate(read("followup_lower")):
        second.append(
            (lower[: i + 1], endpoints[i] - 1, endpoints[i], 0.18, 0, float(r["log_e"]))
        )
    for group, checks, reps, grid in [
        ("independent", first, 64, np.arange(160) / 4),
        ("follow", second, 60, np.unique(new + lower)),
    ]:
        scores = np.zeros(len(checks))
        for i in range(reps):
            with np.load(cache / f"{group}_{i:02d}.npz") as data:
                t = data["t"]
                a = data["a"]
                c = data["c"]
            for k, (dates, l, u, b, rho, reference) in enumerate(checks):
                sample = np.flatnonzero((t >= l) & (t < u))
                sel = np.ix_(sample, np.searchsorted(grid, dates))
                da = a[sel].astype(float)
                dc = c[sel].astype(float)
                v = ndtr(1.2816 + 2.5 * np.log(da / 0.00318)) * ndtr(
                    1.2816 + 2.5 * np.log(dc / 0.020)
                )
                p = np.nan_to_num(v)
                x = np.zeros(100000)
                x[sample] = (1 - rho) * np.prod(1 - p, axis=1) + rho * (
                    1 - p.max(axis=1)
                )
                scores[k] += np.sum(np.log1p(b * (x - 0.001)))
        diff = np.abs(scores - np.array([x[-1] for x in checks]))
        print(group, "maximum absolute discrepancy", max(diff))
        assert max(diff) < 1.0e-7


if __name__ == "__main__":
    check()
