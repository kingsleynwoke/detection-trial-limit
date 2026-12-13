"""Paired response surfaces, shape sensitivity and common-window risks."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from decisions import escape, moments, moving, pod, prepare, save
from model import grow, inputs


def run(rep, power=16):
    U = ndtri(qmc.Sobol(6, scramble=True, seed=42100 + rep).random_base2(power))
    X = inputs(U)
    periods = [2.0, 2.25, 2.50, 2.75, 3.0, 3.25]
    dates = np.unique(np.concatenate([np.arange(0.0, 40.0, d) for d in periods]))
    t, f, a, c = grow(X, times=dates)
    use = t < 40
    T = t[use]
    n = len(t)
    prep = prepare(T)
    m = np.log(t * X[:, 3])

    def C(x):
        return np.where(f == 2, 1.0, ndtr((np.log(x) - m) / 0.35))

    p2 = C(2.0) - C(1.0)
    p3 = C(3.0) - C(2.0)
    rows = []
    pooled = {}
    for label, z in [("nominal", 1.2816), ("joint90", ndtri(np.sqrt(0.9)))]:
        prob = pod(a[use].astype(float), c[use].astype(float), z=z)
        initial = 1 - pod(X[:, 0], X[:, 1], z=z)
        for d in periods:
            w = escape(prob[:, np.mod(dates, d) == 0], 1, "independent")
            y, se = moments(T, w, n)
            fixed = (w * ((T >= 2) & (T < 3))).sum() / n
            interval = (w * ((T >= d - 1) & (T < d))).sum() / n
            roll, start = moving(prep, w, n)
            smoothed = ((C(d) - C(d - 1)) * initial).mean()
            rows.append(
                dict(
                    rep=rep,
                    anchor=label,
                    period=d,
                    peak=max(y),
                    peak_year=1 + y.argmax(),
                    rolling=roll,
                    rolling_start=start,
                    year2=(p2 * initial).mean(),
                    year3=fixed,
                    prior=interval,
                    prior_integrated=smoothed,
                    pre_year3=((C(min(3.0, d)) - C(2.0)) * initial).mean(),
                )
            )
            pooled[(label, d)] = w
    pooled[("UT", -1)] = 1 - pod(X[use, 0], X[use, 1], "UT")
    # A conditional root for the three-year pre-return window, holding slope fixed.
    critical = brentq(
        lambda z: np.mean(p3 * (1 - pod(X[:, 0], X[:, 1], z=z))) - 0.001, 0.4, 3.0
    )
    return rows, (T, pooled), dict(rep=rep, z=critical, joint=ndtr(critical) ** 2)


def main():
    rows = []
    parts = []
    roots = []
    for rep in range(16):
        r, p, b = run(rep)
        rows += r
        parts.append(p)
        roots.append(b)
        print(rep, b["joint"], flush=True)
    save("paired", rows)
    save("critical", roots)
    T = np.concatenate([t for t, w in parts])
    pp = prepare(T)
    table = []
    annual = []
    for label, d in parts[0][1]:
        weights = np.concatenate([w[label, d] for t, w in parts])
        y, _ = moments(T, weights, 16 * 65536)
        roll, start = moving(pp, weights, 16 * 65536)
        table.append(
            dict(
                anchor=label,
                period=d,
                peak=max(y),
                year=y.argmax() + 1,
                rolling=roll,
                start=start,
                cumulative=sum(y),
            )
        )
        annual.extend(
            dict(anchor=label, period=d, year=k + 1, p=x) for k, x in enumerate(y)
        )
    save("pooled", table)
    save("pooled_annual", annual)


if __name__ == "__main__":
    main()
