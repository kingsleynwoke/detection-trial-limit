"""Fresh scrambled Sobol replications and conditional first-return bounds."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from decisions import escape, moments, moving, pod, prepare, save
from model import grow, inputs


def prefix(t, f, X, q):
    # Until the first revisit, T=B/X_C. Entry violations take one cycle.
    b = t * X[:, 3]
    log_b = np.log(b)

    def cdf(end):
        if end <= 0:
            return 0.0
        p = ndtr((np.log(end) - log_b) / 0.35)
        p[f == 2] = float(end > 1 / 1460)
        return np.mean(p * (1 - q))

    def rolling(x):
        return cdf(x) - cdf(x - 1)

    def third(x):
        return cdf(x) - cdf(2.0)

    return [
        rolling(1),
        rolling(2),
        rolling(2.25),
        rolling(2.5),
        rolling(3),
        third(2.5),
        third(2.75),
        brentq(lambda x: rolling(x) - 0.001, 1.5, 2.5),
        brentq(lambda x: third(x) - 0.001, 2.0, 3.0),
    ]


def run(rep, power):
    u = ndtri(qmc.Sobol(6, scramble=True, seed=23001 + rep).random_base2(power))
    X = inputs(u)
    grid = [1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
    years = np.unique(np.concatenate([np.arange(0.0, 40.0, d) for d in grid]))
    t, f, a, c = grow(X, times=years)
    q = pod(X[:, 0], X[:, 1])
    v = prefix(t, f, X, q)
    base = dict(
        rep=rep,
        n=len(t),
        year1=v[0],
        year2=v[1],
        before225=v[2],
        before250=v[3],
        year3=v[4],
        part250=v[5],
        part275=v[6],
        rolling_root=v[7],
        fixed_root=v[8],
    )
    fail = t < 40
    T = t[fail]
    p = pod(a[fail].astype(float), c[fail].astype(float))
    prep = prepare(T)
    rows = []
    for d in [-1, 0] + grid:
        for tool, mode in (
            [("UT", "independent"), ("EMAT", "independent")]
            if d == -1
            else [("EMAT", "independent"), ("EMAT", "shared")]
            if d == 2
            else [("EMAT", "independent")]
        ):
            if d <= 0:
                w = (
                    1 - pod(X[fail, 0], X[fail, 1], tool)
                    if d == -1
                    else np.ones(len(T))
                )
            else:
                w = escape(p[:, np.mod(years, d) == 0], 1, mode)
            y, _ = moments(T, w, len(t))
            roll, start = moving(prep, w, len(t))
            rows.append(
                dict(
                    rep=rep,
                    n=len(t),
                    period=d,
                    tool=tool,
                    mode=mode,
                    peak=y.max(),
                    year=y.argmax() + 1,
                    second=y[1],
                    third=y[2],
                    rolling=roll,
                    start=start,
                    late=max(y[int(np.ceil(max(0, d))) :]),
                    full=y.sum(),
                )
            )
    return base, rows


if __name__ == "__main__":
    bases = []
    allrows = []
    for i in range(16):
        b, rows = run(i, 16)
        print(i, round(b["rolling_root"], 4), round(b["fixed_root"], 4), flush=True)
        bases.append(b)
        allrows.extend(rows)
        save("scrambles", allrows)
        save("prefix", bases)
