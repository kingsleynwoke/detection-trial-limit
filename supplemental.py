"""Sensitivity of the response surface, sizing rule and early-window conclusions."""

import numpy as np
from scipy.special import ndtr, ndtri

from decisions import escape, moments, moving, pod, prepare, save
from model import cache, inputs


def main():
    data = np.load(cache / "main.npz")
    t = data["t"]
    n = len(t)
    T = t[t < 40]
    # Store only multiples of 2 years for the sizing checks.
    a = data["a"][t < 40, ::8].astype(float)
    c = data["c"][t < 40, ::8].astype(float)
    pre = prepare(T)
    base = pod(a, c)
    table = []
    for threshold in (0, 2, 4, 6):
        for fraction in (0.15, 0.2):
            q = (
                base
                if threshold == 0
                else base
                * np.nan_to_num(
                    ndtr((1000 * a - threshold) / (fraction * 15.9 / 1.2816))
                )
            )
            w = escape(q, 1, "independent")
            y, se = moments(T, w, n)
            table.append(
                dict(
                    accept=threshold,
                    fraction=fraction,
                    peak=max(y),
                    year=y.argmax() + 1,
                    rolling=moving(pre, w, n)[0],
                )
            )
    save("sizing", table)
    u = np.random.default_rng(61).normal(size=(n, 6))
    X = inputs(u)
    logb = np.log(t * X[:, 3])

    def C(x):
        return np.where(data["f"] == 2, 1.0, ndtr((np.log(x) - logb) / 0.35))

    p2 = C(2.0) - C(1.0)
    p3 = C(3.0) - C(2.0)
    rows = []
    for s in [0.2, 0.3, 0.4, 0.5, 0.6]:
        for joint in np.arange(75, 97, 1) / 100:
            z = ndtri(np.sqrt(joint))
            miss = 1 - pod(X[:, 0], X[:, 1], s=s, z=z)
            rows.append(
                dict(
                    s=s, joint=joint, year2=np.mean(p2 * miss), year3=np.mean(p3 * miss)
                )
            )
    save("surface", rows)
    rows = []
    for label, z in [("nominal", 1.2816), ("joint90", ndtri(np.sqrt(0.9)))]:
        miss = 1 - pod(X[:, 0], X[:, 1], z=z)
        for end in np.linspace(1.0, 3.5, 101):
            lower = C(end - 1) if end > 1 else 0
            rows.append(
                dict(anchor=label, end=end, window=np.mean((C(end) - lower) * miss))
            )
    save("windows", rows)
    # A reproducible numerical cross-check of direct detection simulations.
    rng = np.random.default_rng(2342)
    mask = (T >= 1) & (T < 2)
    q = base[mask, 0]
    direct = [(rng.random(len(q)) > q).sum() / n for _ in range(500)]
    save(
        "repair_check",
        [
            dict(
                n=n,
                trials=len(direct),
                conditional=(1 - q).sum() / n,
                direct=np.mean(direct),
                random_se=np.std(direct, ddof=1) / np.sqrt(len(direct)),
            )
        ],
    )


if __name__ == "__main__":
    main()
