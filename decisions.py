"""Per-initial-flaw probabilities on fixed and moving one-year windows."""

import csv

import numpy as np
from scipy.special import ndtr, ndtri

from model import BASE, cache

OUT = BASE / "results"


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pod(a, c, tool="EMAT", s=0.4, z=1.2816, accept=0.0):
    d, l, se = (3.18, 40, 2.385 / 1.2816) if tool == "EMAT" else (1, 20, 1 / 1.6449)
    q = ndtr(np.log(a * 1000 / d) / s + z) * ndtr(np.log(c * 2000 / l) / s + z)
    if accept > 0:
        q *= ndtr((a * 1000 - accept) / se)
    return np.nan_to_num(q, nan=0.0)


def escape(p, step, mode):
    if step == 0:
        return np.ones(len(p))
    if step == -1:
        return 1 - p[:, 0]
    idx = p[:, ::step]
    if mode == "shared":
        return 1 - idx.max(axis=1)
    if mode != "independent":
        raise ValueError(mode)
    return np.prod(1.0 - idx, axis=1)


def moments(t, w, n):
    k = t.astype(int)
    a = np.bincount(k, w, minlength=40) / n
    b = np.bincount(k, w * w, minlength=40) / n
    return a, np.sqrt(np.maximum(0, (b - a * a) / (n - 1)))


def prepare(t):
    order = np.argsort(t)
    y = t[order]
    left = np.flatnonzero(np.r_[True, np.diff(y) > 0] & (y <= 39))
    starts = np.r_[y[left], 39.0]
    l = np.r_[left, y.searchsorted(39.0)]
    r = y.searchsorted(starts + 1.0, side="left")
    return order, starts, l, r


def moving(prepared, w, n):
    order, starts, l, r = prepared
    cum = np.r_[0.0, np.cumsum(w[order])]
    total = cum[r] - cum[l]
    k = total.argmax()
    return total[k] / n, starts[k]


def analyse(key, full=True):
    data = np.load(cache / (key + ".npz"))
    t = data["t"]
    n = len(t)
    use = t < 40
    T = t[use]
    a = data["a"][use].astype(float)
    c = data["c"][use].astype(float)
    if key == "air":
        u = np.random.default_rng(61).normal(size=(n, 6))
        lr = np.exp(-1.5 * u[use, 0] - u[use, 3] - 1.625)
    else:
        lr = np.ones(len(T))
    prep = prepare(T)
    dt = data["times"][1]
    result = []
    traces = []

    def record(label, tool, mode, d, p):
        w = lr * escape(p, int(round(d / dt)) if d > 0 else d, mode)
        y, se = moments(T, w, n)
        i = int(y.argmax())
        r, s = moving(prep, w, n)
        result.append(
            dict(
                run=key,
                variant=label,
                tool=tool,
                mode=mode,
                period=d,
                peak=y[i],
                year=i + 1,
                se=se[i],
                rolling=r,
                start=s,
                cumulative=y.sum(),
            )
        )
        if label == "nominal" and d in (
            0,
            -1,
            0.25,
            0.5,
            1,
            1.5,
            2,
            2.25,
            2.5,
            3,
            4,
            20,
        ):
            traces.extend(
                dict(run=key, tool=tool, mode=mode, period=d, year=k + 1, p=x, se=se[k])
                for k, x in enumerate(y)
            )

    for tool in ["EMAT", "UT"] if full else ["EMAT"]:
        p = pod(a, c, tool)
        for mode in ("independent", "shared"):
            grid = [-1, 0, 1, 2, 3, 4, 20]
            if full:
                grid = [-1, 0, 0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 13, 20]
            if full and key == "main":
                grid = [-1, 0] + [k * 0.25 for k in range(1, 161)]
            if full and key in ("a1", "a3"):
                grid = [-1, 0] + [k * 0.25 for k in range(1, 81)]
            for d in grid:
                record("nominal", tool, mode, d, p)
        del p
    if key == "main":
        for name, options in [
            ("joint90", dict(z=ndtri(np.sqrt(0.9)))),
            ("s02", dict(s=0.2)),
            ("s06", dict(s=0.6)),
            ("repair2", dict(accept=2)),
            ("repair4", dict(accept=4)),
            ("repair6", dict(accept=6)),
        ]:
            p = pod(a, c, "EMAT", **options)
            for d in (
                -1,
                0.25,
                0.5,
                0.75,
                1,
                1.25,
                1.5,
                1.75,
                2,
                2.25,
                2.5,
                2.75,
                3,
                4,
            ):
                record(name, "EMAT", "independent", d, p)
            del p
    return result, traces


def main():
    rows = []
    curves = []
    for key in [
        "main",
        "air",
        "a1",
        "a3",
        "nopress",
        "outside",
        "stress",
        "plate",
        "fine",
        "xcs02",
        "xcs05",
    ]:
        a, b = analyse(
            key, key in ("main", "air", "a1", "a3", "nopress", "xcs02", "xcs05")
        )
        rows += a
        curves += b
        print(
            key,
            [
                (
                    r["period"],
                    round(1000 * r["peak"], 5),
                    r["year"],
                    round(1000 * r["rolling"], 5),
                )
                for r in a
                if r["period"] in (-1, 2, 2.25, 2.5)
                and r["variant"] == "nominal"
                and r["mode"] == "independent"
                and r["tool"] == "EMAT"
            ],
            flush=True,
        )
        save("decisions", rows)
        save("annual", curves)


if __name__ == "__main__":
    main()
