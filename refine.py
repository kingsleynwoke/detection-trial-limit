"""Exploratory search for an alternative with greater margin on the first audit."""

import numpy as np
from audit import REPS, N, cache, GRID, Q
from decisions import pod, save


def search():
    base = [0, 1.75, 5.25, 9.25, 14]
    trial = [
        (a, b, c)
        for a in [19.25, 19.5]
        for b in np.arange(24.25, 25.76, 0.25)
        for c in np.arange(31.75, 32.76, 0.25)
    ]
    slots = sorted(set(base + [v for row in trial for v in row]))
    ends = np.arange(100, 4001)
    runs = np.zeros((len(trial), 4000))
    for batch in range(REPS):
        with np.load(cache / f"independent_{batch:02d}.npz") as data:
            t = data["t"]
            ix = np.searchsorted(GRID, slots)
            m = 1 - pod(data["a"][:, ix].astype(float), data["c"][:, ix].astype(float))
        initial = m[:, : len(base)].prod(axis=1)
        w = dict(zip(slots, m.T))
        bins = (t * 100).astype(int)
        for j, (a, b, c) in enumerate(trial):
            runs[j] += np.bincount(bins, initial * w[a] * w[b] * w[c], minlength=4000)
    values = []
    for dates, hist in zip(trial, runs):
        cs = np.r_[0, np.cumsum(hist)] / N
        peaks = cs[ends] - cs[ends - 100]
        values.append(
            dict(
                v5=dates[0],
                v6=dates[1],
                v7=dates[2],
                peak=max(peaks),
                start=peaks.argmax() / 100,
                total=cs[-1],
            )
        )
    values.sort(key=lambda r: r["peak"])
    save("refinement", values)
    print(values[:2])


if __name__ == "__main__":
    search()
