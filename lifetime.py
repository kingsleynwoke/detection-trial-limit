"""Exploratory paired lifetime comparison on the follow-up draws. No new test."""

import numpy as np
from followup import NEW, COUNT, SEED, SIZE, DATES
from model import cache, inputs, grow
from decisions import prepare, moving, pod, save


def paired_se(x, n):
    # Rows with T >= 40 contribute zeros. Their count is retained in n.
    return np.sqrt((np.dot(x, x) - x.sum() ** 2 / n) / (n * (n - 1)))


def run():
    schedules = {"period2": DATES["period2"], "revised7": NEW, "cap80": DATES["cap80"]}
    old = np.unique(np.r_[NEW, DATES["lower"]])
    dates = np.unique(np.concatenate([old, *schedules.values()]))
    prev = np.searchsorted(dates, old)
    rng = np.random.default_rng(SEED)
    parts = []
    for i in range(COUNT):
        z = rng.normal(size=(SIZE, 6))
        t, _, a, c = grow(inputs(z), times=dates)
        use = t < 40
        t, a, c = t[use], a[use], c[use]
        with np.load(cache / f"follow_{i:02d}.npz") as prior:
            np.testing.assert_array_equal(t, prior["t"])
            np.testing.assert_array_equal(a[:, prev], prior["a"])
            np.testing.assert_array_equal(c[:, prev], prior["c"])
        miss = 1 - pod(a.astype(float), c.astype(float))
        parts.append(
            [t]
            + [
                miss[:, np.searchsorted(dates, plan)].prod(axis=1)
                for plan in schedules.values()
            ]
        )
        if i % 10 == 0:
            print("Batch", i + 1, flush=True)
    t, *weights = map(np.concatenate, zip(*parts))
    n = SIZE * COUNT
    prep = prepare(t)
    rows = []
    for name, w in zip(schedules, weights):
        peak, start = moving(prep, w, n)
        ratio = w.sum() / weights[0].sum()
        diff = w - weights[0]
        decades = np.bincount((t // 10).astype(int), w, minlength=4) / n
        assert np.isclose(sum(decades), w.sum() / n, atol=1e-14, rtol=0)
        rows.append(
            dict(
                plan=name,
                paths=n,
                returns=len(schedules[name]) - 1,
                peak=peak,
                peak_start=start,
                total=w.sum() / n,
                total_se=paired_se(w, n),
                excess=diff.sum() / n,
                excess_se=paired_se(diff, n),
                ratio=ratio,
                ratio_se=paired_se(w - ratio * weights[0], n) / (weights[0].sum() / n),
                **{f"decade{k + 1}": p for k, p in enumerate(decades)},
            )
        )
    save("lifetime", rows)


if __name__ == "__main__":
    run()
