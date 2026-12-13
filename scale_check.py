"""Sensitivity to common rate multiplier. Scenarios do not calibrate the model."""

import numpy as np
from audit import DATES
from model import grow, inputs
from decisions import prepare, moving, pod, save
from followup import NEW


def run():
    x = inputs(np.random.default_rng(61).normal(size=(300000, 6)))
    plans = {k: np.asarray(DATES[k]) for k in ("period2", "best7", "cap80")}
    plans["revised7"] = NEW
    factors = (0.5, 1.0, 1.5)
    times = np.unique(
        np.concatenate([s * plan for s in factors for plan in plans.values()])
    )
    t, f, a, c = grow(x, times=times)
    rows = []
    for s in factors:
        ts = np.where(f == 2, t, t / s)
        mask = ts < 40
        T = ts[mask]
        prep = prepare(T)
        for label, plan in plans.items():
            idx = np.searchsorted(times, s * plan)
            p = pod(a[mask][:, idx].astype(float), c[mask][:, idx].astype(float))
            w = np.prod(1 - p, axis=1)
            peak, start = moving(prep, w, len(t))
            rows.append(
                dict(
                    plan=label, scale=s, peak=peak, start=start, total=w.sum() / len(t)
                )
            )
    save("rate_sensitivity", rows)


if __name__ == "__main__":
    run()
