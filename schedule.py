"""Finite-grid certificates for rolling caps and independent numerical replications."""

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from decisions import prepare, moving, pod, save
from model import cache, inputs, grow

GRID = np.arange(160) / 4
LIMITS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def construct(t, p, n, cap, grid=GRID):
    """t sorted in [0,H). Returns dates and witnesses for the lower bound."""
    assert grid[0] == 0 and np.all(np.diff(t) >= 0)
    # mass of events in (t_j - 1,t_j], with pre-prefix events removed
    left = np.searchsorted(t, t - 1, side="right")
    weight = 1.0 - p[:, 0]
    slots = [0]
    witnesses = []
    while True:
        base = np.searchsorted(t, grid[slots[-1]], side="right")
        cs = np.r_[0.0, np.cumsum(weight)]
        totals = cs[1:] - cs[np.maximum(left, base)]
        bad = np.flatnonzero(totals > cap * n)
        if not len(bad):
            return slots, witnesses, weight
        j = bad[0]
        idx = np.searchsorted(grid, t[j], side="left") - 1
        if idx <= slots[-1]:
            raise ValueError("No later grid date before forced event")
        # Strengthen the witness up to, but including, the next grid slot.
        stop = (
            np.searchsorted(t, grid[idx + 1], side="right")
            if idx + 1 < len(grid)
            else len(t)
        )
        j = j + np.argmax(totals[j:stop])
        witnesses.append(
            (
                grid[slots[-1]],
                float(t[max(base, left[j])]),
                float(t[j]),
                grid[idx],
                float(totals[j] / n),
            )
        )
        slots.append(idx)
        weight = weight * (1.0 - p[:, idx])


def design():
    d = np.load(cache / "main.npz")
    t = d["t"]
    j = np.flatnonzero(t < 40)
    j = j[t[j].argsort()]
    T = t[j]
    a = d["a"][j].astype(float)
    c = d["c"][j].astype(float)
    p = pod(a, c)
    valid = np.isfinite(a[:, 1:])
    assert np.all(((np.diff(p, axis=1) >= -1.0e-12) | ~valid))
    prep = prepare(T)
    rows = []
    cert = []
    plans = {
        "period2": np.arange(0.0, 40.0, 2.0),
        "period2.5": np.arange(0.0, 40.0, 2.5),
    }
    for cap in LIMITS:
        slots, steps, w = construct(T, p, len(t), cap / 1000)
        dates = GRID[slots]
        label = f"cap{int(cap * 100)}"
        plans[label] = dates
        for i, (prev, lo, hi, visit, mass) in enumerate(steps):
            cert.append(
                dict(
                    plan=label,
                    k=i + 1,
                    previous=prev,
                    lower=lo,
                    upper=hi,
                    latest=visit,
                    witness_mass=mass,
                )
            )
        roll, start = moving(prep, w, len(t))
        rows.append(
            dict(
                plan=label,
                cap=cap / 1000,
                returns=len(steps),
                peak=roll,
                start=start,
                feasible=int(roll <= cap / 1000),
                total=w.sum() / len(t),
                dates=" ".join(map(str, dates)),
            )
        )
        print(rows[-1], flush=True)
    save("design", rows)
    save("certificates", cert)
    return plans


def validate(plans):
    """Freeze dates on the original sample, evaluate them on new scrambles."""
    parts = []
    runs = []
    N = 2**16
    for rep in range(16):
        Z = ndtri(qmc.Sobol(6, scramble=True, seed=77100 + rep).random_base2(16))
        t, _, a, c = grow(inputs(Z), times=GRID)
        use = t < 40
        T = t[use]
        prep = prepare(T)
        P = pod(a[use].astype(float), c[use].astype(float))
        parts.append((T, P))
        for label, dates in plans.items():
            w = np.prod(1 - P[:, np.searchsorted(GRID, dates)], axis=1)
            roll, start = moving(prep, w, N)
            runs.append(
                dict(rep=rep, plan=label, rolling=roll, start=start, total=w.sum() / N)
            )
        print("replicate", rep, flush=True)
    save("schedule_replications", runs)
    n = N * 16
    times = np.concatenate([x[0] for x in parts])
    order = times.argsort()
    T = times[order]
    p = np.concatenate([x[1] for x in parts])[order]
    del parts
    prep = prepare(T)
    rows = []
    for label, dates in plans.items():
        prob = p[:, np.searchsorted(GRID, dates)]
        for mode in ("nominal", "shared", "late30", "late90"):
            if mode == "nominal":
                w = np.prod(1 - prob, axis=1)
            elif mode == "shared":
                w = 1 - prob.max(axis=1)
            else:
                # A detected flaw remains active until repair completion.
                lag = int(mode[4:]) / 365
                w = np.prod(1 - prob * (T[:, None] > dates[None, :] + lag), axis=1)
            roll, start = moving(prep, w, n)
            fixed = np.bincount(T.astype(int), w, minlength=40) / n
            rows.append(
                dict(
                    plan=label,
                    mode=mode,
                    returns=len(dates) - 1,
                    peak=max(fixed),
                    rolling=roll,
                    start=start,
                    total=w.sum() / n,
                )
            )
    save("schedule_test", rows)
    # New optimisations on the test sample are distinct from the fixed-plan test.
    checks = []
    witnesses = []
    for cap in LIMITS:
        slots, steps, w = construct(T, p, n, cap / 1000)
        peak, start = moving(prep, w, n)
        checks.append(
            dict(
                cap=cap / 1000,
                count=len(steps),
                roll=peak,
                total=w.sum() / n,
                feasible=int(peak <= cap / 1000),
                dates=" ".join(map(str, GRID[slots])),
            )
        )
        for i, (prev, lo, hi, visit, mass) in enumerate(steps):
            witnesses.append(
                dict(
                    cap=cap / 1000,
                    k=i + 1,
                    previous=prev,
                    lower=lo,
                    upper=hi,
                    latest=visit,
                    witness_mass=mass,
                )
            )
    save("redesign", checks)
    save("redesign_certificates", witnesses)


if __name__ == "__main__":
    validate(design())
