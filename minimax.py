"""Bracket the best empirical rolling peak with at most seven returns.
Lock the dates before new independent, larger randomized Sobol replicates.
"""

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from decisions import prepare, moving, pod, save
from schedule import GRID, construct
from model import cache, inputs, grow
import csv


def fit():
    data = np.load(cache / "main.npz")
    t = data["t"]
    j = np.flatnonzero(t < 40)
    j = j[t[j].argsort()]
    T = t[j]
    p = pod(data["a"][j].astype(float), data["c"][j].astype(float))
    prep = prepare(T)
    rows = []
    lo, hi = 0.0009, 0.001
    low_steps = None
    for target in ["low", "high"] + ["trial"] * 14:
        q = lo if target == "low" else hi if target == "high" else (lo + hi) / 2
        slots, steps, w = construct(T, p, len(t), q)
        m, start = moving(prep, w, len(t))
        if len(steps) > 7:
            lo = q
            low_steps = steps
        elif m <= q:
            hi = q
            best = GRID[slots]
        else:
            raise RuntimeError("Inconclusive cap, cannot infer feasibility")
        rows.append(
            dict(
                cap=q,
                bound=len(steps),
                peak=m,
                lo=lo,
                hi=hi,
                dates=" ".join(map(str, GRID[slots])),
            )
        )
    save("minimax_search", rows)
    save(
        "minimax_lower",
        [
            dict(
                k=i + 1,
                previous=r[0],
                lower=r[1],
                upper=r[2],
                latest=r[3],
                witness_mass=r[4],
            )
            for i, r in enumerate(low_steps)
        ],
    )
    print(lo, hi, best, flush=True)
    return best


def evaluation(best):
    plans = {"best7": best, "period2": np.arange(0.0, 40.0, 2.0)}
    with open("results/design.csv") as f:
        for row in csv.DictReader(f):
            if row["plan"] in ["cap100", "cap80"]:
                plans[row["plan"]] = np.fromstring(row["dates"], sep=" ")
    dates = np.unique(np.concatenate(list(plans.values())))
    reps = 16
    n = 2**18
    rows = []
    all_times = []
    weights = {}
    for i in range(reps):
        z = ndtri(qmc.Sobol(6, scramble=True, seed=98113 + i).random_base2(18))
        t, _, a, c = grow(inputs(z), times=dates)
        use = t < 40
        T = t[use]
        prep = prepare(T)
        P = pod(a[use].astype(float), c[use].astype(float))
        all_times.append(T)
        for label, plan in plans.items():
            prob = P[:, np.searchsorted(dates, plan)]
            for mode in ("nominal", "late30", "late90", "shared"):
                if mode == "shared":
                    w = 1 - prob.max(axis=1)
                else:
                    lag = 0 if mode == "nominal" else int(mode[4:]) / 365
                    w = np.prod(1 - prob * (T[:, None] > plan[None, :] + lag), axis=1)
                weights.setdefault((label, mode), []).append(w)
                peak, start = moving(prep, w, n)
                rows.append(
                    dict(
                        rep=i,
                        plan=label,
                        mode=mode,
                        rolling=peak,
                        start=start,
                        total=w.sum() / n,
                    )
                )
        print("rep", i, flush=True)
    save("confirmation_runs", rows)
    T = np.concatenate(all_times)
    prep = prepare(T)
    result = []
    for (label, mode), parts in weights.items():
        w = np.concatenate(parts)
        peak, start = moving(prep, w, n * reps)
        sub = [r for r in rows if r["plan"] == label and r["mode"] == mode]
        total_se = np.std([r["total"] for r in sub], ddof=1) / np.sqrt(reps)
        over = sum(r["rolling"] > 0.001 for r in sub)
        result.append(
            dict(
                plan=label,
                mode=mode,
                rolling=peak,
                start=start,
                total=w.sum() / (n * reps),
                total_se=total_se,
                over=over,
            )
        )
    save("confirmation", result)


if __name__ == "__main__":
    evaluation(fit())
