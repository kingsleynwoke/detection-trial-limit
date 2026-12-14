"""Fixed independent audit. See AUDIT_PLAN.md for the decision rules."""

import numpy as np
from decisions import pod, save, prepare
from independent import REPS, BATCH
from model import cache
from schedule import GRID

N = REPS * BATCH
Q = 0.001
DATES = {
    "best7": [0, 1.75, 5.25, 9.25, 14, 19.25, 24.25, 31.75],
    "cap80": [0, 1.75, 4.75, 8.5, 12.75, 17.75, 22.75, 27.75, 32.75],
    "period2": np.arange(0, 40, 2),
    "period2.5": np.arange(0, 40, 2.5),
    "quarter": GRID,
    "lower": [0, 2, 6, 10.75, 16.5, 22.75, 29.75],
}
ENDS = [2.25, 6.25, 11, 16.75, 23, 30, 40]
RATES = {"A": 0.025, "B": 0.01, "C": 0.01, "D": 0.005}
STEP = 1000


def load_draws():
    pieces = []
    for i in range(REPS):
        with np.load(cache / f"independent_{i:02d}.npz") as data:
            t = data["t"]
            p = pod(data["a"].astype(float), data["c"].astype(float))
        assert np.all(t < 40) and np.all(t > 0)
        # The maximum under the shared uniform is always the last live visit.
        last = np.searchsorted(GRID, t, side="left") - 1
        np.testing.assert_array_equal(p.max(axis=1), p[np.arange(len(t)), last])
        w = {"T": t, "baseline": 1 - p[:, 0]}
        for name, dates in DATES.items():
            pd = p[:, np.searchsorted(GRID, dates)]
            if name == "lower":
                v = np.ones(len(t))
                for j, col in enumerate(pd.T):
                    v *= 1 - col
                    w["lower" + str(j)] = v.copy()
            else:
                w[name] = np.prod(1 - pd, axis=1)
                w[name + "_dep"] = 1 - pd.max(axis=1)
        pieces.append(w)
    return {k: np.concatenate([w[k] for w in pieces]) for k in pieces[0]}


def log_factor(y, b):
    # All observations outside a window have Y=0, including T>=40.
    return np.log1p(b * y / (1 - b * Q))


def score(y, b, n=N):
    return n * np.log1p(-b * Q) + np.sum(log_factor(y, b))


def covers(t, w, scale=STEP, n=N):
    # Exact floor(scale*t) for binary64 times without near-edge rounding errors.
    if np.finfo(np.longdouble).nmant >= 62:
        k = (t.astype(np.longdouble) * scale).astype(int)
    else:
        from decimal import Decimal
        prod = t * scale
        k = np.floor(prod).astype(int)
        near = np.flatnonzero(np.abs(prod - np.round(prod)) < 1e-11)
        for idx in near:
            k[idx] = int(Decimal(float(t[idx])) * scale)
    starts = np.arange(39 * scale + 1)
    ends = np.minimum(starts + scale + 1, 40 * scale)

    def sums(x):
        cs = np.r_[0, np.cumsum(np.bincount(k, weights=x, minlength=40 * scale))]
        return cs[ends] - cs[starts]

    return (
        starts / scale,
        ends / scale,
        sums(w) / n,
        n * np.log1p(0.1 * Q) + sums(log_factor(w, -0.1)),
    )


def profile(prep, w):
    order, starts, l, r = prep
    cs = np.r_[0.0, np.cumsum(w[order])]
    return (cs[r] - cs[l]) / N


def audit(W):
    T = W["T"]
    rows = []

    def record(group, claim, start, end, mu, log_e):
        rows.append(
            dict(
                group=group,
                claim=claim,
                start=start,
                end=end,
                mean=mu,
                log_e=log_e,
                required=np.log(1 / RATES[group]),
                passes=int(log_e >= np.log(1 / RATES[group])),
            )
        )

    def one(group, claim, w, lo, hi, b=0.18):
        x = w[(T >= lo) & (T < hi)]
        record(group, claim, lo, hi, x.sum() / N, score(x, b))

    for j, end in enumerate(ENDS):
        one("A", f"deadline_{j + 1}", W["lower" + str(j)], end - 1, end)
    one("C", "rolling_exclusion", W["baseline"], 1.25, 2.25)
    one("C", "fixed_exclusion", W["baseline"], 2, 2.75)
    for k in range(40):
        one("C", "fixed_2.5", W["period2.5"], k, k + 1, -0.1)
    one("D", "shared_quarterly", W["quarter_dep"], 12, 13)
    for group, key, rho in [
        ("A", "best7", 0.0),
        ("B", "cap80", 0.03),
        ("C", "period2", 0.0),
    ]:
        weights = (1 - rho) * W[key] + rho * W[key + "_dep"]
        u, v, m, e = covers(T, weights)
        for args in zip(u, v, m, e):
            record(group, key, *args)
    summary = []
    for g, rate in RATES.items():
        subset = [r for r in rows if r["group"] == g]
        worst = min(subset, key=lambda r: r["log_e"])
        summary.append(
            dict(
                **worst,
                tests=len(subset),
                alpha=rate,
                failed=sum(1 - r["passes"] for r in subset),
            )
        )
        print(summary[-1], flush=True)
    save("audit_families", summary)
    save("audit_windows", rows)
    save("audit_witnesses", [r for r in rows if r["claim"].startswith("deadline")])
    return rows


def sensitivity(W):
    """Exploratory worst dependence shares on this independent sample."""
    prep = prepare(W["T"])
    starts = prep[1]
    result = []
    lines = []
    for name in ("period2", "best7", "cap80", "quarter"):
        a = profile(prep, W[name])
        b = profile(prep, W[name + "_dep"])
        assert np.all(a <= b + 1.0e-12)
        ratio = np.divide(
            Q - a, b - a, out=np.full_like(a, np.inf), where=(b - a) > 1.0e-12
        )
        i = ratio.argmin()
        result.append(
            dict(
                plan=name,
                independent_peak=a.max(),
                dependent_peak=b.max(),
                limiting_share=np.clip(ratio[i], 0, 1),
                start=starts[i],
                independent_here=a[i],
                dependent_here=b[i],
                peak_at_3=(0.97 * a + 0.03 * b).max(),
            )
        )
        for rho in [
            0,
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
            0.06,
            0.07,
            0.08,
            0.09,
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            1,
        ]:
            curves = (1 - rho) * a + rho * b
            j = curves.argmax()
            lines.append(dict(plan=name, share=rho, peak=curves[j], start=starts[j]))
    save("dependence_limits", result)
    save("dependence_curves", lines)


if __name__ == "__main__":
    W = load_draws()
    audit(W)
    sensitivity(W)
