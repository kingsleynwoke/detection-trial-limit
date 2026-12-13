"""One fixed follow-up using fresh draws after choosing dates on the earlier sample."""

import numpy as np
from model import cache, inputs, grow
from decisions import prepare, moving, save, pod
from audit import covers, DATES, ENDS, score

NEW = np.array([0.0, 1.75, 5.25, 9.25, 14.0, 19.5, 25.75, 32.5])
SIZE = 100000
COUNT = 60
SEED = 51092387


def run():
    dates = np.unique(np.r_[NEW, DATES["lower"]])
    n = COUNT * SIZE
    rng = np.random.default_rng(SEED)
    parts = []
    lower = [[] for _ in ENDS]
    for i in range(COUNT):
        z = rng.normal(size=(SIZE, 6))
        path = cache / f"follow_{i:02d}.npz"
        if not path.exists():
            t, _, a, c = grow(inputs(z), times=dates)
            valid = t < 40
            np.savez(path, t=t[valid], a=a[valid], c=c[valid])
        with np.load(path) as s:
            T = s["t"]
            miss = 1 - pod(s["a"].astype(float), s["c"].astype(float))
        w = miss[:, np.searchsorted(dates, NEW)].prod(axis=1)
        parts.append((T, w))
        y = np.ones(len(T))
        for k, end in enumerate(ENDS):
            y *= miss[:, np.searchsorted(dates, DATES["lower"][k])]
            lower[k].append(y[(T >= end - 1) & (T < end)])
        print(i, flush=True)
    t, w = map(np.concatenate, zip(*parts))
    start, end, mu, e = covers(t, w, n=n)
    rows = [
        dict(start=a, end=b, mean=m, log_e=value)
        for a, b, m, value in zip(start, end, mu, e)
    ]
    save("followup_cover", rows)
    checks = []
    for k, data in enumerate(lower):
        obs = np.concatenate(data)
        checks.append(
            dict(
                deadline=ENDS[k] - 0.25, mean=obs.sum() / n, log_e=score(obs, 0.18, n=n)
            )
        )
    save("followup_lower", checks)
    peak, loc = moving(prepare(t), w, n)
    low = min(row["log_e"] for row in checks)
    stats = dict(
        paths=n,
        peak=peak,
        peak_start=loc,
        total=w.sum() / n,
        cover_max=mu.max(),
        lower_log_min=low,
        upper_log_min=e.min(),
        upper_start=start[e.argmin()],
        required=np.log(100.0),
        passed=int(min(low, e.min()) >= np.log(100.0)),
    )
    save("followup", [stats])
    print(stats)


if __name__ == "__main__":
    run()
