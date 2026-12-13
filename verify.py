"""Cross-check archived outputs, event membership, refinement and time scaling."""

import csv

import numpy as np

from decisions import BASE, OUT, moving, prepare, save
from model import cache, grow, inputs


def run():
    rows = list(csv.DictReader((OUT / "decisions.csv").open()))
    pos = {
        (x["run"], x["tool"], x["mode"], float(x["period"])): float(x["peak"])
        for x in rows
        if x["variant"] == "nominal"
    }
    checks = []
    for run in ["main", "air", "a1", "a3", "nopress", "xcs02", "xcs05"]:
        data = np.load(
            BASE
            / "inputs"
            / ("d6_results_" + ("main" if run == "air" else run) + ".npz")
        )
        env = "air" if run == "air" else "H2"
        for tool in ("EMAT", "UT"):
            for tag, mode in [("dep", "shared"), ("indep", "independent")]:
                for d, old in zip(
                    data["deltas"],
                    data[env + "_" + ("UT (" if tool == "UT" else tool) + "_" + tag],
                    strict=True,
                ):
                    value = pos[run, tool, mode, float(d)]
                    checks.append(
                        dict(
                            run=run,
                            tool=tool,
                            mode=mode,
                            period=d,
                            archive=old,
                            rebuilt=value,
                            absolute_error=abs(old - value),
                        )
                    )
    save("archive_comparison", checks)
    print("Checks", len(checks), "max error", max(r["absolute_error"] for r in checks))
    for k in ("main", "air", "a1", "a3", "nopress", "xcs02", "xcs05"):
        print(k, max(r["absolute_error"] for r in checks if r["run"] == k))
    original = np.load(BASE / "inputs/d6_paths_main.npz")
    out = []
    base = np.load(cache / "main.npz")
    for key in [
        "legacy",
        "air",
        "main",
        "fine",
        "outside",
        "plate",
        "stress",
        "a1",
        "a3",
        "nopress",
        "xcs02",
        "xcs05",
    ]:
        f = np.load(cache / (key + ".npz"))
        a = f["t"]
        b = (
            original["tf_air" if key == "air" else "tf_H2"]
            if key in ["legacy", "air", "main"]
            else base["t"]
        )
        err = abs(a / b - 1)
        out.append(
            dict(
                key=key,
                count=len(a),
                depth=sum(f["f"] == 0),
                diagram=sum(f["f"] == 1),
                entry=sum(f["f"] == 2),
                mean_40=np.mean(a < 40),
                max_error=err.max(),
                median_error=np.median(err),
                changed_bins=sum(np.minimum(a // 1, 40) != np.minimum(b // 1, 40)),
            )
        )
    save("paths", out)
    print("Times", [(r["key"], r["changed_bins"], r["max_error"]) for r in out[:4]])
    x = inputs(np.random.default_rng(61).normal(size=(300000, 6)))
    print(
        "ratio below 0.2",
        np.mean(x[:, 0] / x[:, 1] < 0.2),
        "R below 0.5",
        np.mean(x[:, 2] < 0.5),
    )
    u = x[:4096].copy()
    a = grow(u)[0]
    u[:, 3] *= 1.6
    b, f, *_ = grow(u)
    ratio = np.max(abs(a[f != 2] / b[f != 2] - 1.6))
    print("Scaling maximum absolute discrepancy", ratio)
    assert ratio < 1e-8
    for i in [3, 20, 100]:
        t = np.sort(np.random.default_rng(i).uniform(0, 40, i))
        w = np.random.default_rng(i + 5).uniform(size=i)
        value = moving(prepare(t), w, i)[0]
        brute = (
            max(w[(t >= l) & (t < l + 1)].sum() for l in np.r_[0, t[t <= 39], 39]) / i
        )
        assert abs(value - brute) < 1.0e-12
    assert len(checks) == 336 and max(r["absolute_error"] for r in checks) < 1.0e-9
    assert max(r["max_error"] for r in out[:2]) < 1.0e-9
    print("All checks passed")


if __name__ == "__main__":
    run()
