"""Audit the principal article claims from the small CSV files alone."""
import csv
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

ROOT = Path(__file__).resolve().parent / "results"


def read(name, **filters):
    with (ROOT / (name + ".csv")).open(newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == v if isinstance(v, str) else float(r[k]) == v
                       for k, v in filters.items())]


def main():
    rows = []

    def estimate(data, field, label, factor=1000, unit="per 1000"):
        x = [float(r[field]) * factor for r in data]
        assert len(x) == 16
        rows.append([label, unit, mean(x), stdev(x) / sqrt(len(x))])
        return mean(x)

    prefix = read("prefix")
    for field, printed in zip(
            ("year2", "before225", "before250", "part250", "part275"),
            (0.9526, 1.1903, 1.4281, 0.8328, 1.3355)):
        assert round(estimate(prefix, field, field), 4) == printed
    for field, printed in (("rolling_root", 2.0501), ("fixed_root", 2.5863)):
        assert round(estimate(prefix, field, field, 1, "years"), 4) == printed
    assert round(estimate(read("critical"), "joint", "critical_joint", 100, "%"), 3) == 89.984
    for anchor in ("nominal", "joint90"):
        for period in (2.5, 3):
            data = read("paired", anchor=anchor, period=period)
            for field in ("year3", "pre_year3"):
                estimate(data, field, f"{anchor}_{period}_{field}")
    for period, fixed, rolling in (
        (2, .960, .960), (2.25, .960, 1.200), (2.5, .960, 1.443),
        (2.75, 1.376, 1.665), (3, 1.887, 1.888), (3.25, 1.887, 2.109)):
        r, = read("pooled", anchor="nominal", period=period)
        assert round(float(r["peak"]) * 1000, 3) == fixed
        assert round(float(r["rolling"]) * 1000, 3) == rolling
    for r in read("pooled"):
        ys = read("pooled_annual", anchor=r["anchor"], period=float(r["period"]))
        assert len(ys) == 40
        assert abs(sum(float(y["p"]) for y in ys) - float(r["cumulative"])) < 1e-12
        assert max(float(y["p"]) for y in ys) <= float(r["rolling"]) + 1e-12
    for d, failures, field in ((2, 0, "rolling"), (2.25, 16, "rolling"), (2.5, 1, "peak")):
        data = read("scrambles", period=d, mode="independent", tool="EMAT")
        assert len(data) == 16 and sum(float(x[field]) > .001 for x in data) == failures
    grid = [r for r in read("decisions", run="main", mode="shared", tool="EMAT",
                           variant="nominal") if float(r["period"]) > 0]
    assert len(grid) == 160 and min(float(r["peak"]) for r in grid) > .001
    checks = read("archive_comparison")
    assert len(checks) == 336 and max(float(r["absolute_error"]) for r in checks) < 1e-9
    test = read("ode")
    assert len(test) == 512 and all(r["event"] == r["heun_event"] for r in test)
    assert max(float(r["error"]) for r in test) < 1.5e-5
    with (ROOT / "article_summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["quantity", "unit", "mean", "standard_error"])
        w.writerows(rows)
    print("Article checks passed.")


if __name__ == "__main__":
    main()
