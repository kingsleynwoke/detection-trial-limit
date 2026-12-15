"""Audit the principal article claims from the small CSV files alone."""

import csv
from pathlib import Path
from statistics import mean, stdev
from math import sqrt

ROOT = Path(__file__).resolve().parent / "results"


def read(name, **filters):
    with (ROOT / (name + ".csv")).open(newline="") as stream:
        return [
            r
            for r in csv.DictReader(stream)
            if all(
                r[k] == v if isinstance(v, str) else float(r[k]) == v
                for k, v in filters.items()
            )
        ]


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
        (0.9526, 1.1903, 1.4281, 0.8328, 1.3355),
    ):
        assert round(estimate(prefix, field, field), 4) == printed
    for field, printed in (("rolling_root", 2.0501), ("fixed_root", 2.5863)):
        assert round(estimate(prefix, field, field, 1, "years"), 4) == printed
    assert (
        round(estimate(read("critical"), "joint", "critical_joint", 100, "%"), 3)
        == 89.984
    )
    for anchor in ("nominal", "joint90"):
        for period in (2.5, 3):
            data = read("paired", anchor=anchor, period=period)
            for field in ("year3", "pre_year3"):
                estimate(data, field, f"{anchor}_{period}_{field}")
    for period, fixed, rolling in (
        (2, 0.960, 0.960),
        (2.25, 0.960, 1.200),
        (2.5, 0.960, 1.443),
        (2.75, 1.376, 1.665),
        (3, 1.887, 1.888),
        (3.25, 1.887, 2.109),
    ):
        (r,) = read("pooled", anchor="nominal", period=period)
        assert round(float(r["peak"]) * 1000, 3) == fixed
        assert round(float(r["rolling"]) * 1000, 3) == rolling
    for r in read("pooled"):
        ys = read("pooled_annual", anchor=r["anchor"], period=float(r["period"]))
        assert len(ys) == 40
        assert abs(sum(float(y["p"]) for y in ys) - float(r["cumulative"])) < 1e-12
        assert max(float(y["p"]) for y in ys) <= float(r["rolling"]) + 1e-12
    for d, failures, field in (
        (2, 0, "rolling"),
        (2.25, 16, "rolling"),
        (2.5, 1, "peak"),
    ):
        data = read("scrambles", period=d, mode="independent", tool="EMAT")
        assert (
            len(data) == 16 and sum(float(x[field]) > 0.001 for x in data) == failures
        )
    grid = [
        r
        for r in read(
            "decisions", run="main", mode="shared", tool="EMAT", variant="nominal"
        )
        if float(r["period"]) > 0
    ]
    assert len(grid) == 160 and min(float(r["peak"]) for r in grid) > 0.001
    checks = read("archive_comparison")
    assert len(checks) == 336 and max(float(r["absolute_error"]) for r in checks) < 1e-9
    test = read("ode")
    assert len(test) == 512 and all(r["event"] == r["heun_event"] for r in test)
    assert max(float(r["error"]) for r in test) < 1.5e-5
    with (ROOT / "article_summary.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["quantity", "unit", "mean", "standard_error"])
        w.writerows(rows)
    for fname, count in (("design", "returns"), ("redesign", "count")):
        data = read(fname)
        assert [int(r[count]) for r in data] == [7, 8, 8, 9, 10, 11]
        assert all(int(r["feasible"]) for r in data)
    trial = read("minimax_lower")
    masses = [float(r["witness_mass"]) for r in trial]
    assert len(trial) == 8 and min(masses[:7]) > masses[-1]
    assert round(masses[-1] * 1000, 5) == 0.92181
    for name, m, total, over in [
        ("best7", 0.961, 25.834, 8),
        ("period2", 0.953, 6.238, 0),
        ("cap100", 0.997, 27.286, 16),
        ("cap80", 0.817, 21.919, 0),
    ]:
        (row,) = read("confirmation", plan=name, mode="nominal")
        assert round(1000 * float(row["rolling"]), 3) == m
        assert round(1000 * float(row["total"]), 3) == total
        obs = read("confirmation_runs", plan=name, mode="nominal")
        assert len(obs) == 16 and sum(float(x["rolling"]) > 0.001 for x in obs) == over
        assert abs(mean(float(x["total"]) for x in obs) - float(row["total"])) < 1e-12
    ext = read("emat_pairs")
    assert len(ext) == 17 and all(float(x["error_pp"]) < 0 for x in ext)
    assert [int(x["lost"]) for x in read("emat_thresholds", group="all")] == [0, 2, 7]
    families = read("audit_families")
    assert [row["group"] for row in families] == list("ABCD")
    assert [int(r["failed"]) for r in families] == [35, 0, 0, 0]
    assert [int(r["tests"]) for r in families] == [39008, 39001, 39043, 1]
    (summary,) = read("followup")
    assert int(summary["paths"]) == 6000000 and int(summary["passed"]) == 1
    assert round(float(summary["peak"]) * 1000, 3) == 0.961
    assert round(float(summary["total"]) * 1000, 3) == 26.239
    for dataset, count, column in [
        ("followup_lower", 7, "lower_log_min"),
        ("followup_cover", 39001, "upper_log_min"),
    ]:
        values = read(dataset)
        assert len(values) == count
        lowest = min(float(x["log_e"]) for x in values)
        assert (
            lowest > float(summary["required"])
            and abs(lowest - float(summary[column])) < 1e-10
        )
    trace = read("growth_trace", half_width=2)
    assert len(trace) == 12 and sum(float(x["ratio"]) > 1 for x in trace) == 11
    baseline, revised, eight = read("lifetime")
    for record, plan, nreturns, expected_peak, expected_total in [
        (baseline, "period2", 19, 0.951, 6.236),
        (revised, "revised7", 7, 0.961, 26.239),
        (eight, "cap80", 8, 0.816, 21.924),
    ]:
        assert record["plan"] == plan and int(record["paths"]) == 6000000
        assert int(record["returns"]) == nreturns
        total = float(record["total"])
        assert (
            abs(sum(float(record[f"decade{k}"]) for k in range(1, 5)) - total) < 1e-12
        )
        assert round(1000 * float(record["peak"]), 3) == expected_peak
        assert round(1000 * total, 3) == expected_total
        assert abs(float(record["excess"]) - total + float(baseline["total"])) < 1e-12
        assert abs(float(record["ratio"]) - total / float(baseline["total"])) < 1e-12
    for key in ["peak", "total"]:
        assert abs(float(summary[key]) - float(revised[key])) < 1e-12
    tail = sum(float(revised[k]) - float(baseline[k]) for k in ["decade3", "decade4"])
    assert round(tail / float(revised["excess"]) * 100, 1) == 63.4
    assert round(float(revised["excess"]) * 1000, 3) == 20.003
    assert round(float(revised["excess_se"]) * 1000, 3) == 0.024
    assert round(float(revised["ratio"]), 2) == 4.21
    pareto = read("pareto_joint")
    assert len(pareto) == 11
    p12 = read("pareto_joint", plan="pareto_12")[0]
    p14 = read("pareto_joint", plan="pareto_14")[0]
    p19 = read("pareto_joint", plan="pareto_19")[0]
    assert float(p12["c40_per_1000"]) < 10.0 and int(p12["above_16"]) == 0
    assert float(p14["rolling_per_1000"]) < 0.5 and float(p19["c40_per_1000"]) < 3.5
    assert float(p12["rho_star_pct"]) > 10.0 and float(p14["rho_star_pct"]) > 15.0
    freq_sat = [r for r in read("freq_bridge") if r["anchor"] == "sat"]
    freq_1hz = [r for r in read("freq_bridge") if r["anchor"] == "1Hz"]
    assert [int(r["min_returns"]) for r in freq_sat] == [7, 7, 7, 6, 4, 0]
    assert [int(float(r["longest_periodic_months"])) for r in freq_sat] == [24, 24, 30, 45, 96, 480]
    assert [int(r["min_returns"]) for r in freq_1hz] == [7, 10, 11, 12]
    r2_aud = read("r2_pareto_audit")
    assert len(r2_aud) == 3 and all(int(r["passed"]) == 1 for r in r2_aud)
    r2_open = read("r2_open_population")
    assert len(r2_open) == 12
    r2_weld = read("r2_weld_threshold")
    assert len(r2_weld) == 5 and float(r2_weld[1]["fad_pct"]) > 90.0
    print("Article checks passed.")


if __name__ == "__main__":
    main()
