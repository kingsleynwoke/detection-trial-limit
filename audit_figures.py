"""Model checks, with full-precision aggregate data from the scripts."""

from figures import read, panel, finish, navy, red, sea, grey, target, np


def uncertainty():
    fig, (a, b) = panel(
        ["Upper test for seven returns", "Sensitivity to dependence"], 2.97
    )
    fig.subplots_adjust(left=0.095, right=0.973, wspace=0.37)
    original = read("audit_windows")
    orig = original[original["claim"] == "best7"]
    new = read("followup_cover")
    for d, alpha, lab, col in [
        (orig, 0.025, "Original", red),
        (new, 0.01, "Revised", sea),
    ]:
        a.plot(
            d["start"],
            np.minimum(d["log_e"] + np.log(alpha), 60),
            lw=1,
            c=col,
            label=lab,
        )
    a.axhline(0, color=navy, ls="--", linewidth=0.85)
    a.set(
        xlim=(0, 40),
        ylim=(-4, 65),
        xlabel="Window start (years)",
        ylabel="Log evidence above threshold",
    )
    a.legend(
        loc="lower left",
        bbox_to_anchor=(0, 0.06),
        ncol=1,
        facecolor="white",
        frameon=True,
        framealpha=0.97,
        edgecolor="none",
    )
    d = read("dependence_curves")
    for name, color, lab, ls in [
        ("best7", red, "Seven", "-"),
        ("cap80", sea, "Eight", "--"),
        ("period2", navy, "Periodic", ":"),
    ]:
        u = d[(d["plan"] == name) & (d["share"] <= 0.1)]
        b.plot(
            u["share"] * 100, 1000 * u["peak"], color=color, lw=1.6, ls=ls, label=lab
        )
    target(b)
    b.set(
        xlim=(0, 10),
        ylim=(0.75, 1.42),
        xlabel="Mixture weight (%)",
        ylabel="Rolling peak per 1,000 flaws",
    )
    b.legend(loc="upper left", handlelength=1.5)
    finish(fig, "uncertainty")


def growth():
    fig, (a, b) = panel(["X65 base metal at 21 MPa", "Rate sensitivity at 10 MPa"], 2.9)
    fig.subplots_adjust(left=0.106, right=0.977, wspace=0.36)
    r = read("growth_trace")
    r = r[r["half_width"] == 2]
    a.set_yscale("log")
    a.plot(r["k"], r["model"], label="Model", lw=1.55, color=red)
    a.errorbar(
        r["k"],
        r["trace"],
        yerr=[r["trace"] - r["trace_low"], r["trace_high"] - r["trace"]],
        label="Graph reading",
        color=navy,
        fmt="o",
        ms=3,
        elinewidth=0.8,
        capsize=1.5,
    )
    a.legend(loc="upper left")
    a.set(
        xlabel=r"$\Delta K$ (MPa $\sqrt{\mathrm{m}}$)",
        ylabel="Growth rate (m/cycle)",
        xticks=[8, 10, 12, 14, 16, 18],
        ylim=(1.0e-8, 5.0e-6),
    )
    v = read("rate_sensitivity")
    for i, (name, lab, col) in enumerate(
        [
            ("period2", "Periodic", navy),
            ("best7", "Seven", red),
            ("cap80", "Eight", sea),
        ]
    ):
        u = v[v["plan"] == name]
        b.bar(
            np.arange(3) + 0.235 * (i - 1),
            u["peak"] * 1e3,
            width=0.22,
            color=col,
            label=lab,
        )
    b.set(
        xticks=[0, 1, 2],
        xticklabels=["0.5", "1.0", "1.5"],
        ylim=(0, 2.8),
        xlabel="Common rate multiplier",
        ylabel="Rolling peak per 1,000 flaws",
    )
    target(b)
    b.legend(loc="upper left")
    finish(fig, "growth_check")


if __name__ == "__main__":
    uncertainty()
    growth()
