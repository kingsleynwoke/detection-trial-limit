"""Dates, replication spread and selected destructive sizing comparisons."""

import numpy as np
from figures import plt, navy, sea, red, grey, read, panel, finish, target


def schedule_figure():
    fig, (a, b) = panel(["When inspections occur", "Peak on new simulations"], 2.96)
    fig.subplots_adjust(left=0.133, wspace=0.31, right=0.984)
    tables = read("design")
    search = read("minimax_search")
    best = search[search["bound"] == 7][-1]
    designs = [
        np.arange(2, 40, 2),
        np.fromstring(tables[0]["dates"], sep=" ")[1:],
        np.fromstring(best["dates"], sep=" ")[1:],
        np.fromstring(tables[2]["dates"], sep=" ")[1:],
    ]
    all_reps = read("confirmation_runs")
    combined = read("confirmation")
    for ax in (a, b):
        ax.set_ylim(-0.6, 3.8)
        ax.set_yticks(range(4))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for i, (label, col, dates) in enumerate(
        zip(["period2", "cap100", "best7", "cap80"], [navy, grey, red, sea], designs)
    ):
        y = 3 - i
        a.vlines(dates, y - 0.24, y + 0.24, lw=1.6, color=col)
        sub = all_reps[(all_reps["plan"] == label) & (all_reps["mode"] == "nominal")]
        r = combined[(combined["plan"] == label) & (combined["mode"] == "nominal")][0]
        b.scatter(
            np.sort(sub["rolling"]) * 1e3,
            y + np.tile([-0.17, 0.17, -0.07, 0.07], 4),
            s=9,
            color=col,
            alpha=0.60,
        )
        b.scatter(
            r["rolling"] * 1e3,
            y,
            marker="D",
            s=30,
            facecolor=col,
            edgecolor="white",
            linewidth=0.65,
            zorder=4,
        )
    a.set_yticklabels(["Eight", "Minimax", "Latest", "Periodic"])
    a.set(xlim=(0, 40), xticks=[0, 10, 20, 30, 40], xlabel="Years from baseline")
    b.set_yticklabels([])
    b.axvline(1, ls="--", c=grey, lw=1)
    b.set(
        xlim=(0.76, 1.12),
        xticks=[0.8, 0.9, 1, 1.1],
        xlabel="Rolling peak per 1,000 flaws",
    )
    b.scatter([], [], color=navy, marker="D", s=17, label="Pooled")
    b.scatter([], [], color=navy, s=9, label="Replicate")
    b.legend(loc="lower right", borderaxespad=0.12)
    finish(fig, "schedules")


def sizing():
    fig, (a, b) = panel(["EMAT and fracture surface", "Effect of sizing bias"], 2.92)
    fig.subplots_adjust(wspace=0.38)
    r = read("emat_pairs")
    a.plot([0, 100], [0, 100], lw=0.95, ls="--", color=grey)
    for tool, col, m in [("M", navy, "o"), ("N", red, "^")]:
        u = r[r["tool"] == tool]
        a.scatter(
            u["true_pct"],
            u["indicated_pct"],
            color=col,
            s=22,
            marker=m,
            edgecolor="white",
            lw=0.4,
            label="Tool " + tool,
        )
    a.set(
        xlim=(0, 103),
        ylim=(0, 103),
        xlabel="Fracture depth (% of wall)",
        ylabel="EMAT depth (% of wall)",
    )
    a.legend(loc="upper left")
    b.set(
        xlabel="Mean undercall (% of wall)",
        ylabel="Rolling peak per 1,000 flaws",
        ylim=(0, 15),
        xticks=[0, 5, 10, 15],
    )
    u = read("bias")
    for cut, col, m in [(6, red, "s"), (4, sea, "^"), (2, navy, "o")]:
        z = u[u["threshold_mm"] == cut]
        b.plot(
            -z["bias_fraction"] * 100,
            z["rolling"] * 1e3,
            color=col,
            marker=m,
            ms=3.3,
            lw=1.4,
            label=str(cut) + " mm",
        )
    b.legend(loc="lower right", ncol=3, fontsize=7, columnspacing=0.8, handlelength=1.2)
    finish(fig, "sizing")


if __name__ == "__main__":
    schedule_figure()
    sizing()
