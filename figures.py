"""Vector figures for the manuscript. Run from the repository root."""

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.special import ndtr

root = Path(__file__).resolve().parent
navy = "#16324A"
sea = "#007B77"
red = "#BE4B23"
grey = "#536776"
light = "#DCE7E9"
mpl.rcParams.update(
    {
        "font.size": 8.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.edgecolor": grey,
        "text.color": navy,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 9.2,
        "axes.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": 7.6,
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
    }
)


def read(file):
    return np.genfromtxt(
        root / "results" / (file + ".csv"),
        names=True,
        delimiter=",",
        dtype=None,
        encoding="utf-8",
    )


def panel(titles, h=2.62):
    fig, axes = plt.subplots(1, len(titles), figsize=(6.75, h))
    fig.subplots_adjust(left=0.088, right=0.976, top=0.835, bottom=0.20, wspace=0.31)
    for i, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title("(" + chr(97 + i) + ")  " + title, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=light, lw=0.6)
        ax.tick_params(length=2.5, width=0.65, pad=3, labelsize=7.6)
    return fig, axes


def finish(fig, key):
    fig.savefig(
        root / "figures" / (key + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def target(ax):
    ax.axhline(1.0, ls=(0, (4, 2)), lw=1, color=grey, zorder=1)


def timeline():
    fig, ax = plt.subplots(figsize=(6.7, 1.9))
    ax.set_xlim(-0.12, 3.54)
    ax.set_ylim(-0.35, 3.5)
    ax.axis("off")
    ax.axvspan(2.5, 3.48, color="#F2F5F6", ymin=0.14, ymax=0.84)
    for x in [0, 1, 1.5, 2, 2.5, 3]:
        ax.plot([x, x], [0.4, 2.78], ls=":", lw=0.75, c=grey, zorder=1)
        ax.text(x, 0.16, f"{x:g}", ha="center", va="top")
    for y, x, c, label in [
        (2.32, 1, navy, "Fixed year 2"),
        (1.63, 2, sea, "Fixed year 3"),
        (0.94, 1.5, red, "Rolling year"),
    ]:
        ax.add_patch(plt.Rectangle((x, y - 0.245), 1, 0.49, fc=c, zorder=2))
        ax.text(
            x + 0.5,
            y,
            label,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            size=8,
        )
    ax.plot([0, 3.47], [0.38, 0.38], lw=0.9, c=navy)
    for x, label in [(0, "Baseline inspection"), (2.5, "First return")]:
        ax.plot([x, x], [0.4, 2.86], lw=1.5, c=navy, zorder=1.5)
        ax.scatter(x, 2.86, color=navy, s=17, zorder=5)
        ax.text(x, 3.04, label, ha="left" if x == 0 else "center", weight="bold")
    ax.text(3.47, 0.16, "Years", ha="right", va="top")
    ax.text(
        0.08,
        1.55,
        "A missed flaw can\nreach the limit before\nthe next inspection.",
        ha="left",
        va="center",
        linespacing=1.35,
        size=8.2,
    )
    finish(fig, "timeline")


def models():
    fig, (a, b) = panel(["Growth per cycle", "Detection at the baseline"])
    k = np.geomspace(2, 32, 400)
    x = k * np.sqrt(1000)
    air = np.where(x < 196, 4.8e-18 * x**5.1, 5.86e-13 * x**2.88) * 0.001
    g = 3.5e-14 * (1 + 0.4286 * 0.5) / 0.5 * k**6.5
    hi = 1.5e-11 * 4 * k**3.66
    scale = np.sqrt(10 * np.exp(15.84e-6 * 1e7 / (8.314 * 293.15)) / 211)
    a.loglog(k, np.minimum(g, hi), color=grey, ls=":", label="Unscaled hydrogen")
    a.loglog(
        k,
        np.maximum(air, np.minimum(scale * g, hi)),
        color=red,
        label="Hydrogen with floor",
    )
    a.loglog(k, air, color=navy, ls="--", label="Air")
    a.set_xticks([2, 4, 8, 16, 32], ["2", "4", "8", "16", "32"])
    a.set_xlim(2, 32)
    a.set_xlabel(r"$\Delta K$ (MPa $\sqrt{\mathrm{m}}$)")
    a.set_ylabel("Growth rate (m/cycle)")
    a.legend(loc="upper left", borderaxespad=0.1)
    u = np.linspace(0.05, 7, 250)
    v = np.linspace(1, 85, 200)
    q = (
        ndtr(np.log(u / 3.18) / 0.4 + 1.2816)[None, :]
        * ndtr(np.log(v / 40) / 0.4 + 1.2816)[:, None]
    )
    b.grid(False)
    b.contourf(u, v, q, np.linspace(0, 1, 11), cmap="GnBu", alpha=0.67)
    ct = b.contour(u, v, q, [0.1, 0.5, 0.81, 0.9], colors=navy, linewidths=0.85)
    b.clabel(ct, fmt=lambda x: f"{x:.2g}", fontsize=7,
             manual=[(5.4, 14), (5.4, 24), (5.4, 34), (5.4, 41)])
    b.scatter(3.18, 40, s=23, facecolors=red, edgecolors="white", zorder=4)
    b.set(
        xlabel="Depth (mm)",
        ylabel="Surface length (mm)",
        xticks=[1, 2, 3, 4, 5, 6, 7],
        yticks=[10, 20, 40, 60, 80],
    )
    finish(fig, "model")


def comparison():
    table = read("pooled")
    fig, (a, b) = panel(["Two definitions of annual risk", "Timing of the peak"], 2.72)
    r = table[table["anchor"] == "nominal"]
    for col, label, c, marker in [
        ("peak", "Fixed years", navy, "o"),
        ("rolling", "Rolling year", red, "s"),
    ]:
        a.plot(
            r["period"], r[col] * 1e3, label=label, c=c, marker=marker, ms=4, lw=1.55
        )
    a.set(
        xlim=(1.95, 3.3),
        xticks=[2, 2.25, 2.5, 2.75, 3, 3.25],
        ylim=(0.6, 2.28),
        xlabel="Inspection interval (years)",
        ylabel="Peak per 1,000 initial flaws",
    )
    a.set_xticklabels(["2", "2.25", "2.5", "2.75", "3", "3.25"])
    target(a)
    a.legend(loc="upper left")
    y = read("pooled_annual")
    y = y[(y["anchor"] == "nominal") & (y["period"] == 2.5)][:10]
    b.bar(y["year"], y["p"] * 1e3, width=0.88, color=sea)
    peak = 1000 * r["rolling"][r["period"] == 2.5].item()
    b.plot([2, 3], [peak, peak], color=red, lw=3)
    b.text(3.2, peak, "Rolling peak", color=red, va="center", fontsize=8)
    b.set(
        ylim=(0, 1.65),
        xlim=(0.35, 10.65),
        xticks=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        xlabel="Fixed year at a 2.5-year interval",
        ylabel="Events per 1,000 initial flaws",
    )
    target(b)
    finish(fig, "decision")


def bounds():
    r = read("windows")
    fig, (a, b) = panel(
        ["Risk just before the first return", "Three-year inspection interval"]
    )
    for key, label, c, ls in [
        ("nominal", "81% joint", navy, "-"),
        ("joint90", "90% joint", red, "--"),
    ]:
        d = r[r["anchor"] == key]
        a.plot(d["end"], 1e3 * d["window"], label=label, c=c, ls=ls, lw=1.65)
    a.set(
        xlim=(1, 3.5),
        ylim=(0, 2.6),
        xlabel="First return (years)",
        ylabel="Pre-return year per 1,000 flaws",
    )
    target(a)
    a.legend(loc="upper left")
    surf = read("surface")
    for s, c, ls in zip(
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [grey, sea, navy, red, "#86568d"],
        [":", "-.", "-", "--", (0, (4, 1, 1, 1))],
    ):
        x = surf[surf["s"] == s]
        b.plot(x["joint"] * 100, x["year3"] * 1e3, c=c, ls=ls, label=f"{s:.1f}", lw=1.5)
    b.set(
        xlim=(75, 96),
        xlabel="Joint detection at nominal size (%)",
        ylabel="Year 3 per 1,000 initial flaws",
    )
    b.set_ylim(bottom=0)
    target(b)
    b.legend(
        ncol=1,
        loc="upper right",
        title="Width s",
        title_fontsize=7.3,
        borderaxespad=0.1,
        handlelength=1.7,
    )
    finish(fig, "bounds")


if __name__ == "__main__":
    timeline()
    models()
    comparison()
    bounds()
