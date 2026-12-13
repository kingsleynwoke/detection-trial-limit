"""External sizing comparison. No fitting of the X65 case to the seam data."""

import csv
import numpy as np
from scipy.special import ndtr
from model import BASE, cache
from decisions import save, prepare, pod, moving


def compare():
    records = []
    with open(BASE / "inputs/emat.csv") as f:
        for x in csv.DictReader(f):
            for tool in "MN":
                if not x[tool + "_pct"]:
                    continue
                truth = float(x["fracture_pct"])
                indicated = (
                    float(x[tool + "_pct"])
                    * float(x["nominal_in"])
                    / float(x["measured_in"])
                )
                nt = float(x["nominal_in"])
                mt = float(x["measured_in"])
                reading = float(x[tool + "_pct"])
                records.append(
                    dict(
                        id=x["id"],
                        tool=tool,
                        joint=x["joint"],
                        true_pct=truth,
                        indicated_pct=indicated,
                        error_pp=indicated - truth,
                        low_pct=(reading - 0.5) * nt / (mt + 0.0005),
                        high_pct=(reading + 0.5) * nt / (mt - 0.0005),
                    )
                )
    save("emat_pairs", records)
    rows = []
    for group in ("all", "below80", "single", "X52", "M", "N"):
        selected = [
            x
            for x in records
            if group == "all"
            or (group == "below80" and x["true_pct"] < 80)
            or (group == "single" and x["id"] not in ["5", "6", "10", "19"])
            or (group == "X52" and x["joint"] == "16-38")
            or x["tool"] == group
        ]
        err = np.array([x["error_pp"] for x in selected])
        for cut in [2, 4, 6]:
            pct = 100 * cut / 15.9
            pos = np.array([x["true_pct"] >= pct for x in selected])
            dec = np.array([x["indicated_pct"] >= pct for x in selected])
            assert all(abs(x["true_pct"] - pct) > 0.5 for x in selected)
            rows.append(
                dict(
                    min_lost=sum(
                        x["true_pct"] >= pct and x["high_pct"] < pct for x in selected
                    ),
                    max_lost=sum(
                        x["true_pct"] >= pct and x["low_pct"] < pct for x in selected
                    ),
                    group=group,
                    mm_equivalent=cut,
                    cutoff_pct=pct,
                    n=len(err),
                    under=sum(err < 0),
                    median_pp=np.median(err),
                    inside20=sum(abs(err) <= 20),
                    true_eligible=pos.sum(),
                    lost=sum(pos & ~dec),
                    extra=sum(~pos & dec),
                )
            )
    save("emat_thresholds", rows)
    return rows


def sensitivity():
    d = np.load(cache / "main.npz")
    t = d["t"]
    mask = t < 40
    T = t[mask]
    prep = prepare(T)
    a = d["a"][mask, ::8].astype(float)
    c = d["c"][mask, ::8].astype(float)
    p = pod(a, c)
    rows = []
    for threshold in (2, 4, 6):
        for bias in (0, -0.05, -0.10, -0.15):
            repair = ndtr((a * 1000 + bias * 15.9 - threshold) / (0.20 * 15.9 / 1.2816))
            weights = np.prod(1 - p * np.nan_to_num(repair), axis=1)
            roll, start = moving(prep, weights, len(t))
            rows.append(
                dict(
                    threshold_mm=threshold,
                    bias_fraction=bias,
                    rolling=roll,
                    start=start,
                    total=weights.sum() / len(t),
                )
            )
    save("bias", rows)


if __name__ == "__main__":
    compare()
    sensitivity()
