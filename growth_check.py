"""Graphical check at the pressure and temperature of the DOE experiment."""

import numpy as np
from decisions import BASE, save


def prediction(k, pressure=21.0, temp=295.0, ratio=0.5):
    x = k * np.sqrt(1000)
    air = 0.001 * np.where(x < 196, 4.8e-18 * x**5.1, 5.86e-13 * x**2.88)
    fugacity = pressure * np.exp(15.84e-6 * pressure * 1.0e6 / (8.314 * temp))
    lo = (
        3.5e-14
        * (1 + 0.4286 * ratio)
        / (1 - ratio)
        * k**6.5
        * np.sqrt(fugacity / 211.0)
    )
    hi = 1.5e-11 * (1 + 2 * ratio) / (1 - ratio) * k**3.66
    return np.maximum(air, np.minimum(lo, hi))


def rates(y):
    # The source axis is in mm/cycle, our values in m/cycle.
    return 10.0 ** (-5.0 - (y - 37.5) / 96.8)


def run():
    data = np.genfromtxt(BASE / "inputs/x65_trace.csv", names=True, delimiter=",")
    rows = []
    for width in [1, 2, 3]:
        sel = data[data["half_width"] == width]
        obs = rates(sel["row_median"])
        model = prediction(sel["k"])
        ratio = model / obs
        print(
            width, len(sel), np.median(ratio), ratio.min(), ratio.max(), sum(ratio > 1)
        )
        for r, y, m in zip(sel, obs, model):
            rows.append(
                dict(
                    k=int(r["k"]),
                    half_width=width,
                    trace=y,
                    model=m,
                    ratio=m / y,
                    trace_low=rates(r["row_bottom"]),
                    trace_high=rates(r["row_top"]),
                )
            )
    save("growth_trace", rows)


if __name__ == "__main__":
    run()
