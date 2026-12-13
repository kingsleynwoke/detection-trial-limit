"""Independent adaptive integration in physical depth, without the log-depth mesh."""

from math import exp, pi, sqrt

import numpy as np
from scipy.integrate import solve_ivp

from decisions import save
from model import H, P, grow, inputs


def solve(row, gas):
    a0, c0, r, mult, kmat, sy = row
    t = 0.0159

    def geometry(a, c):
        q = min(a / c, 1.0)
        b = a / t
        x = c**2 / ((0.305 - t / 2) * t)
        M = sqrt(1 + 1.255 * x - 0.0135 * x * x) if x <= 25 else 3.3 + 0.064 * x
        bulge = (1 - b / M) / (1 - b)
        F = (
            1.13
            - 0.09 * q
            + (0.89 / (0.2 + q) - 0.54) * b**2
            + (0.5 - 1 / (0.65 + q) + 14 * (1 - q) ** 24) * b**4
        )
        K = H * sqrt(pi * a / (1 + 1.464 * q**1.65)) * F * bulge
        return K, K * sqrt(q) * (1.1 + 0.35 * b * b), H * bulge / sy

    def event(a, y):
        K, _, l = geometry(a, y[0])
        f = (0.3 + 0.7 * exp(-min(0.6, 207 / sy) * l**6)) / sqrt(1 + 0.5 * l * l)
        return min(f - K / kmat, (1 + 531 / 448) / 2 - l)

    event.terminal = True

    def growth(K):
        d = K * (1 - r)
        x = d * sqrt(1000)
        air = (4.8e-18 * x**5.1 if x < 196 else 5.86e-13 * x**2.88) / 1000
        h = min(
            3.5e-14 * (1 + 0.4286 * r) * d**6.5 * P, 1.5e-11 * (1 + 2 * r) * d**3.66
        ) / (1 - r)
        return mult * (max(h, air) if gas else air)

    def ode(a, y):
        k, l, _ = geometry(a, y[0])
        v = growth(k)
        return (growth(l) / v, 1 / v)

    if a0 >= 0.8 * t or event(a0, [c0, 0]) <= 0:
        return 1 / 1460, 2
    z = solve_ivp(
        ode,
        [a0, 0.8 * t],
        [c0, 0.0],
        rtol=1.0e-10,
        atol=[1.0e-13, 1.0e-8],
        events=event,
        max_step=t / 60,
    )
    assert z.success
    return z.y[1, -1] / 1460, int(z.status == 1)


def main():
    out = []
    for gas in (True, False):
        u = np.random.default_rng(1083).normal(size=(256, 6))
        X = inputs(u, gas=gas)
        y, flags, *_ = grow(X, gas=gas)
        for i, row in enumerate(X):
            ref, event = solve(row, gas)
            out.append(
                dict(
                    gas=int(gas),
                    sample=i,
                    adaptive=ref,
                    heun=y[i],
                    event=event,
                    heun_event=flags[i],
                    error=abs(y[i] / ref - 1),
                )
            )
        print(gas, max(r["error"] for r in out if r["gas"] == gas), flush=True)
    save("ode", out)


if __name__ == "__main__":
    main()
