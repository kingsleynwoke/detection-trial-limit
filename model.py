"""Reproduce the two-axis fatigue calculation, using metres, MPa and years."""

import ctypes as ct
import os
import subprocess
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
cache = BASE / "cache"
cache.mkdir(exist_ok=True)
os.environ.setdefault("OMP_NUM_THREADS", "4")
lib = cache / "growth.so"


def build():
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-fopenmp",
            str(BASE / "growth.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )


import shutil

calc = None
if shutil.which(os.environ.get("CXX", "g++")) is not None:
    if not lib.exists() or lib.stat().st_mtime < (BASE / "growth.cpp").stat().st_mtime:
        build()
    calc = ct.CDLL(str(lib)).grow
    ptr = ct.c_void_p
    calc.argtypes = [
        ct.c_long,
        ptr,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ptr,
        ptr,
        ct.c_int,
        ptr,
        ptr,
        ptr,
    ]
    calc.restype = None
H = 10 * 610 / (2 * 15.9)
P = np.sqrt(10 * np.exp(15.84e-6 * 1e7 / (8.314 * 293.15)) / 211)


def inputs(u, med=2.0, sigma=0.35, gas=True):
    return np.ascontiguousarray(
        np.column_stack(
            [
                med * 0.001 * np.exp(0.4 * u[:, 0]),
                med * 0.005 * np.exp(0.4 * u[:, 0] + 0.3 * u[:, 1]),
                np.clip(5 + 0.5 * u[:, 2], 1, 9.5) / 10,
                np.exp(sigma * u[:, 3]),
                (100 if gas else 200) * np.exp(0.15 * u[:, 4]),
                490 * np.exp(0.05 * u[:, 5]),
            ]
        )
    )


def _grow_numpy(X, gas, steps, geom, hoop, pressure, times):
    """Exact vectorized NumPy mirror of growth.cpp for platforms without g++."""
    wall, diameter, pi, per_year = 0.0159, 0.610, np.pi, 1460.0
    n = len(X)
    a0 = X[:, 0].copy()
    c0 = X[:, 1].copy()
    R = X[:, 2]
    xc = X[:, 3]
    K = X[:, 4]
    sy = X[:, 5]
    ds = hoop * (1.0 - R)
    lo = 3.5e-14 * (1.0 + 0.4286 * R) / (1.0 - R) * pressure
    hi = 1.5e-11 * (1.0 + 2.0 * R) / (1.0 - R)
    mu = np.minimum(207.0 / sy, 0.6)
    lim = (1.0 + 531.0 / 448.0) / 2.0

    def shape(aa, cc):
        r = np.minimum(1.0, aa / cc)
        x = aa / wall
        x2 = x * x
        denom_d = diameter if geom == 1 else (diameter - wall)
        z = 4.0 * cc * cc / (denom_d * wall)
        mt = np.where(z <= 50.0, np.sqrt(np.maximum(1.0 + 0.6275 * z - 0.003375 * z * z, 1.0)), 0.032 * z + 3.3)
        ms = (1.0 - x / mt) / (1.0 - x)
        poly = (1.13 - 0.09 * r) + (-0.54 + 0.89 / (0.2 + r)) * x2 + (0.5 - 1.0 / (0.65 + r) + 14.0 * ((1.0 - r) ** 24)) * x2 * x2
        k_val = poly * np.sqrt(pi * aa / (1.0 + 1.464 * (r ** 1.65))) * (1.0 if geom == 2 else ms)
        return k_val, k_val * np.sqrt(r) * (1.1 + 0.35 * x2), ms

    def rate(kv):
        xk = kv * np.sqrt(1000.0)
        air = np.where(xk < 196.0, 4.8e-18 * (xk ** 5.1), 5.86e-13 * (xk ** 2.88)) * 0.001
        if gas == 0:
            return xc * air
        h2 = np.minimum(lo * (kv ** 6.5), hi * (kv ** 3.66))
        if gas == 2:
            return xc * h2
        return xc * np.maximum(air, h2)

    def margin(deep, bulge):
        lr = hoop * bulge / sy
        return np.minimum((0.3 + 0.7 * np.exp(-mu * (lr ** 6))) / np.sqrt(1.0 + 0.5 * lr * lr) - hoop * deep / K, (lim - lr) / lim)

    nt = len(times)
    life = np.empty(n, dtype=np.float64)
    flag = np.zeros(n, dtype=np.int32)
    depth = np.full((n, nt), np.nan, dtype=np.float32)
    length = np.full((n, nt), np.nan, dtype=np.float32)
    if nt:
        depth[:, 0] = a0
        length[:, 0] = c0

    deep_init = a0 >= 0.8 * wall
    f_d, f_s, f_b = shape(np.where(deep_init, 0.4 * wall, a0), c0)
    m_old = margin(f_d, f_b)
    entry = deep_init | (m_old <= 0.0)
    flag[entry] = 2
    life[entry] = 1.0 / per_year

    act = ~entry
    if not np.any(act):
        return life, flag, depth, length

    a = a0[act].copy()
    c = c0[act].copy()
    R, xc, K, sy = R[act], xc[act], K[act], sy[act]
    ds, lo, hi, mu = ds[act], lo[act], hi[act], mu[act]
    f_d, f_s, f_b = f_d[act], f_s[act], f_b[act]
    m_old = m_old[act]
    h = np.log(0.8 * wall / a) / steps
    mult = np.exp(h)
    t_cur = np.zeros_like(a)
    t_stop = np.full_like(a, np.nan)
    fl = np.zeros(len(a), dtype=np.int32)
    alive = np.ones(len(a), dtype=bool)
    d_act = np.full((len(a), nt), np.nan, dtype=np.float32)
    l_act = np.full((len(a), nt), np.nan, dtype=np.float32)
    if nt:
        d_act[:, 0] = a
        l_act[:, 0] = c

    for _ in range(steps):
        u = a / rate(ds * f_d)
        w = u * rate(ds * f_s)
        b = a * mult
        pd, ps, pb = shape(b, c + h * w)
        U = b / rate(ds * pd)
        W = U * rate(ds * ps)
        end = t_cur + 0.5 * h * (u + U) / per_year
        C_new = c + 0.5 * h * (w + W)
        f_d, f_s, f_b = shape(b, C_new)
        M_new = margin(f_d, f_b)
        cross = alive & (M_new <= 0.0)
        stop = end.copy()
        if np.any(cross):
            stop[cross] = t_cur[cross] + (end[cross] - t_cur[cross]) * m_old[cross] / (m_old[cross] - M_new[cross])
            fl[cross] = 1
        if nt > 1:
            t_min = float(t_cur[alive].min())
            t_max = float(end[alive].max())
            k0 = max(1, int(np.searchsorted(times, t_min, "right")))
            k1 = int(np.searchsorted(times, t_max, "right"))
            for k in range(k0, k1):
                tk = times[k]
                hit = alive & (t_cur < tk) & (tk <= end) & (tk < stop)
                if np.any(hit):
                    alpha = (tk - t_cur[hit]) / (end[hit] - t_cur[hit])
                    d_act[hit, k] = a[hit] * np.exp(h[hit] * alpha)
                    l_act[hit, k] = c[hit] + (C_new[hit] - c[hit]) * alpha
        t_cur = np.where(alive, stop, t_cur)
        if np.any(cross):
            t_stop[cross] = stop[cross]
            alive[cross] = False
            if not np.any(alive):
                break
        a = np.where(alive, b, a)
        c = np.where(alive, C_new, c)
        m_old = np.where(alive, M_new, m_old)

    t_stop = np.where(np.isnan(t_stop), t_cur, t_stop)
    life[act] = t_stop
    flag[act] = fl
    depth[act] = d_act
    length[act] = l_act
    return life, flag, depth, length


def grow(X, gas=True, steps=400, geom=0, hoop=H, pressure=P, times=()):
    X = np.ascontiguousarray(X, dtype=np.float64)
    assert (
        X.ndim == 2
        and X.shape[1] == 6
        and np.isfinite(X).all()
        and (X > 0).all()
        and (X[:, 2] < 1).all()
    )
    assert steps > 0 and geom in (0, 1, 2)
    times = np.ascontiguousarray(times, dtype=np.float64)
    assert times.ndim == 1 and (
        not len(times) or (times[0] == 0 and (np.diff(times) > 0).all())
    )
    if calc is None:
        life, flag, a, c = _grow_numpy(X, int(gas), steps, geom, hoop, pressure, times)
        assert np.isfinite(life).all() and (life > 0).all()
        return life, flag, a, c
    life = np.empty(len(X))
    flag = np.empty(len(X), dtype=np.int32)
    a = np.full((len(X), len(times)), np.nan, dtype=np.float32)
    c = a.copy()
    calc(
        len(X),
        X.ctypes.data,
        steps,
        int(gas),
        geom,
        hoop,
        pressure,
        life.ctypes.data,
        flag.ctypes.data,
        len(times),
        times.ctypes.data,
        a.ctypes.data,
        c.ctypes.data,
    )
    assert np.isfinite(life).all() and (life > 0).all()
    return life, flag, a, c


def run():
    from time import monotonic

    start = monotonic()
    u = np.random.default_rng(61).normal(size=(300000, 6))
    original = np.load(BASE / "inputs/d6_paths_main.npz")
    for key, opts in [
        ("main", {}),
        ("air", {"gas": False}),
        ("outside", {"geom": 1}),
        ("stress", {"hoop": H * (610 - 31.8) / 610}),
        ("plate", {"geom": 2}),
        ("a1", {}),
        ("a3", {}),
        ("nopress", {"pressure": 1.0}),
        ("fine", {"steps": 800}),
        ("xcs02", {}),
        ("xcs05", {}),
        ("legacy", {"gas": 2}),
    ]:
        gas = key != "air"
        v = u if gas else u + [1.5, 0, 0, 1, 0, 0]
        X = inputs(
            v,
            sigma={"xcs02": 0.2, "xcs05": 0.5}.get(key, 0.35),
            med={"a1": 1.0, "a3": 3.0}.get(key, 2.0),
            gas=gas,
        )
        times = np.arange(
            0.0,
            40.0,
            0.25
            if key in ["main", "air", "a1", "a3", "nopress", "xcs02", "xcs05"]
            else 1.0,
        )
        if (cache / (key + ".npz")).exists():
            continue
        t, f, a, c = grow(X, times=times, **opts)
        np.savez(cache / (key + ".npz"), t=t, f=f, a=a, c=c, times=times)
        print(key, np.bincount(f), round(monotonic() - start, 1), flush=True)
        if key in ["main", "air"]:
            old = original["tf_H2" if gas else "tf_air"]
            print(
                "difference",
                np.quantile(abs(t / old - 1), [0.5, 0.999, 1.0]),
                sum(np.minimum(np.floor(t), 40) != np.minimum(np.floor(old), 40)),
                flush=True,
            )


if __name__ == "__main__":
    run()
