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
