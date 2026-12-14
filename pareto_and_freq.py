"""Joint annual-cumulative Pareto scheduling & Paper 6 Damkohler frequency bridge for Paper 3.

Produces:
  - results/pareto_joint.csv       (Design + 1,048,576-path independent verification for K=7..19 & periodic)
  - results/freq_bridge.csv        (300,000-path Paper 6 Damkohler kinetic regime sensitivity)
  - figures/pareto_freq.pdf        (Copied also to manuscript/figures/pareto_freq.pdf)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from model import BASE, H, P, cache, inputs, grow
from decisions import prepare, moving, pod, save
from schedule import GRID, construct

FIG_DIR = BASE / "figures"
MS_FIG_DIR = BASE / "manuscript/figures"

# Paper 6 dimensionless Damkohler transition parameters (Nwokebirinwa & Peschka, 2026)
D_L_X65 = 1.27e-2     # mm^2/s pure BCC iron lattice diffusivity
SY0_X65 = 448.0       # MPa API 5L X65 SMYS
PI_C = 2.222
HILL_K = 0.450


def _grow_chunk(args):
    X, times = args
    return grow(X, gas=True, steps=400, geom=0, hoop=H, pressure=P, times=times)


def _grow_freq_chunk(args):
    """Exact X65 Heun integrator with Paper 6 Damkohler frequency transition s(Pi)."""
    X, times, freq = args
    wall, diameter, pi, per_year = 0.0159, 0.610, np.pi, 1460.0
    hoop, pressure = H, P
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
        z = 4.0 * cc * cc / ((diameter - wall) * wall)
        mt = np.where(z <= 50.0, np.sqrt(np.maximum(1.0 + 0.6275 * z - 0.003375 * z * z, 1.0)), 0.032 * z + 3.3)
        ms = (1.0 - x / mt) / (1.0 - x)
        poly = (1.13 - 0.09 * r) + (-0.54 + 0.89 / (0.2 + r)) * x2 + (0.5 - 1.0 / (0.65 + r) + 14.0 * ((1.0 - r) ** 24)) * x2 * x2
        k_val = poly * np.sqrt(pi * aa / (1.0 + 1.464 * (r ** 1.65))) * ms
        return k_val, k_val * np.sqrt(r) * (1.1 + 0.35 * x2), ms

    def rate(kv):
        kv = np.maximum(kv, 1e-9)
        xk = kv * np.sqrt(1000.0)
        air = np.where(xk < 196.0, 4.8e-18 * (xk ** 5.1), 5.86e-13 * (xk ** 2.88)) * 0.001
        if freq == float("inf"):
            return xc * air
        h2_sat = np.maximum(air, np.minimum(lo * (kv ** 6.5), hi * (kv ** 3.66)))
        if freq <= 0.0:
            return xc * h2_sat
        rp = np.maximum((1.0 / (3.0 * pi)) * (((kv * np.sqrt(1000.0)) / (2.0 * SY0_X65)) ** 2), 1e-6)
        Pi = D_L_X65 / (freq * (rp ** 2))
        s = (Pi ** HILL_K) / ((Pi ** HILL_K) + (PI_C ** HILL_K))
        return xc * air * ((h2_sat / air) ** s)

    def margin(deep, bulge):
        lr = hoop * bulge / sy
        return np.minimum((0.3 + 0.7 * np.exp(-mu * (lr ** 6))) / np.sqrt(1.0 + 0.5 * lr * lr) - hoop * deep / K, (lim - lr) / lim)

    nt = len(times)
    life = np.empty(n, dtype=np.float64)
    depth = np.full((n, nt), np.nan, dtype=np.float32)
    length = np.full((n, nt), np.nan, dtype=np.float32)
    depth[:, 0] = a0
    length[:, 0] = c0
    deep_init = a0 >= 0.8 * wall
    f_d, f_s, f_b = shape(np.where(deep_init, 0.4 * wall, a0), c0)
    m_old = margin(f_d, f_b)
    entry = deep_init | (m_old <= 0.0)
    life[entry] = 1.0 / per_year
    act = ~entry
    if not np.any(act):
        return life, depth, length

    a = a0[act].copy()
    c = c0[act].copy()
    R, xc, K, sy = R[act], xc[act], K[act], sy[act]
    ds, lo, hi, mu = ds[act], lo[act], hi[act], mu[act]
    f_d, f_s, f_b = f_d[act], f_s[act], f_b[act]
    m_old = m_old[act]
    steps = 400
    h = np.log(0.8 * wall / a) / steps
    mult = np.exp(h)
    t_cur = np.zeros_like(a)
    t_stop = np.full_like(a, np.nan)
    alive = np.ones(len(a), dtype=bool)
    d_act = np.full((len(a), nt), np.nan, dtype=np.float32)
    l_act = np.full((len(a), nt), np.nan, dtype=np.float32)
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
    depth[act] = d_act
    length[act] = l_act
    return life, depth, length


def ensure_main_design(workers=6):
    path = cache / "main.npz"
    if path.exists():
        return np.load(path)
    print("Generating 300,000-path design sample (seed 61)...", flush=True)
    u = np.random.default_rng(61).normal(size=(300_000, 6))
    X = inputs(u)
    chunks = np.array_split(X, workers * 2)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_grow_chunk, [(ch, GRID) for ch in chunks]))
    t = np.concatenate([p[0] for p in parts])
    f = np.concatenate([p[1] for p in parts])
    a = np.concatenate([p[2] for p in parts])
    c = np.concatenate([p[3] for p in parts])
    np.savez(path, t=t, f=f, a=a, c=c, times=GRID)
    return np.load(path)


def optimize_pareto_on_design(T, P_mat, n_total, k_targets, cap_design=0.95e-3):
    """Coordinate-descent minimization of 40-year cumulative risk subject to rolling peak <= cap_design."""
    prep = prepare(T)
    order, starts, l_idx, r_idx = prep
    # Work in sorted order so rolling scan is a single cumsum!
    T_s = T[order]
    log1mp = np.log(np.maximum(1.0 - P_mat[order], 1e-300))

    def eval_slots(slots):
        logw = log1mp[:, slots].sum(axis=1)
        w = np.exp(logw)
        cs = np.r_[0.0, np.cumsum(w)]
        peak = float((cs[r_idx] - cs[l_idx]).max() / n_total)
        tot = float(w.sum() / n_total)
        return peak, tot, logw

    # Start from the certified revised 7-return schedule
    rev7_dates = [0.0, 1.75, 5.25, 9.25, 14.0, 19.5, 25.75, 32.5]
    cur_slots = [int(round(d * 4)) for d in rev7_dates]
    schedules = {}

    for K in sorted(k_targets):
        if K == 7:
            pk, tot, _ = eval_slots(cur_slots)
            schedules[7] = (list(cur_slots), pk, tot)
            print(f"   Design K= 7 (revised): roll={pk*1000:.3f}, C40={tot*1000:.3f}", flush=True)
            continue

        # Greedily insert visits until len(cur_slots) - 1 == K
        while len(cur_slots) - 1 < K:
            _, _, base_logw = eval_slots(cur_slots)
            best_s = None
            best_tot = float("inf")
            occupied = set(cur_slots)
            for s in range(1, len(GRID)):
                if s in occupied:
                    continue
                w = np.exp(base_logw + log1mp[:, s])
                tot = float(w.sum() / n_total)
                if tot < best_tot:
                    best_tot = tot
                    best_s = s
            cur_slots = sorted(cur_slots + [best_s])

        # Coordinate descent minimizing C40 subject to rolling peak <= cap_design
        for sweep in range(8):
            improved = False
            pk_cur, tot_cur, logw_cur = eval_slots(cur_slots)
            for idx in range(1, len(cur_slots)):
                lo_s = cur_slots[idx - 1] + 1
                hi_s = (cur_slots[idx + 1] - 1) if idx + 1 < len(cur_slots) else (len(GRID) - 1)
                old_s = cur_slots[idx]
                base_without = logw_cur - log1mp[:, old_s]
                best_s = old_s
                best_tot = tot_cur
                best_pk = pk_cur
                # Search neighborhood + full interval for global coordinate optimum
                for cand in range(lo_s, hi_s + 1):
                    if cand == old_s:
                        continue
                    w = np.exp(base_without + log1mp[:, cand])
                    tot = float(w.sum() / n_total)
                    if tot >= best_tot - 1e-10:
                        continue
                    cs = np.r_[0.0, np.cumsum(w)]
                    pk = float((cs[r_idx] - cs[l_idx]).max() / n_total)
                    if pk <= cap_design:
                        best_s = cand
                        best_tot = tot
                        best_pk = pk
                if best_s != old_s:
                    cur_slots[idx] = best_s
                    logw_cur = base_without + log1mp[:, best_s]
                    tot_cur = best_tot
                    pk_cur = best_pk
                    improved = True
            if not improved:
                break
        schedules[K] = (list(cur_slots), pk_cur, tot_cur)
        print(f"   Design K={K:2d} (Pareto): roll={pk_cur*1000:.3f}, C40={tot_cur*1000:.3f}", flush=True)

    return schedules


def _sobol_eval_worker(args):
    rep, plan_slots = args
    N = 2 ** 16
    Z = ndtri(qmc.Sobol(6, scramble=True, seed=77100 + rep).random_base2(16))
    t, _, a, c = grow(inputs(Z), times=GRID)
    use = t < 40.0
    T = t[use]
    P_mat = pod(a[use].astype(float), c[use].astype(float))
    prep = prepare(T)
    order, starts, l_idx, r_idx = prep
    T_s = T[order]
    P_s = P_mat[order]
    rep_res = {}
    for label, slots in plan_slots.items():
        w = np.prod(1.0 - P_s[:, slots], axis=1)
        cs = np.r_[0.0, np.cumsum(w)]
        roll = float((cs[r_idx] - cs[l_idx]).max() / N)
        tot = float(w.sum() / N)
        rep_res[label] = (roll, tot)
    return T, P_mat, rep_res


def validate_pareto_independent(plan_slots, workers=4):
    """Evaluate all frozen schedules on 16 independent scrambled Sobol replicates (1,048,576 paths)."""
    print("Validating frozen Pareto schedules on 1,048,576 independent Sobol paths...", flush=True)
    N_REP = 2 ** 16
    n_total = 16 * N_REP
    # Process in two batches of 8 replicates to keep RAM tight while computing exact pooled rolling peak
    per_rep = {label: [] for label in plan_slots}
    # Store event times and per-plan weights directly for exact pooled rolling peak!
    all_T = []
    all_W = {label: [] for label in plan_slots}

    for batch_start in (0, 8):
        reps = list(range(batch_start, batch_start + 8))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_sobol_eval_worker, [(r, plan_slots) for r in reps]))
        for T_b, P_b, rdict in parts:
            all_T.append(T_b)
            for label, slots in plan_slots.items():
                per_rep[label].append(rdict[label])
                all_W[label].append(np.prod(1.0 - P_b[:, slots], axis=1).astype(np.float32))
        print(f"   Completed replicates {batch_start}..{batch_start+7}", flush=True)

    T_pool = np.concatenate(all_T)
    prep = prepare(T_pool)
    order, starts, l_idx, r_idx = prep
    rows = []
    for label, slots in plan_slots.items():
        w_pool = np.concatenate(all_W[label]).astype(np.float64)
        cs = np.r_[0.0, np.cumsum(w_pool[order])]
        roll_pool = float((cs[r_idx] - cs[l_idx]).max() / n_total)
        tot_pool = float(w_pool.sum() / n_total)
        rep_rolls = np.array([x[0] for x in per_rep[label]])
        rep_tots = np.array([x[1] for x in per_rep[label]])
        above = int(np.sum(rep_rolls > 0.001))
        tot_se = float(rep_tots.std(ddof=1) / np.sqrt(16))
        rows.append(dict(
            plan=label,
            kind="periodic" if label.startswith("period") else "pareto",
            returns=len(slots) - 1,
            rolling_per_1000=roll_pool * 1000.0,
            above_16=above,
            c40_per_1000=tot_pool * 1000.0,
            c40_se_per_1000=tot_se * 1000.0,
            dates=" ".join(f"{GRID[s]:g}" for s in slots),
        ))
        print(
            f"   Test {label:12s} (K={len(slots)-1:2d}): roll={roll_pool*1000:.3f} (above {above:2d}/16), "
            f"C40={tot_pool*1000:.3f} ± {tot_se*1000:.3f}",
            flush=True,
        )
    return rows


def run_freq_bridge(workers=6):
    """Evaluate Paper 6 Damkohler kinetic regimes on the 300,000-path design sample."""
    print("Running Paper 6 Damkohler frequency bridge on 300,000 paths...", flush=True)
    u = np.random.default_rng(61).normal(size=(300_000, 6))
    X = inputs(u)
    n_total = len(X)
    regimes = [
        ("Saturated master curve", 0.0),
        ("Daily / 6-hourly (4.63e-5 Hz)", 4.0 / 86400.0),
        ("Intraday line-pack (0.01 Hz)", 0.01),
        ("Fast operational (0.1 Hz)", 0.10),
        ("Compressor pulsation (1.0 Hz)", 1.00),
        ("In-air limit", float("inf")),
    ]
    rev7_slots = [int(round(d * 4)) for d in [0.0, 1.75, 5.25, 9.25, 14.0, 19.5, 25.75, 32.5]]
    p2_slots = list(range(0, 160, 8))
    rows = []
    for label, freq in regimes:
        chunks = np.array_split(X, workers * 2)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_grow_freq_chunk, [(ch, GRID, freq) for ch in chunks]))
        t = np.concatenate([p[0] for p in parts])
        a = np.concatenate([p[1] for p in parts])
        c = np.concatenate([p[2] for p in parts])
        use = t < 40.0
        T = t[use]
        order = np.argsort(T)
        T_s = T[order]
        P_s = pod(a[use][order].astype(float), c[use][order].astype(float))
        prep = prepare(T_s)

        # Minimum returns K_min via Proposition 1
        slots, witnesses, w_min = construct(T_s, P_s, n_total, 0.001)
        k_min = len(witnesses)
        roll_min, _ = moving(prep, w_min, n_total)
        feasible_min = int(roll_min <= 0.001)

        # Longest feasible periodic rolling interval on quarterly grid (0.25 to 40 y)
        longest_mo = 0.0
        for step in range(1, 161):
            w_p = np.prod(1.0 - P_s[:, ::step], axis=1)
            r_p, _ = moving(prep, w_p, n_total)
            if r_p <= 0.001:
                longest_mo = step * 3.0
        # Also check baseline-only
        w_base = 1.0 - P_s[:, 0]
        r_base, _ = moving(prep, w_base, n_total)
        if r_base <= 0.001:
            longest_mo = 480.0

        # Evaluate reference 2-year periodic and revised-7 schedules
        r_p2, _ = moving(prep, np.prod(1.0 - P_s[:, p2_slots], axis=1), n_total)
        r_r7, _ = moving(prep, np.prod(1.0 - P_s[:, rev7_slots], axis=1), n_total)
        pf40_no = float(np.mean(t < 40.0))

        row = dict(
            regime=label,
            freq_Hz=freq,
            uninspected_40y=pf40_no,
            longest_periodic_months=longest_mo,
            min_returns=k_min,
            min_feasible=feasible_min,
            two_year_roll_per_1000=r_p2 * 1000.0,
            rev7_roll_per_1000=r_r7 * 1000.0,
            c40_min_per_1000=float(w_min.sum() / n_total * 1000.0),
        )
        rows.append(row)
        print(
            f"   {label:30s} | Pf40={pf40_no:.3f} | d_max={longest_mo:5.0f} mo | K_min={k_min:2d} (feas={feasible_min}) | "
            f"2y={r_p2*1000:.3f} | rev7={r_r7*1000:.3f}",
            flush=True,
        )
    return rows


def make_figure(pareto_rows, freq_rows):
    mpl.rcParams.update({
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#71808a",
        "pdf.fonttype": 42,
        "axes.labelcolor": "#162936",
        "xtick.color": "#344555",
        "ytick.color": "#344555",
    })
    blue, red, teal, ink = "#156481", "#b04b1c", "#2d8a68", "#1a2636"
    fig, axs = plt.subplots(1, 2, figsize=(6.76, 2.85))

    # Panel (a): Joint annual-cumulative Pareto frontier on 1,048,576 fresh Sobol paths
    ax = axs[0]
    par = sorted([r for r in pareto_rows if r["kind"] == "pareto"], key=lambda r: int(r["returns"]))
    per = sorted([r for r in pareto_rows if r["kind"] == "periodic"], key=lambda r: int(r["returns"]))
    ks = [int(r["returns"]) for r in par]
    c40s = [float(r["c40_per_1000"]) for r in par]
    ax.plot(ks, c40s, "-o", color=blue, lw=1.7, ms=4.5, label="Nonperiodic Pareto")
    p2 = [r for r in per if int(r["returns"]) == 19][0]
    ax.plot(19, float(p2["c40_per_1000"]), "s", color=red, ms=5.5, label="Periodic (2 y)")
    ax.axhline(10.0, color="#677884", ls="--", lw=0.9)
    ax.text(13.8, 10.7, "40-y cap (10)", color="#556570", fontsize=7.5)
    ax.annotate("Revised 7", (7, c40s[0]), (8.4, c40s[0] - 0.5),
                arrowprops={"arrowstyle": "-", "color": ink, "lw": 0.7}, fontsize=7.5)
    ax.annotate("Two-year (19)", (19, float(p2["c40_per_1000"]) + 0.45), (14.4, 7.8),
                arrowprops={"arrowstyle": "-", "color": red, "lw": 0.7}, fontsize=7.5, color=red)
    ax.set_xlabel("Number of return visits over 40 years")
    ax.set_ylabel("40-year probability per 1,000 flaws")
    ax.set_title("(a)  Annual\u2013cumulative trade-off", loc="left", fontsize=9.2, fontweight="bold")
    ax.set_xlim(6.3, 20.4)
    ax.set_ylim(0, 29.5)
    ax.set_xticks([7, 9, 11, 13, 15, 17, 19])
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)

    # Panel (b): Frequency-regime impact via Paper 6 Damkohler transition
    ax = axs[1]
    labels = ["Master\n(sat.)", "Daily\n4.6e-5", "Intraday\n0.01 Hz", "Fast\n0.1 Hz", "Comp.\n1.0 Hz", "Air\nlimit"]
    kmins = [int(r["min_returns"]) for r in freq_rows]
    x = np.arange(len(labels))
    ax.bar(x, kmins, width=0.58, color=[ink, blue, blue, teal, teal, "#9aa9b3"], edgecolor="none")
    for xi, val in zip(x, kmins):
        ax.text(xi, val + 0.22, str(val), ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=ink)
    ax.set_xticks(x, labels, fontsize=7.3)
    ax.set_ylabel("Minimum return visits")
    ax.set_title("(b)  Effect of cycling frequency", loc="left", fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, max(kmins) + 1.6)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.20, top=0.88, wspace=0.33)
    FIG_DIR.mkdir(exist_ok=True)
    MS_FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "pareto_freq.pdf", metadata={"CreationDate": None})
    shutil.copy2(FIG_DIR / "pareto_freq.pdf", MS_FIG_DIR / "pareto_freq.pdf")
    print("Saved figures/pareto_freq.pdf and manuscript/figures/pareto_freq.pdf", flush=True)


def main():
    t0 = time.time()
    data = ensure_main_design(workers=6)
    t = data["t"]
    use = t < 40.0
    T = t[use]
    P_mat = pod(data["a"][use].astype(float), data["c"][use].astype(float))

    print("1. Optimizing Pareto frontier on 300,000 design paths...", flush=True)
    k_targets = [7, 8, 9, 10, 11, 12, 14, 16, 19]
    design_plans = optimize_pareto_on_design(T, P_mat, len(t), k_targets, cap_design=0.95e-3)

    plan_slots = {f"pareto_{K}": slots for K, (slots, _, _) in design_plans.items()}
    plan_slots["period_2y"] = list(range(0, 160, 8))
    plan_slots["period_1.5y"] = list(range(0, 160, 6))

    pareto_rows = validate_pareto_independent(plan_slots, workers=4)
    save("pareto_joint", pareto_rows)

    freq_rows = run_freq_bridge(workers=6)
    save("freq_bridge", freq_rows)

    make_figure(pareto_rows, freq_rows)
    print(f"All Paper 3 upgrades completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    import csv, sys
    if "--plot-only" in sys.argv:
        with (BASE / "results/pareto_joint.csv").open(newline="") as f:
            p_rows = list(csv.DictReader(f))
        with (BASE / "results/freq_bridge.csv").open(newline="") as f:
            f_rows = list(csv.DictReader(f))
        make_figure(p_rows, f_rows)
    else:
        main()
