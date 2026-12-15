"""Reviewer-2 robustness and statistical audit suite for Paper 3 (hydrogen-inspection-windows).

Runs four targeted studies:
  1. Independent betting-martingale e-value audit (Eq. 15, 39,001 enlarged windows, alpha=0.01)
     for frozen Pareto schedules (Pareto 10, 12, 14) on 2,000,000 genuinely fresh i.i.d. normal draws
     (seed 92418307).
  2. Conditional annual failure hazard & open-population flaw-arrival sensitivity (10% and 25% of
     flaws nucleating uniformly over [0, 40) yr) for Two-year, Revised 7, Pareto 12, and Pareto 14.
  3. Fracture-mechanics stress tests on the 300,000-path design cohort:
     (a) Embrittled weld + secondary weld residual stress (median K_mat = 55 MPa sqrt(m),
         sigma_res = 0.25 * sy in K_r) showing active BS 7910 FAD dominance;
     (b) Non-zero fatigue crack-growth threshold (dK_th = 2.5 MPa sqrt(m)) on baseline (a0=2 mm)
         and small-flaw (a0=1 mm) cohorts.

Writes:
  - results/r2_pareto_audit.csv
  - results/r2_open_population.csv
  - results/r2_weld_threshold.csv
  - figures/r2_robustness.pdf (+ 600 DPI PNG, copied to manuscript/figures/r2_robustness.pdf)
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import shutil
import time
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from model import BASE, H, P, cache, inputs, grow
from decisions import prepare, moving, pod, save
from schedule import GRID, construct
from audit import covers

FIG_DIR = BASE / "figures"
MS_FIG_DIR = BASE / "manuscript/figures"


def _load_pareto_dates():
    out = {}
    with (BASE / "results/pareto_joint.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            out[row["plan"]] = np.fromstring(row["dates"], sep=" ")
    return out


# ---------------------------------------------------------------------------
# Study 1: Fresh 2,000,000-path i.i.d. e-value certification of Pareto 10, 12, 14
# ---------------------------------------------------------------------------
def _iid_batch_worker(args):
    seed_offset, n_batch, eval_dates, plan_idx = args
    rng = np.random.default_rng(92418307 + seed_offset)
    Z = rng.normal(size=(n_batch, 6))
    t, _, a, c = grow(inputs(Z), times=eval_dates)
    use = t < 40.0
    T = t[use]
    P_mat = pod(a[use].astype(float), c[use].astype(float))
    W = {}
    for name, cols in plan_idx.items():
        W[name] = np.prod(1.0 - P_mat[:, cols], axis=1).astype(np.float64)
    return T, W


def run_pareto_evalue_audit(workers=6):
    print("1. Running fresh 2,000,000-path i.i.d. betting-martingale audit (Pareto 10, 12, 14)...", flush=True)
    dates_map = _load_pareto_dates()
    targets = ["pareto_10", "pareto_12", "pareto_14"]
    eval_dates = np.unique(np.concatenate([dates_map[k] for k in targets]))
    plan_idx = {k: np.searchsorted(eval_dates, dates_map[k]) for k in targets}

    n_batches = 20
    n_batch = 100_000
    n_total = n_batches * n_batch
    all_T = []
    all_W = {k: [] for k in targets}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_iid_batch_worker, [(i, n_batch, eval_dates, plan_idx) for i in range(n_batches)]))
    for T_b, W_b in parts:
        all_T.append(T_b)
        for k in targets:
            all_W[k].append(W_b[k])

    T_all = np.concatenate(all_T)
    prep = prepare(T_all)
    alpha = 0.01
    cutoff = float(np.log(1.0 / alpha))
    rows = []
    for k in targets:
        w = np.concatenate(all_W[k])
        u, v, m, log_e = covers(T_all, w, scale=1000, n=n_total)
        idx_min = int(np.argmin(log_e))
        roll_pk, roll_st = moving(prep, w, n_total)
        c40 = float(w.sum() / n_total * 1000.0)
        passed = int(log_e[idx_min] >= cutoff)
        row = dict(
            plan=k,
            returns=len(plan_idx[k]) - 1,
            paths=n_total,
            tests=len(log_e),
            rolling_per_1000=roll_pk * 1000.0,
            c40_per_1000=c40,
            min_log_e=float(log_e[idx_min]),
            worst_start=float(u[idx_min]),
            cutoff=cutoff,
            passed=passed,
        )
        rows.append(row)
        print(
            f"   {k:10s} (K={row['returns']:2d}): roll={roll_pk*1000:.3f}, C40={c40:.3f}, "
            f"min_log_e={log_e[idx_min]:.2f} (cutoff {cutoff:.2f}) -> PASS={passed}",
            flush=True,
        )
    save("r2_pareto_audit", rows)
    return rows


# ---------------------------------------------------------------------------
# Study 2: Conditional annual hazard & open-population flaw arrival sensitivity
# ---------------------------------------------------------------------------
def run_open_population_and_hazard():
    print("2. Computing conditional hazard and open-population arrival sensitivity...", flush=True)
    data = np.load(cache / "main.npz")
    t = data["t"]
    n_total = len(t)
    use = t < 40.0
    T = t[use]
    a_full = data["a"][use].astype(float)
    c_full = data["c"][use].astype(float)
    P_mat = pod(a_full, c_full)

    dates_map = _load_pareto_dates()
    plans = {
        "period_2y": np.arange(0.0, 40.0, 2.0),
        "revised_7": np.array([0.0, 1.75, 5.25, 9.25, 14.0, 19.5, 25.75, 32.5]),
        "pareto_12": dates_map["pareto_12"],
        "pareto_14": dates_map["pareto_14"],
    }

    # Exact closed-cohort unconditional vs. conditional survival hazard
    # plus open-population mixture: (1-phi) baseline flaws + phi uniformly arriving in [0, 40)
    rng = np.random.default_rng(20260315)
    t_arr_all = rng.uniform(0.0, 40.0, size=n_total)
    t_arr_use = t_arr_all[use]
    # For a flaw arriving at t_arr with intrinsic growth trajectory (T, a(dt), c(dt)),
    # its failure time is t_fail = t_arr + T, and an inspection at s > t_arr observes
    # dimensions at elapsed age dt = s - t_arr (interpolated linearly on GRID).
    t_fail_arr = t_arr_use + T
    in_horizon = t_fail_arr < 40.0
    T_arr = t_fail_arr[in_horizon]
    ta_sub = t_arr_use[in_horizon]
    a_sub = a_full[in_horizon]
    c_sub = c_full[in_horizon]
    T_int_sub = T[in_horizon]

    def eval_arrival_weights(dates):
        # For each arriving flaw that fails before 40, multiply (1 - p(age)) over visits in (t_arr, t_fail)
        w = np.ones(len(T_arr), dtype=np.float64)
        for s in dates:
            if s <= 0.0:
                continue  # baseline visit happens before any t_arr > 0
            hit = (s > ta_sub) & (s < T_arr)
            if not np.any(hit):
                continue
            age = s - ta_sub[hit]
            idx_lo = np.minimum((age * 4.0).astype(int), len(GRID) - 2)
            frac = age * 4.0 - idx_lo
            rows_idx = np.flatnonzero(hit)
            a0_v = a_sub[rows_idx, idx_lo]
            a1_v = a_sub[rows_idx, idx_lo + 1]
            c0_v = c_sub[rows_idx, idx_lo]
            c1_v = c_sub[rows_idx, idx_lo + 1]
            # If next grid point is NaN (failed before next quarter), clamp to idx_lo
            nan_next = ~np.isfinite(a1_v)
            a_int = np.where(nan_next, a0_v, a0_v * np.power(np.maximum(a1_v / np.maximum(a0_v, 1e-12), 1.0), frac))
            c_int = np.where(nan_next, c0_v, c0_v + frac * (c1_v - c0_v))
            p_v = pod(a_int, c_int)
            w[hit] *= (1.0 - p_v)
        return w

    prep_closed = prepare(T)
    rows = []
    for name, dates in plans.items():
        slots = [int(round(d * 4)) for d in dates]
        w_cl = np.prod(1.0 - P_mat[:, slots], axis=1)
        roll_cl, _ = moving(prep_closed, w_cl, n_total)
        c40_cl = float(w_cl.sum() / n_total)

        # Conditional annual hazard (per flaw surviving unfailed to start of year j)
        ann = np.bincount(T.astype(int), w_cl, minlength=40) / n_total
        cum_before = np.r_[0.0, np.cumsum(ann[:-1])]
        cond_surv_unfailed = ann / np.maximum(1.0 - cum_before, 1e-12)
        max_cond_unfailed = float(cond_surv_unfailed.max())

        # Conditional hazard per surviving *unrepaired* flaw (tracks remaining active risk population)
        # Active unrepaired fraction at start of year j = E[prod_{s_k < j}(1 - p_k) * 1_{T >= j}]
        # Note: flaws with T >= 40 also get inspected! Evaluate exact remaining fraction at year j on full 300k:
        a_all = data["a"].astype(float)
        c_all = data["c"].astype(float)
        P_all_plan = pod(a_all[:, slots], c_all[:, slots])
        rem_unrep = np.zeros(40)
        for j in range(40):
            prior_cols = [m for m, d in enumerate(dates) if d < j]
            if prior_cols:
                esc_j = np.prod(1.0 - P_all_plan[:, prior_cols], axis=1)
            else:
                esc_j = np.ones(n_total)
            rem_unrep[j] = float(np.sum(esc_j[t >= j]) / n_total)
        cond_unrep = ann / np.maximum(rem_unrep, 1e-12)
        max_cond_unrep = float(cond_unrep.max())

        # Open-population arrival mixture: phi in {0.0, 0.10, 0.25}
        w_arr = eval_arrival_weights(dates)
        for phi in (0.0, 0.10, 0.25):
            if phi == 0.0:
                roll_mix = roll_cl
                c40_mix = c40_cl
            else:
                T_comb = np.concatenate([T, T_arr])
                w_comb = np.concatenate([(1.0 - phi) * w_cl, phi * w_arr])
                prep_mix = prepare(T_comb)
                roll_mix, _ = moving(prep_mix, w_comb, n_total)
                c40_mix = float(w_comb.sum() / n_total)
            rows.append(dict(
                plan=name,
                returns=len(dates) - 1,
                arrival_frac=phi,
                rolling_per_1000=roll_mix * 1000.0,
                c40_per_1000=c40_mix * 1000.0,
                max_cond_unfailed_per_1000=max_cond_unfailed * 1000.0 if phi == 0.0 else float("nan"),
                max_cond_unrep_per_1000=max_cond_unrep * 1000.0 if phi == 0.0 else float("nan"),
                rem_unrep_yr35_pct=float(rem_unrep[35] * 100.0) if phi == 0.0 else float("nan"),
            ))
            print(
                f"   {name:10s} (phi={phi:4.2f}): roll={roll_mix*1000:.3f}, C40={c40_mix*1000:.3f}"
                + (f" | cond_unfail={max_cond_unfailed*1000:.3f}, cond_unrep={max_cond_unrep*1000:.3f}, rem35={rem_unrep[35]*100:.1f}%" if phi == 0.0 else ""),
                flush=True,
            )

    save("r2_open_population", rows)
    return rows


# ---------------------------------------------------------------------------
# Study 3: Embrittled weld FAD + residual stress & fatigue threshold dK_th
# ---------------------------------------------------------------------------
def _grow_variant_chunk(args):
    """Heun integrator supporting secondary weld residual stress in K_r and fatigue threshold dK_th."""
    X, times, res_frac, dk_th = args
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
        xk = kv * np.sqrt(1000.0)
        air = np.where(xk < 196.0, 4.8e-18 * (xk ** 5.1), 5.86e-13 * (xk ** 2.88)) * 0.001
        h2 = np.maximum(air, np.minimum(lo * (kv ** 6.5), hi * (kv ** 3.66)))
        r_val = xc * h2
        if dk_th > 0.0:
            r_val = np.where(kv <= dk_th, 0.0, r_val)
        return r_val

    def margin(deep, bulge):
        lr = hoop * bulge / sy
        # Include secondary weld residual stress sigma_res = res_frac * sy in K_r
        kr = (hoop + res_frac * sy) * deep / K
        return np.minimum((0.3 + 0.7 * np.exp(-mu * (lr ** 6))) / np.sqrt(1.0 + 0.5 * lr * lr) - kr, (lim - lr) / lim)

    nt = len(times)
    life = np.empty(n, dtype=np.float64)
    flag = np.zeros(n, dtype=np.int32)  # 0=0.8t, 1=FAD, 2=entry, 3=arrested (below dK_th)
    depth = np.full((n, nt), np.nan, dtype=np.float32)
    length = np.full((n, nt), np.nan, dtype=np.float32)
    depth[:, 0] = a0
    length[:, 0] = c0
    deep_init = a0 >= 0.8 * wall
    f_d, f_s, f_b = shape(np.where(deep_init, 0.4 * wall, a0), c0)
    m_old = margin(f_d, f_b)
    entry = deep_init | (m_old <= 0.0)
    flag[entry] = 2
    life[entry] = 1.0 / per_year

    # Check immediate arrest if both axes start below dK_th
    arrest_init = (~entry) & (dk_th > 0.0) & (ds * f_d <= dk_th)
    flag[arrest_init] = 3
    life[arrest_init] = 1e9
    if np.any(arrest_init):
        depth[arrest_init, :] = a0[arrest_init, None]
        length[arrest_init, :] = c0[arrest_init, None]

    act = (~entry) & (~arrest_init)
    if not np.any(act):
        return life, flag, depth, length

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
    fl = np.zeros(len(a), dtype=np.int32)
    alive = np.ones(len(a), dtype=bool)
    d_act = np.full((len(a), nt), np.nan, dtype=np.float32)
    l_act = np.full((len(a), nt), np.nan, dtype=np.float32)
    d_act[:, 0] = a
    l_act[:, 0] = c

    for _ in range(steps):
        ra = rate(ds * f_d)
        rc = rate(ds * f_s)
        u = np.where(ra > 0, a / np.maximum(ra, 1e-300), 1e18)
        w = np.where(ra > 0, u * rc, 0.0)
        b = a * mult
        pd, ps, pb = shape(b, c + h * w)
        ra2 = rate(ds * pd)
        rc2 = rate(ds * ps)
        U = np.where(ra2 > 0, b / np.maximum(ra2, 1e-300), 1e18)
        W = np.where(ra2 > 0, U * rc2, 0.0)
        end = t_cur + 0.5 * h * (u + U) / per_year
        C_new = c + 0.5 * h * (w + W)
        f_d, f_s, f_b = shape(b, C_new)
        M_new = margin(f_d, f_b)
        cross = alive & (M_new <= 0.0)
        stop = end.copy()
        if np.any(cross):
            stop[cross] = t_cur[cross] + (end[cross] - t_cur[cross]) * m_old[cross] / (m_old[cross] - M_new[cross])
            fl[cross] = 1
        t_min = float(t_cur[alive].min())
        t_max = float(min(end[alive].max(), 45.0))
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


def run_weld_and_threshold_checks(workers=6):
    print("3. Running embrittled weld FAD + residual stress & dK_th=2.5 threshold checks (300,000 paths)...", flush=True)
    u = np.random.default_rng(61).normal(size=(300_000, 6))
    X_base = inputs(u, med=2.0, gas=True)
    X_weld = X_base.copy()
    X_weld[:, 4] = 55.0 * np.exp(0.15 * u[:, 4])  # embrittled weld median K_mat = 55 MPa sqrt(m)
    X_a1 = inputs(u, med=1.0, gas=True)

    cases = [
        ("Reference (Kmat=100, res=0, th=0)", X_base, 0.0, 0.0),
        ("Embrittled weld (Kmat=55, res=0.25sy)", X_weld, 0.25, 0.0),
        ("Threshold dK_th=2.5 (a0=2 mm)", X_base, 0.0, 2.5),
        ("Small flaw a0=1 mm (th=0)", X_a1, 0.0, 0.0),
        ("Small flaw a0=1 mm (dK_th=2.5)", X_a1, 0.0, 2.5),
    ]
    p2_slots = list(range(0, 160, 8))
    rows = []
    for label, X, res_frac, dk_th in cases:
        chunks = np.array_split(X, workers * 2)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_grow_variant_chunk, [(ch, GRID, res_frac, dk_th) for ch in chunks]))
        t = np.concatenate([p[0] for p in parts])
        fl = np.concatenate([p[1] for p in parts])
        a = np.concatenate([p[2] for p in parts])
        c = np.concatenate([p[3] for p in parts])
        n_total = len(t)
        use = t < 40.0
        T = t[use]
        order = np.argsort(T)
        T_s = T[order]
        P_s = pod(a[use][order].astype(float), c[use][order].astype(float))
        prep = prepare(T_s)

        w_p2 = np.prod(1.0 - P_s[:, p2_slots], axis=1)
        fixed_p2 = np.bincount(T_s.astype(int), w_p2, minlength=40) / n_total
        yr_p2 = int(np.argmax(fixed_p2)) + 1
        pk_fix_p2 = float(fixed_p2.max() * 1000.0)
        pk_roll_p2, _ = moving(prep, w_p2, n_total)
        pk_roll_p2 *= 1000.0

        try:
            slots, witnesses, w_min = construct(T_s, P_s, n_total, 0.001)
            k_min = len(witnesses)
            roll_min, _ = moving(prep, w_min, n_total)
            feas = int(roll_min <= 0.001)
        except ValueError:
            k_min, feas = -1, 0

        cnt_depth = int(np.sum(fl == 0))
        cnt_fad = int(np.sum(fl == 1))
        cnt_entry = int(np.sum(fl == 2))
        cnt_arrest = int(np.sum(fl == 3))
        row = dict(
            case=label,
            fad_pct=100.0 * cnt_fad / n_total,
            entry_pct=100.0 * cnt_entry / n_total,
            arrest_pct=100.0 * cnt_arrest / n_total,
            pf40_noinsp=float(np.mean(use)),
            p2_fixed_per_1000=pk_fix_p2,
            p2_fixed_year=yr_p2,
            p2_roll_per_1000=pk_roll_p2,
            k_min=k_min,
            k_min_feas=feas,
        )
        rows.append(row)
        print(
            f"   {label:38s} | FAD={row['fad_pct']:5.2f}%, entry={row['entry_pct']:4.2f}%, arr={row['arrest_pct']:5.2f}% | "
            f"2y_fix={pk_fix_p2:.3f} (y{yr_p2}), 2y_roll={pk_roll_p2:.3f}, K_min={k_min} (feas={feas})",
            flush=True,
        )
    save("r2_weld_threshold", rows)
    return rows


def make_r2_figure(open_rows, pareto_rows):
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
    blue, red, teal, amber, ink = "#156481", "#b04b1c", "#2d8a68", "#c4841d", "#1a2636"
    fig, axs = plt.subplots(1, 2, figsize=(6.76, 2.85))

    # Panel (a): Open-population arrival sensitivity (rolling peak vs arrival fraction)
    ax = axs[0]
    styles = {
        "revised_7": ("Revised 7", red, "-o"),
        "pareto_12": ("Pareto 12", blue, "-s"),
        "pareto_14": ("Pareto 14", teal, "-^"),
        "period_2y": ("Periodic (2 y, 19)", ink, "--D"),
    }
    phis = [0.0, 10.0, 25.0]
    for key, (lbl, col, mk) in styles.items():
        sub = {round(float(r["arrival_frac"]) * 100): float(r["rolling_per_1000"])
               for r in open_rows if r["plan"] == key}
        vals = [sub[int(p)] for p in phis]
        ax.plot(phis, vals, mk, color=col, lw=1.6, ms=4.5, label=lbl)
    ax.axhline(1.0, color="#677884", ls=":", lw=1.0)
    ax.text(17.8, 1.05, "Target (1.0)", fontsize=7.4, color="#556570")
    ax.set_xlabel("In-service flaw arrival share (%)")
    ax.set_ylabel("Rolling peak per 1,000 flaws")
    ax.set_title("(a)  Open-population flaw arrival", loc="left", fontsize=9.2, fontweight="bold")
    ax.set_xticks(phis)
    ax.set_xlim(-1.5, 26.5)
    ax.set_ylim(0, max(float(r["rolling_per_1000"]) for r in open_rows) * 1.18)
    ax.legend(frameon=False, loc="upper left", fontsize=7.3)

    # Panel (b): Dependence tolerance rho* (%) across Pareto frontier
    ax = axs[1]
    par = sorted([r for r in pareto_rows if r["kind"] == "pareto"], key=lambda r: int(r["returns"]))
    per2 = [r for r in pareto_rows if r["plan"] == "period_2y"][0]
    ks = [int(r["returns"]) for r in par]
    rhos = [float(r["rho_star_pct"]) for r in par]
    ax.plot(ks, rhos, "-o", color=blue, lw=1.7, ms=4.5, label="Nonperiodic Pareto")
    ax.axhline(float(per2["rho_star_pct"]), color=red, ls="--", lw=1.1, label=f"Periodic 2 y ({float(per2['rho_star_pct']):.1f}%)")
    ax.set_xlabel("Number of return visits over 40 years")
    ax.set_ylabel("Limiting dependence share $\\rho_*$ (%)")
    ax.set_title("(b)  Dependence tolerance", loc="left", fontsize=9.2, fontweight="bold")
    ax.set_xlim(6.3, 19.7)
    ax.set_xticks([7, 9, 11, 13, 15, 17, 19])
    ax.set_ylim(0, max(rhos + [float(per2["rho_star_pct"])]) * 1.18)
    ax.legend(frameon=False, loc="lower right", fontsize=7.4)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.19, top=0.88, wspace=0.32)
    FIG_DIR.mkdir(exist_ok=True)
    MS_FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "r2_robustness.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "r2_robustness.png", dpi=600)
    shutil.copy2(FIG_DIR / "r2_robustness.pdf", MS_FIG_DIR / "r2_robustness.pdf")
    print("Saved figures/r2_robustness.pdf (+600 DPI PNG) and manuscript/figures/r2_robustness.pdf", flush=True)


def main():
    t0 = time.time()
    run_pareto_evalue_audit(workers=6)
    open_rows = run_open_population_and_hazard()
    run_weld_and_threshold_checks(workers=6)
    with (BASE / "results/pareto_joint.csv").open(newline="") as f:
        pareto_rows = list(csv.DictReader(f))
    make_r2_figure(open_rows, pareto_rows)
    print(f"All Reviewer-2 checks completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    import sys
    if "--plot-only" in sys.argv:
        with (BASE / "results/r2_open_population.csv").open(newline="") as f:
            o_rows = list(csv.DictReader(f))
        with (BASE / "results/pareto_joint.csv").open(newline="") as f:
            p_rows = list(csv.DictReader(f))
        make_r2_figure(o_rows, p_rows)
    else:
        main()
