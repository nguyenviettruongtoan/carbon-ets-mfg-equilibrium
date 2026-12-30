"""Pure-Python reference mirror for exact parity testing & C++17 speedup benchmarks."""

from __future__ import annotations

import math

import numpy as np

GH_NODES = np.array([-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856])
GH_WEIGHTS = np.array([0.019953242059045913, 0.39361932315224116, 0.9453087204829419, 0.39361932315224116, 0.019953242059045913]) / math.sqrt(math.pi)


def _interp1d(x: float, xmin: float, dx: float, y: np.ndarray) -> float:
    n = y.size
    if x <= xmin:
        return float(y[0] + (x - xmin) * (y[1] - y[0]) / dx)
    pos = (x - xmin) / dx
    if pos >= n - 1:
        return float(y[-1] + (pos - (n - 1)) * (y[-1] - y[-2]))
    i = int(pos)
    f = pos - i
    return float(y[i] * (1.0 - f) + y[i + 1] * f)


def _step_msr(tnac: float, msr_stock: float, hi: float, lo: float, rate: float, rel_amt: float, can_on: bool, can_cap: float):
    adj = 0.0
    can = 0.0
    if tnac > hi:
        intake = rate * tnac
        msr_stock += intake
        adj = -intake
    elif tnac < lo and msr_stock > 0.0:
        rel = min(rel_amt, msr_stock)
        msr_stock -= rel
        adj = rel
    if can_on and msr_stock > can_cap:
        can = msr_stock - can_cap
        msr_stock = can_cap
    return msr_stock, adj, can


def solve_firm_dp(
    n_periods: int, n_b: int, b_min: float, b_max: float, b_init: float,
    c_abate: float, a_max: float, e_mean: float, e_sigma: float, alloc_free: float,
    penalty: float, discount: float, price_path: np.ndarray, n_quad: int = 5,
) -> dict:
    db = (b_max - b_min) / (n_b - 1)
    q_pts = 1 if (n_quad <= 1 or e_sigma <= 1e-12) else 5
    bs = b_min + np.arange(n_b, dtype=np.float64) * db
    v_next = np.where(bs < 0.0, penalty * (-bs), 0.0)
    pol_a = np.zeros((n_periods, n_b), dtype=np.float64)
    a_grid = np.linspace(0.0, a_max, 33)

    for t in range(n_periods - 1, -1, -1):
        s_t = float(price_path[t])
        v_curr = np.empty(n_b, dtype=np.float64)
        for i, b in enumerate(bs):
            best_c = float("inf")
            best_a = 0.0
            for a in a_grid:
                ac = 0.5 * c_abate * a * a
                if q_pts == 1:
                    b_raw = b + alloc_free - (e_mean - a)
                    cont = (s_t * (-b_raw) if b_raw < 0.0 else 0.0) + discount * _interp1d(max(0.0, b_raw), b_min, db, v_next)
                else:
                    cont = 0.0
                    for q in range(5):
                        e_q = max(0.0, e_mean + e_sigma * math.sqrt(2.0) * GH_NODES[q])
                        b_raw = b + alloc_free - (e_q - a)
                        cont += GH_WEIGHTS[q] * ((s_t * (-b_raw) if b_raw < 0.0 else 0.0) + discount * _interp1d(max(0.0, b_raw), b_min, db, v_next))
                if ac + cont < best_c:
                    best_c = ac + cont
                    best_a = float(a)
            v_curr[i] = best_c
            pol_a[t, i] = best_a
        v_next = v_curr

    v0 = _interp1d(b_init, b_min, db, v_next)
    ap = np.zeros(n_periods, dtype=np.float64)
    bp = np.zeros(n_periods, dtype=np.float64)
    b_cur = b_init
    for t in range(n_periods):
        a_t = _interp1d(b_cur, b_min, db, pol_a[t])
        ap[t] = a_t
        bp[t] = b_cur
        b_cur = max(0.0, b_cur + alloc_free - (e_mean - a_t))
    return {"v0": v0, "abate_path": ap, "bank_path": bp, "policy_a": pol_a}


def solve_mfg_equilibrium(
    type_weights: np.ndarray, c_abate: np.ndarray, a_max: np.ndarray, e_baseline: np.ndarray,
    cap_path: np.ndarray, b0_total: float, penalty: float, discount: float, msr_enabled: bool,
    msr_hi_thresh: float, msr_lo_thresh: float, msr_intake_rate: float, msr_release_amt: float,
    msr_cancel_enabled: bool, msr_cancel_cap: float, damping: float, use_fictitious_play: bool,
    max_iters: int, tol: float,
) -> dict:
    n_p = cap_path.size
    agg_base = float(np.dot(type_weights, e_baseline))
    price_sens = 1.0 / max(1e-3, float(np.sum(type_weights / np.maximum(1e-6, c_abate))))
    sum_disc = float(np.sum(discount ** np.arange(n_p, dtype=np.float64)))
    price = np.full(n_p, 0.35 * penalty, dtype=np.float64)
    tnac = np.zeros(n_p, dtype=np.float64)
    msr_st = np.zeros(n_p, dtype=np.float64)
    canc = np.zeros(n_p, dtype=np.float64)
    agg_a = np.zeros(n_p, dtype=np.float64)
    res_hist = []

    for it in range(max_iters):
        bank = b0_total
        msr_cur = 0.0
        for t in range(n_p):
            a_tot = float(np.dot(type_weights, np.clip(price[t] / c_abate, 0.0, a_max)))
            agg_a[t] = a_tot
            adj = can = 0.0
            if msr_enabled:
                msr_cur, adj, can = _step_msr(bank, msr_cur, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt, msr_cancel_enabled, msr_cancel_cap)
            bank = bank + max(0.0, float(cap_path[t]) + adj) - (agg_base - a_tot)
            tnac[t], msr_st[t], canc[t] = bank, msr_cur, can

        target = np.zeros(n_p, dtype=np.float64)
        gain = 1.0 if use_fictitious_play else 2.6
        p_last = min(penalty, max(0.0, price[-1] - gain * price_sens * (tnac[-1] / max(1.0, sum_disc))))
        target[-1] = p_last
        for t in range(n_p - 2, -1, -1):
            ph = discount * target[t + 1]
            if tnac[t] < 0.0:
                ph = min(penalty, ph + 0.45 * price_sens * (-tnac[t]))
            target[t] = min(penalty, max(0.0, ph))

        res = float(np.max(np.abs(target - price)))
        if tnac[-1] < -1e-3:
            res = max(res, -tnac[-1] * 0.25)
        elif 1e-3 < price[-1] < penalty - 1e-3:
            res = max(res, abs(tnac[-1]) * price_sens / max(1.0, sum_disc))
        res_hist.append(res)
        alpha = min(damping, 1.8 / ((it + 2.0) ** 0.55)) if use_fictitious_play else damping
        price = np.clip((1.0 - alpha) * price + alpha * target, 0.0, penalty * 1.5)
        cleared = (abs(tnac[-1]) < 0.05) or (price[-1] <= 1e-3) or (price[-1] >= penalty - 1e-3)
        if res < tol and cleared:
            break

    bank = b0_total
    msr_cur = 0.0
    type_a = np.zeros((n_p, type_weights.size), dtype=np.float64)
    for t in range(n_p):
        ai = np.clip(price[t] / c_abate, 0.0, a_max)
        type_a[t] = ai
        a_tot = float(np.dot(type_weights, ai))
        adj = can = 0.0
        if msr_enabled:
            msr_cur, adj, can = _step_msr(bank, msr_cur, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt, msr_cancel_enabled, msr_cancel_cap)
        bank = bank + max(0.0, float(cap_path[t]) + adj) - (agg_base - a_tot)
        tnac[t], msr_st[t], canc[t], agg_a[t] = bank, msr_cur, can, a_tot
    return {
        "price": price, "tnac": tnac, "msr_stock": msr_st, "cancelled": canc,
        "agg_abate": agg_a, "type_abate": type_a, "residual_hist": np.asarray(res_hist), "iters_used": len(res_hist),
    }


def simulate_stochastic_ets(
    seed: int, n_paths: int, type_weights: np.ndarray, c_abate: np.ndarray, a_max: np.ndarray,
    e_baseline: np.ndarray, e_sigma: np.ndarray, cap_path: np.ndarray, b0_total: float,
    penalty: float, discount: float, myopic_mode: bool, msr_enabled: bool,
    msr_hi_thresh: float, msr_lo_thresh: float, msr_intake_rate: float, msr_release_amt: float,
    msr_cancel_enabled: bool, msr_cancel_cap: float, leakage_elast: float, cbam_coverage: float,
) -> dict:
    eq = solve_mfg_equilibrium(
        type_weights, c_abate, a_max, e_baseline, cap_path, b0_total, penalty, discount,
        msr_enabled, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt,
        msr_cancel_enabled, msr_cancel_cap, 0.30, True, 200, 1e-4,
    )
    n_p = cap_path.size
    agg_base = float(np.dot(type_weights, e_baseline))
    price_sens = 1.0 / max(1e-3, float(np.sum(type_weights / np.maximum(1e-6, c_abate))))
    rng = np.random.default_rng(seed)

    all_p = []
    p_traj = np.zeros(n_p)
    tn_traj = np.zeros(n_p)
    sum_vol = sum_comp = sum_cost = sum_dom = sum_leak = 0.0
    for _ in range(n_paths):
        bank = b0_total
        msr_cur = 0.0
        p_prev = float(eq["price"][0])
        pcost = pdom = pleak = psqd = 0.0
        for t in range(n_p):
            rem = n_p - t
            adj = 0.0
            if msr_enabled:
                msr_cur, adj, _ = _step_msr(bank, msr_cur, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt, msr_cancel_enabled, msr_cancel_cap)
            eff_cap = max(0.0, float(cap_path[t]) + adj)
            if not myopic_mode:
                p_t = float(np.clip(eq["price"][t] + 0.60 * price_sens * ((eq["tnac"][t] - bank) / max(1, rem)), 1.0, penalty))
            else:
                cur_def = (agg_base - eff_cap) - bank
                p_t = float(np.clip(0.35 * p_prev + 0.65 * (eq["price"][0] + 1.15 * price_sens * max(-0.4 * agg_base, cur_def)), 1.0, penalty))
            zm = rng.standard_normal()
            zs = 0.70 * zm + 0.7141428 * rng.standard_normal(type_weights.size)
            e_real = float(np.dot(type_weights, np.maximum(0.0, e_baseline + e_sigma * zs)))
            ai = np.clip(p_t / c_abate, 0.0, a_max)
            a_tot = float(np.dot(type_weights, ai))
            pcost += float(np.dot(type_weights, 0.5 * c_abate * ai * ai))
            pdom += a_tot
            pleak += leakage_elast * (1.0 - cbam_coverage) * a_tot * (p_t / max(1.0, penalty))
            bank = bank + eff_cap - (e_real - a_tot)
            all_p.append(p_t)
            if t > 0:
                psqd += (p_t - p_prev) ** 2
            p_prev = p_t
            p_traj[t] += p_t
            tn_traj[t] += bank
        if bank < 0.0:
            pcost += penalty * (-bank)
        else:
            sum_comp += 1.0
        sum_vol += math.sqrt(psqd / max(1, n_p - 1))
        sum_cost += pcost
        sum_dom += pdom
        sum_leak += pleak

    return {
        "mean_price": float(np.mean(all_p)),
        "price_vol": sum_vol / n_paths,
        "price_p95": float(np.quantile(all_p, 0.95)),
        "compliance_rate": sum_comp / n_paths,
        "total_abate_cost": sum_cost / n_paths,
        "dom_abate": sum_dom / n_paths,
        "leakage_rate": (sum_leak / sum_dom) if sum_dom > 1e-9 else 0.0,
        "net_global_abate": (sum_dom - sum_leak) / n_paths,
        "price_traj_mean": p_traj / n_paths,
        "tnac_traj_mean": tn_traj / n_paths,
    }
