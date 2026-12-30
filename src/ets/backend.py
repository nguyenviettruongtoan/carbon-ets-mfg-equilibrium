"""Runtime ctypes GIL-free loader for the native C++17 ETS MFG/HJB core."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from . import _ref
from .build_cpp import library_path

_LIB = None
CPP_AVAILABLE = False


def _load_library():
    global _LIB, CPP_AVAILABLE
    p: Path = library_path()
    if not p.exists():
        return None
    try:
        lib = ctypes.CDLL(str(p))
    except OSError:
        return None

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.ets_solve_firm_dp.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, c_f64_p, ctypes.c_int32,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.ets_solve_firm_dp.restype = ctypes.c_int32

    lib.ets_solve_mfg_equilibrium.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i32_p,
    ]
    lib.ets_solve_mfg_equilibrium.restype = ctypes.c_int32

    lib.ets_simulate_stochastic_ets.argtypes = [
        ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.ets_simulate_stochastic_ets.restype = ctypes.c_int32

    _LIB = lib
    CPP_AVAILABLE = True
    return lib


_load_library()


def active_backend() -> str:
    return "cpp17" if CPP_AVAILABLE else "python"


def _f64p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if arr.size > 0 else ctypes.POINTER(ctypes.c_double)()


def solve_firm_dp(
    n_periods: int,
    n_b: int,
    b_min: float,
    b_max: float,
    b_init: float,
    c_abate: float,
    a_max: float,
    e_mean: float,
    e_sigma: float,
    alloc_free: float,
    penalty: float,
    discount: float,
    price_path: np.ndarray,
    n_quad: int = 5,
    force_ref: bool = False,
) -> dict:
    pp = np.ascontiguousarray(price_path, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.solve_firm_dp(
            n_periods, n_b, b_min, b_max, b_init, c_abate, a_max, e_mean, e_sigma,
            alloc_free, penalty, discount, pp, n_quad,
        )
    v0 = ctypes.c_double()
    ap = np.zeros(n_periods, dtype=np.float64)
    bp = np.zeros(n_periods, dtype=np.float64)
    pol = np.zeros((n_periods, n_b), dtype=np.float64)
    rc = _LIB.ets_solve_firm_dp(
        int(n_periods), int(n_b), float(b_min), float(b_max), float(b_init),
        float(c_abate), float(a_max), float(e_mean), float(e_sigma), float(alloc_free),
        float(penalty), float(discount), _f64p(pp), int(n_quad),
        ctypes.byref(v0), _f64p(ap), _f64p(bp), _f64p(pol),
    )
    if rc != 0:
        raise RuntimeError(f"ets_solve_firm_dp failed: {rc}")
    return {"v0": float(v0.value), "abate_path": ap, "bank_path": bp, "policy_a": pol}


def solve_mfg_equilibrium(
    type_weights: np.ndarray,
    c_abate: np.ndarray,
    a_max: np.ndarray,
    e_baseline: np.ndarray,
    cap_path: np.ndarray,
    b0_total: float,
    penalty: float = 100.0,
    discount: float = 0.96,
    msr_enabled: bool = False,
    msr_hi_thresh: float = 83.3,
    msr_lo_thresh: float = 40.0,
    msr_intake_rate: float = 0.24,
    msr_release_amt: float = 10.0,
    msr_cancel_enabled: bool = True,
    msr_cancel_cap: float = 40.0,
    damping: float = 0.30,
    use_fictitious_play: bool = True,
    max_iters: int = 250,
    tol: float = 1e-4,
    force_ref: bool = False,
) -> dict:
    tw = np.ascontiguousarray(type_weights, dtype=np.float64)
    ca = np.ascontiguousarray(c_abate, dtype=np.float64)
    am = np.ascontiguousarray(a_max, dtype=np.float64)
    eb = np.ascontiguousarray(e_baseline, dtype=np.float64)
    cp = np.ascontiguousarray(cap_path, dtype=np.float64)
    n_p, n_t = cp.size, tw.size
    if force_ref or not CPP_AVAILABLE:
        return _ref.solve_mfg_equilibrium(
            tw, ca, am, eb, cp, b0_total, penalty, discount, msr_enabled,
            msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt,
            msr_cancel_enabled, msr_cancel_cap, damping, use_fictitious_play, max_iters, tol,
        )
    pr = np.zeros(n_p, dtype=np.float64)
    tn = np.zeros(n_p, dtype=np.float64)
    ms = np.zeros(n_p, dtype=np.float64)
    cn = np.zeros(n_p, dtype=np.float64)
    aa = np.zeros(n_p, dtype=np.float64)
    ta = np.zeros((n_p, n_t), dtype=np.float64)
    rh = np.zeros(max_iters, dtype=np.float64)
    itu = ctypes.c_int32()
    rc = _LIB.ets_solve_mfg_equilibrium(
        int(n_p), int(n_t), _f64p(tw), _f64p(ca), _f64p(am), _f64p(eb), _f64p(cp),
        float(b0_total), float(penalty), float(discount),
        int(msr_enabled), float(msr_hi_thresh), float(msr_lo_thresh), float(msr_intake_rate), float(msr_release_amt),
        int(msr_cancel_enabled), float(msr_cancel_cap), float(damping), int(use_fictitious_play), int(max_iters), float(tol),
        _f64p(pr), _f64p(tn), _f64p(ms), _f64p(cn), _f64p(aa), _f64p(ta), _f64p(rh), ctypes.byref(itu),
    )
    if rc != 0:
        raise RuntimeError(f"ets_solve_mfg_equilibrium failed: {rc}")
    used = int(itu.value)
    return {
        "price": pr, "tnac": tn, "msr_stock": ms, "cancelled": cn,
        "agg_abate": aa, "type_abate": ta, "residual_hist": rh[:used].copy(), "iters_used": used,
    }


def simulate_stochastic_ets(
    seed: int,
    n_paths: int,
    type_weights: np.ndarray,
    c_abate: np.ndarray,
    a_max: np.ndarray,
    e_baseline: np.ndarray,
    e_sigma: np.ndarray,
    cap_path: np.ndarray,
    b0_total: float,
    penalty: float = 100.0,
    discount: float = 0.96,
    myopic_mode: bool = False,
    msr_enabled: bool = False,
    msr_hi_thresh: float = 83.3,
    msr_lo_thresh: float = 40.0,
    msr_intake_rate: float = 0.24,
    msr_release_amt: float = 10.0,
    msr_cancel_enabled: bool = True,
    msr_cancel_cap: float = 40.0,
    leakage_elast: float = 0.45,
    cbam_coverage: float = 0.0,
    force_ref: bool = False,
) -> dict:
    tw = np.ascontiguousarray(type_weights, dtype=np.float64)
    ca = np.ascontiguousarray(c_abate, dtype=np.float64)
    am = np.ascontiguousarray(a_max, dtype=np.float64)
    eb = np.ascontiguousarray(e_baseline, dtype=np.float64)
    es = np.ascontiguousarray(e_sigma, dtype=np.float64)
    cp = np.ascontiguousarray(cap_path, dtype=np.float64)
    n_p, n_t = cp.size, tw.size
    if force_ref or not CPP_AVAILABLE:
        return _ref.simulate_stochastic_ets(
            seed, n_paths, tw, ca, am, eb, es, cp, b0_total, penalty, discount,
            myopic_mode, msr_enabled, msr_hi_thresh, msr_lo_thresh, msr_intake_rate,
            msr_release_amt, msr_cancel_enabled, msr_cancel_cap, leakage_elast, cbam_coverage,
        )
    mp, pv, pp95, comp, cost, dab, lkr, nga = (ctypes.c_double() for _ in range(8))
    pt = np.zeros(n_p, dtype=np.float64)
    tt = np.zeros(n_p, dtype=np.float64)
    rc = _LIB.ets_simulate_stochastic_ets(
        int(seed), int(n_paths), int(n_p), int(n_t),
        _f64p(tw), _f64p(ca), _f64p(am), _f64p(eb), _f64p(es), _f64p(cp),
        float(b0_total), float(penalty), float(discount), int(myopic_mode),
        int(msr_enabled), float(msr_hi_thresh), float(msr_lo_thresh), float(msr_intake_rate), float(msr_release_amt),
        int(msr_cancel_enabled), float(msr_cancel_cap), float(leakage_elast), float(cbam_coverage),
        ctypes.byref(mp), ctypes.byref(pv), ctypes.byref(pp95), ctypes.byref(comp),
        ctypes.byref(cost), ctypes.byref(dab), ctypes.byref(lkr), ctypes.byref(nga),
        _f64p(pt), _f64p(tt),
    )
    if rc != 0:
        raise RuntimeError(f"ets_simulate_stochastic_ets failed: {rc}")
    return {
        "mean_price": float(mp.value), "price_vol": float(pv.value), "price_p95": float(pp95.value),
        "compliance_rate": float(comp.value), "total_abate_cost": float(cost.value),
        "dom_abate": float(dab.value), "leakage_rate": float(lkr.value),
        "net_global_abate": float(nga.value), "price_traj_mean": pt, "tnac_traj_mean": tt,
    }
