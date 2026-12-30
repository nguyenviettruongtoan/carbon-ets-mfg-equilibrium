"""Core mathematical tests: First Welfare Theorem (MFG vs Social Planner QP), Hotelling, MSR."""

import numpy as np
import pytest

from ets import backend
from ets.market import ETSMarketConfig, solve_social_planner_qp


def test_mfg_matches_social_planner_first_welfare_theorem():
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    qp = solve_social_planner_qp(cfg)
    assert qp["success"]
    mfg = backend.solve_mfg_equilibrium(
        arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
        cfg.b0_total, cfg.penalty, cfg.discount, msr_enabled=False,
        damping=0.30, use_fictitious_play=True, max_iters=350, tol=1e-4,
    )
    # First Welfare Theorem: MFG discounted abatement cost matches Social Planner QP closely!
    disc = cfg.discount ** np.arange(cfg.n_periods)
    mfg_cost = float(np.dot(disc, np.sum(arr["type_weights"][None, :] * 0.5 * arr["c_abate"][None, :] * (mfg["type_abate"] ** 2), axis=1)))
    rel_gap = abs(mfg_cost - qp["total_disc_cost"]) / qp["total_disc_cost"]
    assert rel_gap < 0.02
    # Hotelling rule when TNAC > 0: S_{t+1} / S_t ≈ 1 / discount
    pos_bank = mfg["tnac"][:-1] > 1.0
    if np.any(pos_bank):
        ratios = mfg["price"][1:][pos_bank] / np.maximum(1e-6, mfg["price"][:-1][pos_bank])
        assert np.max(np.abs(ratios - (1.0 / cfg.discount))) < 0.03


def test_msr_cancellation_raises_equilibrium_carbon_price():
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    eq_no = backend.solve_mfg_equilibrium(
        arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
        cfg.b0_total, cfg.penalty, cfg.discount, msr_enabled=False,
    )
    eq_msr = backend.solve_mfg_equilibrium(
        arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
        cfg.b0_total, cfg.penalty, cfg.discount, msr_enabled=True, msr_cancel_enabled=True,
    )
    assert float(np.sum(eq_msr["cancelled"])) > 0.0
    assert float(np.mean(eq_msr["price"])) > float(np.mean(eq_no["price"]))


def test_cbam_strictly_reduces_carbon_leakage():
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    r0 = backend.simulate_stochastic_ets(
        7, 2000, arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["e_sigma"],
        arr["cap_path"], cfg.b0_total, cbam_coverage=0.0,
    )
    r1 = backend.simulate_stochastic_ets(
        7, 2000, arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["e_sigma"],
        arr["cap_path"], cfg.b0_total, cbam_coverage=0.80,
    )
    assert r1["leakage_rate"] < r0["leakage_rate"] * 0.30
    assert r1["net_global_abate"] > r0["net_global_abate"]
