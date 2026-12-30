"""Full & --quick reproducible benchmark suite for carbon-ets-mfg-equilibrium."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ets import CPP_AVAILABLE, active_backend, backend
from ets.market import ETSMarketConfig, solve_social_planner_qp
from ets.neural_policy import train_neural_abatement_policy
from ets.stats import mean_ci95


def run_exp1_mfg_convergence_and_fwt(out_dir: Path) -> dict:
    print("[Exp 1] MFG First Welfare Theorem verification & Cobweb oscillation vs Fictitious Play...")
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    qp = solve_social_planner_qp(cfg)

    rows_conv = []
    configs = [
        ("Undamped Fixed-Point (ω=1.0)", 1.0, False),
        ("Aggressive Fixed-Point (ω=0.75)", 0.75, False),
        ("Damped Picard (ω=0.25)", 0.25, False),
        ("Fictitious Play (1/(k+3))", 0.35, True),
    ]
    disc = cfg.discount ** np.arange(cfg.n_periods)
    summary_m = {}
    for label, damp, fp in configs:
        res = backend.solve_mfg_equilibrium(
            arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
            cfg.b0_total, cfg.penalty, cfg.discount, msr_enabled=False,
            damping=damp, use_fictitious_play=fp, max_iters=160, tol=1e-4,
        )
        mfg_cost = float(np.dot(disc, np.sum(arr["type_weights"][None, :] * 0.5 * arr["c_abate"][None, :] * (res["type_abate"] ** 2), axis=1)))
        gap_pct = 100.0 * (mfg_cost - qp["total_disc_cost"]) / qp["total_disc_cost"]
        summary_m[label] = {
            "iters": res["iters_used"],
            "final_res": float(res["residual_hist"][-1]),
            "fwt_gap_pct": gap_pct,
        }
        for k, rv in enumerate(res["residual_hist"]):
            rows_conv.append({"method": label, "iter": k + 1, "residual": float(rv), "fwt_gap_pct": gap_pct})

    pd.DataFrame(rows_conv).to_csv(out_dir / "mfg_convergence.csv", index=False)
    return {"qp_social_cost": float(qp["total_disc_cost"]), "methods": summary_m}


def run_exp2_msr_green_paradox(out_dir: Path, n_seeds: int, n_paths: int) -> dict:
    print("[Exp 2] EU ETS Market Stability Reserve (MSR) intake & cancellation Green Paradox...")
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    rows = []
    traj_rows = []
    scenarios = [
        ("No MSR", False, 0.0, False),
        ("MSR 12% (no cancel)", True, 0.12, False),
        ("MSR 12% + Cancel", True, 0.12, True),
        ("EU ETS MSR 24% + Cancel", True, 0.24, True),
        ("Aggressive MSR 36% + Cancel", True, 0.36, True),
    ]
    for label, msr_on, rate, can_on in scenarios:
        eq = backend.solve_mfg_equilibrium(
            arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"],
            cfg.b0_total, cfg.penalty, cfg.discount, msr_enabled=msr_on,
            msr_hi_thresh=cfg.msr_hi_thresh, msr_lo_thresh=cfg.msr_lo_thresh,
            msr_intake_rate=rate, msr_release_amt=cfg.msr_release_amt,
            msr_cancel_enabled=can_on, msr_cancel_cap=cfg.msr_cancel_cap,
        )
        mps, vols, p95s, costs, doms = [], [], [], [], []
        for s in range(n_seeds):
            sim = backend.simulate_stochastic_ets(
                2000 + s, n_paths, arr["type_weights"], arr["c_abate"], arr["a_max"],
                arr["e_baseline"], arr["e_sigma"], arr["cap_path"], cfg.b0_total,
                cfg.penalty, cfg.discount, myopic_mode=False, msr_enabled=msr_on,
                msr_hi_thresh=cfg.msr_hi_thresh, msr_lo_thresh=cfg.msr_lo_thresh,
                msr_intake_rate=rate, msr_release_amt=cfg.msr_release_amt,
                msr_cancel_enabled=can_on, msr_cancel_cap=cfg.msr_cancel_cap,
            )
            mps.append(sim["mean_price"])
            vols.append(sim["price_vol"])
            p95s.append(sim["price_p95"])
            costs.append(sim["total_abate_cost"])
            doms.append(sim["dom_abate"])
        rows.append({
            "scenario": label,
            "intake_rate": rate,
            "cancel_enabled": can_on,
            "eq_price_t0": float(eq["price"][0]),
            "eq_price_mean": float(np.mean(eq["price"])),
            "total_cancelled_mt": float(np.sum(eq["cancelled"])),
            "sim_price_mean": mean_ci95(mps)[0],
            "sim_price_ci95": mean_ci95(mps)[1],
            "price_vol_mean": mean_ci95(vols)[0],
            "price_p95_mean": mean_ci95(p95s)[0],
            "total_cost_mean": mean_ci95(costs)[0],
            "dom_abate_mean": mean_ci95(doms)[0],
        })
        for t in range(cfg.n_periods):
            traj_rows.append({
                "scenario": label, "period": t,
                "eq_price": float(eq["price"][t]), "eq_tnac": float(eq["tnac"][t]),
                "eq_msr_stock": float(eq["msr_stock"][t]),
            })

    pd.DataFrame(rows).to_csv(out_dir / "msr_green_paradox.csv", index=False)
    pd.DataFrame(traj_rows).to_csv(out_dir / "msr_trajectories.csv", index=False)
    return {"scenarios": len(scenarios)}


def run_exp3_rational_vs_myopic(out_dir: Path, n_seeds: int, n_paths: int) -> dict:
    print("[Exp 3] Rational-Expectations MFG vs Myopic firms across volatility stress...")
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    rows = []
    for vol_scale in [0.5, 1.0, 1.5, 2.2]:
        sig = arr["e_sigma"] * vol_scale
        for myopic, mode_lbl in [(False, "Rational MFG"), (True, "Myopic Backward-Looking")]:
            for msr_on, msr_lbl in [(False, "No MSR"), (True, "EU MSR 24%")]:
                mps, vols, comps, costs = [], [], [], []
                for s in range(n_seeds):
                    sim = backend.simulate_stochastic_ets(
                        3000 + s, n_paths, arr["type_weights"], arr["c_abate"], arr["a_max"],
                        arr["e_baseline"], sig, arr["cap_path"], cfg.b0_total,
                        cfg.penalty, cfg.discount, myopic_mode=myopic, msr_enabled=msr_on,
                    )
                    mps.append(sim["mean_price"])
                    vols.append(sim["price_vol"])
                    comps.append(sim["compliance_rate"])
                    costs.append(sim["total_abate_cost"])
                rows.append({
                    "vol_scale": vol_scale, "behavior": mode_lbl, "msr": msr_lbl,
                    "mean_price": mean_ci95(mps)[0], "mean_price_ci95": mean_ci95(mps)[1],
                    "price_vol": mean_ci95(vols)[0], "price_vol_ci95": mean_ci95(vols)[1],
                    "compliance_rate": mean_ci95(comps)[0],
                    "total_cost": mean_ci95(costs)[0], "total_cost_ci95": mean_ci95(costs)[1],
                })
    pd.DataFrame(rows).to_csv(out_dir / "rational_vs_myopic.csv", index=False)
    return {"vol_scales": 4}


def run_exp4_cbam_leakage(out_dir: Path, n_seeds: int, n_paths: int) -> dict:
    print("[Exp 4] Unilateral cap tightening carbon leakage & CBAM mitigation...")
    cfg = ETSMarketConfig()
    rows = []
    for cap_scale, cap_lbl in [(1.0, "Baseline Cap"), (0.85, "Tight Cap (-15%)"), (0.70, "Aggressive Cap (-30%)")]:
        arr = cfg.arrays(cap_scale=cap_scale)
        for cbam in [0.0, 0.40, 0.80, 1.0]:
            mps, lks, doms, nets, costs = [], [], [], [], []
            for s in range(n_seeds):
                sim = backend.simulate_stochastic_ets(
                    4000 + s, n_paths, arr["type_weights"], arr["c_abate"], arr["a_max"],
                    arr["e_baseline"], arr["e_sigma"], arr["cap_path"], cfg.b0_total,
                    cfg.penalty, cfg.discount, myopic_mode=False, msr_enabled=True,
                    leakage_elast=0.55, cbam_coverage=cbam,
                )
                mps.append(sim["mean_price"])
                lks.append(sim["leakage_rate"])
                doms.append(sim["dom_abate"])
                nets.append(sim["net_global_abate"])
                costs.append(sim["total_abate_cost"])
            rows.append({
                "cap_regime": cap_lbl, "cap_scale": cap_scale, "cbam_coverage": cbam,
                "mean_price": mean_ci95(mps)[0],
                "leakage_rate_mean": mean_ci95(lks)[0], "leakage_rate_ci95": mean_ci95(lks)[1],
                "dom_abate_mean": mean_ci95(doms)[0],
                "net_global_abate_mean": mean_ci95(nets)[0], "net_global_abate_ci95": mean_ci95(nets)[1],
                "total_cost_mean": mean_ci95(costs)[0],
            })
    pd.DataFrame(rows).to_csv(out_dir / "cbam_leakage.csv", index=False)
    return {"cap_regimes": 3}


def run_exp5_neural_vs_dp_and_cpp(out_dir: Path, n_seeds: int) -> dict:
    print("[Exp 5] PyTorch Neural Abatement Controller vs Exact C++17 HJB DP & Speedup Benchmark...")
    p_path = np.linspace(38.0, 68.0, 12)
    rows_nn = []
    for sig in [2.0, 6.0, 12.0]:
        dp = backend.solve_firm_dp(12, 81, -15.0, 100.0, 15.0, 2.5, 35.0, 42.0, sig, 33.0, 100.0, 0.96, p_path, n_quad=5)
        nn_costs, myopic_costs = [], []
        # Myopic static baseline a = clamp(S_t / c, 0, a_max)
        rng = np.random.default_rng(500 + int(sig))
        z_ev = rng.standard_normal((4000, 12))
        b = np.full(4000, 15.0)
        mc_c = np.zeros(4000)
        disc = 1.0
        for t in range(12):
            a_t = min(35.0, p_path[t] / 2.5)
            e_t = np.maximum(0.0, 42.0 + sig * z_ev[:, t])
            b_raw = b + 33.0 - (e_t - a_t)
            mc_c += disc * (0.5 * 2.5 * a_t * a_t + p_path[t] * np.maximum(0.0, -b_raw))
            b = np.maximum(0.0, b_raw)
            disc *= 0.96
        static_cost = float(np.mean(mc_c))

        for s in range(min(n_seeds, 6)):
            nn = train_neural_abatement_policy(12, 15.0, 2.5, 35.0, 42.0, sig, 33.0, 100.0, 0.96, p_path, epochs=130, seed=s)
            nn_costs.append(nn["eval_cost"])
        nn_mu, nn_hw, _ = mean_ci95(nn_costs)
        rows_nn.append({
            "e_sigma": sig,
            "hjb_dp_exact_cost": dp["v0"],
            "neural_cost_mean": nn_mu,
            "neural_cost_ci95": nn_hw,
            "neural_gap_pct": 100.0 * (nn_mu - dp["v0"]) / dp["v0"],
            "static_foc_cost": static_cost,
            "static_gap_pct": 100.0 * (static_cost - dp["v0"]) / dp["v0"],
        })
    pd.DataFrame(rows_nn).to_csv(out_dir / "neural_vs_hjb_dp.csv", index=False)

    # C++17 vs pure-Python benchmark
    cfg = ETSMarketConfig()
    arr = cfg.arrays()
    rows_bm = []
    for nb in [61, 161]:
        t0 = time.perf_counter()
        backend.solve_firm_dp(16, nb, -15.0, 100.0, 15.0, 2.5, 35.0, 42.0, 6.0, 33.0, 100.0, 0.96, np.linspace(35, 70, 16), n_quad=5, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.solve_firm_dp(16, nb, -15.0, 100.0, 15.0, 2.5, 35.0, 42.0, 6.0, 33.0, 100.0, 0.96, np.linspace(35, 70, 16), n_quad=5, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Firm HJB DP (5-pt GH)", "size": nb, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    t0 = time.perf_counter()
    backend.solve_mfg_equilibrium(arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"], cfg.b0_total, msr_enabled=True, max_iters=250, force_ref=True)
    t_py = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    backend.solve_mfg_equilibrium(arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"], cfg.b0_total, msr_enabled=True, max_iters=250, force_ref=False)
    t_cpp = (time.perf_counter() - t0) * 1000.0
    rows_bm.append({"kernel": "MFG Equilibrium + MSR", "size": 250, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    for n_p in [2000, 10000]:
        t0 = time.perf_counter()
        backend.simulate_stochastic_ets(1, n_p, arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["e_sigma"], arr["cap_path"], cfg.b0_total, msr_enabled=True, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.simulate_stochastic_ets(1, n_p, arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["e_sigma"], arr["cap_path"], cfg.b0_total, msr_enabled=True, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "Stochastic ETS Sim", "size": n_p, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    pd.DataFrame(rows_bm).to_csv(out_dir / "cpp_benchmark.csv", index=False)
    return {"max_speedup": float(max(r["speedup"] for r in rows_bm)), "backend": active_backend()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else (Path("reports/quick") if args.quick else Path("reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    n_seeds, n_paths = (3, 1000) if args.quick else (12, 6000)
    print(f"=== carbon-ets-mfg-equilibrium | mode={'quick' if args.quick else 'full'} | backend={active_backend()} (CPP={CPP_AVAILABLE}) ===")
    s1 = run_exp1_mfg_convergence_and_fwt(out_dir)
    s2 = run_exp2_msr_green_paradox(out_dir, n_seeds=n_seeds, n_paths=n_paths)
    s3 = run_exp3_rational_vs_myopic(out_dir, n_seeds=n_seeds, n_paths=n_paths)
    s4 = run_exp4_cbam_leakage(out_dir, n_seeds=n_seeds, n_paths=n_paths)
    s5 = run_exp5_neural_vs_dp_and_cpp(out_dir, n_seeds=n_seeds)

    elapsed = time.perf_counter() - t0
    meta = {
        "mode": "quick" if args.quick else "full",
        "backend": active_backend(),
        "cpp_available": CPP_AVAILABLE,
        "elapsed_seconds": round(elapsed, 2),
        "n_seeds": n_seeds,
        "n_paths_per_seed": n_paths,
        "exp1": s1, "exp2": s2, "exp3": s3, "exp4": s4, "exp5": s5,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Done in {elapsed:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
