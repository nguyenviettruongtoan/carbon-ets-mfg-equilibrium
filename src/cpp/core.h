#pragma once

#include <cstdint>

#if defined(_WIN32)
  #define ETS_API extern "C" __declspec(dllexport)
#else
  #define ETS_API extern "C" __attribute__((visibility("default")))
#endif

// Exact Backward Dynamic Programming (HJB) for a single firm's optimal dynamic abatement
// & allowance banking under a deterministic/expected permit price path S[0..T-1].
// State: banked allowances b on uniform grid [b_min, b_max] with n_b grid points.
// Per-period cost: 0.5 * c_abate * a^2 + S[t] * (u_buy) + penalty * max(0, -b_next) at terminal T.
// Returns optimal value V_0(b_0) in *out_v0 and optimal deterministic trajectory a[t], b[t].
ETS_API int32_t ets_solve_firm_dp(
    int32_t n_periods,
    int32_t n_b,
    double b_min,
    double b_max,
    double b_init,
    double c_abate,
    double a_max,
    double e_mean,
    double e_sigma,
    double alloc_free,
    double penalty,
    double discount,
    const double* price_path,
    int32_t n_quad,
    double* out_v0,
    double* out_abate_path,
    double* out_bank_path,
    double* out_policy_a
);

// Forward-Backward Mean-Field Game (MFG) Equilibrium Solver via Fictitious Play / Damped Picard
// across M heterogeneous firm types with endogenous rational-expectations carbon price path S[t],
// banking dynamics, and optional EU ETS Market Stability Reserve (MSR) intake/release/cancellation.
ETS_API int32_t ets_solve_mfg_equilibrium(
    int32_t n_periods,
    int32_t n_types,
    const double* type_weights,
    const double* c_abate,
    const double* a_max,
    const double* e_baseline,
    const double* cap_path,
    double b0_total,
    double penalty,
    double discount,
    int32_t msr_enabled,
    double msr_hi_thresh,
    double msr_lo_thresh,
    double msr_intake_rate,
    double msr_release_amt,
    int32_t msr_cancel_enabled,
    double msr_cancel_cap,
    double damping,
    int32_t use_fictitious_play,
    int32_t max_iters,
    double tol,
    double* out_price,
    double* out_tnac,
    double* out_msr_stock,
    double* out_cancelled,
    double* out_agg_abate,
    double* out_type_abate,
    double* out_residual_hist,
    int32_t* out_iters_used
);

// Fast Monte Carlo CRN stochastic multi-period ETS simulator with rational vs myopic firms,
// stochastic emissions shocks, EU ETS MSR feedback, and CBAM carbon leakage accounting.
ETS_API int32_t ets_simulate_stochastic_ets(
    uint64_t seed,
    int32_t n_paths,
    int32_t n_periods,
    int32_t n_types,
    const double* type_weights,
    const double* c_abate,
    const double* a_max,
    const double* e_baseline,
    const double* e_sigma,
    const double* cap_path,
    double b0_total,
    double penalty,
    double discount,
    int32_t myopic_mode,
    int32_t msr_enabled,
    double msr_hi_thresh,
    double msr_lo_thresh,
    double msr_intake_rate,
    double msr_release_amt,
    int32_t msr_cancel_enabled,
    double msr_cancel_cap,
    double leakage_elast,
    double cbam_coverage,
    double* out_mean_price,
    double* out_price_vol,
    double* out_price_p95,
    double* out_compliance_rate,
    double* out_total_abate_cost,
    double* out_dom_abate,
    double* out_leakage_rate,
    double* out_net_global_abate,
    double* out_price_traj_mean,
    double* out_tnac_traj_mean
);
