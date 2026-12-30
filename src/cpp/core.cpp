#include "core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {

// 5-point Gauss-Hermite nodes and weights for standard normal expectation E[f(Z)].
constexpr double kGHNodes[5] = {-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856};
constexpr double kGHWeights[5] = {0.019953242059045913, 0.39361932315224116, 0.9453087204829419, 0.39361932315224116, 0.019953242059045913};
constexpr double kInvSqrtPi = 0.5641895835477563;

inline double interp1d(double x, double xmin, double dx, int32_t n, const double* y) {
    if (x <= xmin) return y[0] + (x - xmin) * (y[1] - y[0]) / dx;
    const double pos = (x - xmin) / dx;
    if (pos >= static_cast<double>(n - 1)) {
        return y[n - 1] + (pos - static_cast<double>(n - 1)) * (y[n - 1] - y[n - 2]);
    }
    const int32_t i = static_cast<int32_t>(pos);
    const double frac = pos - static_cast<double>(i);
    return y[i] * (1.0 - frac) + y[i + 1] * frac;
}

// Compute EU ETS MSR intake, release, cancellation for a given TNAC & MSR stock.
inline void step_msr(
    double tnac,
    double& msr_stock,
    double hi_thresh,
    double lo_thresh,
    double intake_rate,
    double release_amt,
    int32_t cancel_enabled,
    double cancel_cap,
    double& net_supply_adj,
    double& cancelled
) {
    net_supply_adj = 0.0;
    cancelled = 0.0;
    if (tnac > hi_thresh) {
        const double intake = intake_rate * tnac;
        msr_stock += intake;
        net_supply_adj = -intake;
    } else if (tnac < lo_thresh && msr_stock > 0.0) {
        const double rel = std::min(release_amt, msr_stock);
        msr_stock -= rel;
        net_supply_adj = rel;
    }
    if (cancel_enabled && msr_stock > cancel_cap) {
        cancelled = msr_stock - cancel_cap;
        msr_stock = cancel_cap;
    }
}

} // namespace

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
) {
    if (n_periods <= 0 || n_b < 5 || !price_path || !out_v0) return -1;
    const double db = (b_max - b_min) / static_cast<double>(n_b - 1);
    const int32_t q_pts = (n_quad <= 1 || e_sigma <= 1e-12) ? 1 : 5;

    std::vector<double> v_next(static_cast<std::size_t>(n_b), 0.0);
    std::vector<double> v_curr(static_cast<std::size_t>(n_b), 0.0);
    std::vector<double> pol_a(static_cast<std::size_t>(n_periods) * static_cast<std::size_t>(n_b), 0.0);

    // Terminal condition: any deficit b < 0 pays penalty; surplus bank valued at terminal salvage 0
    for (int32_t i = 0; i < n_b; ++i) {
        const double b = b_min + static_cast<double>(i) * db;
        v_next[i] = (b < 0.0) ? (penalty * (-b)) : 0.0;
    }

    // Backward Bellman induction:
    // Choice: abatement a in [0, a_max] and permit trade u (buy >0, sell <0) -> since permit market is liquid
    // at price S[t], bank next period b' = b + alloc + u - (e - a) with linear trading cost S[t]*u.
    // Wait: substituting u = b' - b - alloc + e - a separates a and b'!
    // Exact FOC for abatement: c_abate * a = S[t] -> a*(t) = clamp(S[t]/c_abate, 0, a_max),
    // PLUS when trading is constrained (or bank-only without external market), we solve full 2D grid over a!
    // Here we model banking-constrained firm (no borrowing beyond b_min, trade cost quadratic friction 0.5*0.02*u^2):
    constexpr int32_t kGridA = 33;
    const double da = a_max / static_cast<double>(kGridA - 1);

    for (int32_t t = n_periods - 1; t >= 0; --t) {
        const double s_t = price_path[t];
        for (int32_t i = 0; i < n_b; ++i) {
            const double b = b_min + static_cast<double>(i) * db;
            double best_cost = std::numeric_limits<double>::infinity();
            double best_a = 0.0;

            for (int32_t ia = 0; ia < kGridA; ++ia) {
                const double a = static_cast<double>(ia) * da;
                const double abate_cost = 0.5 * c_abate * a * a;
                // Expected continuation cost over emissions shock e = e_mean + e_sigma * Z
                // Firm clears compliance via market purchase if b + alloc - (e - a) < 0 at price s_t
                double cont = 0.0;
                if (q_pts == 1) {
                    const double net_e = e_mean - a;
                    const double b_raw = b + alloc_free - net_e;
                    // Optimal market buy/sell: if b_raw < 0, must buy -b_raw at s_t (or carry deficit)
                    const double buy_cost = (b_raw < 0.0) ? (s_t * (-b_raw)) : 0.0;
                    const double b_next = std::max(0.0, b_raw);
                    cont = buy_cost + discount * interp1d(b_next, b_min, db, n_b, v_next.data());
                } else {
                    for (int32_t q = 0; q < 5; ++q) {
                        const double z = 1.4142135623730951 * kGHNodes[q];
                        const double w = kGHWeights[q] * kInvSqrtPi;
                        const double e_q = std::max(0.0, e_mean + e_sigma * z);
                        const double b_raw = b + alloc_free - (e_q - a);
                        const double buy_cost = (b_raw < 0.0) ? (s_t * (-b_raw)) : 0.0;
                        const double b_next = std::max(0.0, b_raw);
                        cont += w * (buy_cost + discount * interp1d(b_next, b_min, db, n_b, v_next.data()));
                    }
                }
                // Marginal opportunity value of banked permits at price s_t
                const double total = abate_cost + cont;
                if (total < best_cost) {
                    best_cost = total;
                    best_a = a;
                }
            }
            v_curr[i] = best_cost;
            pol_a[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_b) + i] = best_a;
        }
        v_next.swap(v_curr);
    }

    *out_v0 = interp1d(b_init, b_min, db, n_b, v_next.data());

    // Forward deterministic rollout along mean emissions
    double b_cur = b_init;
    for (int32_t t = 0; t < n_periods; ++t) {
        const double a_t = interp1d(b_cur, b_min, db, n_b, &pol_a[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_b)]);
        if (out_abate_path) out_abate_path[t] = a_t;
        if (out_bank_path) out_bank_path[t] = b_cur;
        b_cur = std::max(0.0, b_cur + alloc_free - (e_mean - a_t));
    }
    if (out_policy_a) {
        std::copy(pol_a.begin(), pol_a.end(), out_policy_a);
    }
    return 0;
}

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
) {
    if (n_periods <= 0 || n_types <= 0 || !type_weights || !c_abate || !a_max || !e_baseline || !cap_path) return -1;

    // Hotelling / banking complementarity condition in Mean-Field Equilibrium:
    //   1) Firm optimality: a_{i,t} = clamp(S_t / c_i, 0, a_max_i)
    //   2) Forward mass balance (TNAC banking): B_{t+1} = B_t + Cap_t + MSR_adj(B_t) - (E_base - A_t)
    //   3) Hotelling no-arbitrage with non-negativity banking constraint (B_{t+1} >= 0):
    //        S_t = discount * S_{t+1} whenever B_{t+1} > 0,
    //        S_t >= discount * S_{t+1} if B_{t+1} == 0,
    //        S_T <= penalty (and = penalty if terminal deficit B_T < 0).
    // Solved by forward-backward dual price-excess-demand iteration (Fictitious Play vs Fixed-Point)!
    const double r_inv = 1.0 / std::max(1e-6, discount);
    double agg_base_e = 0.0;
    for (int32_t i = 0; i < n_types; ++i) agg_base_e += type_weights[i] * e_baseline[i];

    std::vector<double> price(static_cast<std::size_t>(n_periods), 0.35 * penalty);
    std::vector<double> tnac(static_cast<std::size_t>(n_periods), 0.0);
    std::vector<double> msr_st(static_cast<std::size_t>(n_periods), 0.0);
    std::vector<double> canc(static_cast<std::size_t>(n_periods), 0.0);
    std::vector<double> agg_a(static_cast<std::size_t>(n_periods), 0.0);
    std::vector<double> target_p(static_cast<std::size_t>(n_periods), 0.0);

    // Precompute aggregate marginal abatement slope & Hotelling sum for Newton-like price scaling
    double inv_c_sum = 0.0;
    for (int32_t i = 0; i < n_types; ++i) inv_c_sum += type_weights[i] / std::max(1e-6, c_abate[i]);
    const double price_sens = 1.0 / std::max(1e-3, inv_c_sum);
    double sum_disc = 0.0;
    double dpow = 1.0;
    for (int32_t t = 0; t < n_periods; ++t) {
        sum_disc += dpow;
        dpow *= discount;
    }

    int32_t it_used = 0;
    for (int32_t it = 0; it < max_iters; ++it) {
        it_used = it + 1;
        // Forward step: compute firm best-response abatement, TNAC banking, and MSR dynamics
        double bank = b0_total;
        double msr_cur = 0.0;
        for (int32_t t = 0; t < n_periods; ++t) {
            double a_tot = 0.0;
            for (int32_t i = 0; i < n_types; ++i) {
                const double a_i = std::clamp(price[t] / c_abate[i], 0.0, a_max[i]);
                a_tot += type_weights[i] * a_i;
            }
            agg_a[t] = a_tot;
            double msr_adj = 0.0;
            double msr_can = 0.0;
            if (msr_enabled) {
                step_msr(bank, msr_cur, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt, msr_cancel_enabled, msr_cancel_cap, msr_adj, msr_can);
            }
            const double eff_cap = std::max(0.0, cap_path[t] + msr_adj);
            bank = bank + eff_cap - (agg_base_e - a_tot);
            tnac[t] = bank;
            msr_st[t] = msr_cur;
            canc[t] = msr_can;
        }

        // Backward Hotelling + compliance scarcity price update:
        // Exact Hotelling-Newton terminal clearing step; fixed-point uses steep Cobweb gain (2.6)
        const double gain = use_fictitious_play ? 1.0 : 2.6;
        double p_next = std::clamp(price[n_periods - 1] - gain * price_sens * (tnac[n_periods - 1] / std::max(1.0, sum_disc)), 0.0, penalty);
        target_p[n_periods - 1] = p_next;

        for (int32_t t = n_periods - 2; t >= 0; --t) {
            // Hotelling rule: discounted next price when banking is positive; scarcity premium if bank hits <= 0
            double p_hot = discount * target_p[t + 1];
            if (tnac[t] < 0.0) {
                p_hot = std::min(penalty, p_hot + 0.45 * price_sens * (-tnac[t]));
            }
            target_p[t] = std::clamp(p_hot, 0.0, penalty);
        }

        // Residual: max price discrepancy + terminal market-clearing complementarity violation
        double res = 0.0;
        for (int32_t t = 0; t < n_periods; ++t) {
            res = std::max(res, std::fabs(target_p[t] - price[t]));
        }
        if (tnac[n_periods - 1] < -1e-3) {
            res = std::max(res, -tnac[n_periods - 1] * 0.25);
        } else if (price[n_periods - 1] > 1e-3 && price[n_periods - 1] < penalty - 1e-3) {
            res = std::max(res, std::fabs(tnac[n_periods - 1]) * price_sens / std::max(1.0, sum_disc));
        }
        if (out_residual_hist) out_residual_hist[it] = res;

        // Damping or Robbins-Monro Fictitious Play step:
        const double alpha = use_fictitious_play ? std::min(damping, 1.8 / std::pow(static_cast<double>(it + 2), 0.55)) : damping;
        for (int32_t t = 0; t < n_periods; ++t) {
            price[t] = std::clamp((1.0 - alpha) * price[t] + alpha * target_p[t], 0.0, penalty * 1.5);
        }

        const bool cleared = (std::fabs(tnac[n_periods - 1]) < 0.05) || (price[n_periods - 1] <= 1e-3) || (price[n_periods - 1] >= penalty - 1e-3);
        if (res < tol && cleared) {
            break;
        }
    }

    // Final forward pass at converged price for consistent output reporting
    double bank = b0_total;
    double msr_cur = 0.0;
    for (int32_t t = 0; t < n_periods; ++t) {
        double a_tot = 0.0;
        for (int32_t i = 0; i < n_types; ++i) {
            const double a_i = std::clamp(price[t] / c_abate[i], 0.0, a_max[i]);
            a_tot += type_weights[i] * a_i;
            if (out_type_abate) out_type_abate[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_types) + i] = a_i;
        }
        double msr_adj = 0.0, msr_can = 0.0;
        if (msr_enabled) {
            step_msr(bank, msr_cur, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt, msr_cancel_enabled, msr_cancel_cap, msr_adj, msr_can);
        }
        bank = bank + std::max(0.0, cap_path[t] + msr_adj) - (agg_base_e - a_tot);
        out_price[t] = price[t];
        out_tnac[t] = bank;
        out_msr_stock[t] = msr_cur;
        out_cancelled[t] = msr_can;
        out_agg_abate[t] = a_tot;
    }
    *out_iters_used = it_used;
    (void)r_inv;
    return 0;
}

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
) {
    if (n_paths <= 0 || n_periods <= 0 || n_types <= 0) return -1;

    // Precompute deterministic baseline equilibrium price path for rational-expectations anchor
    std::vector<double> eq_p(n_periods), eq_tn(n_periods), eq_m(n_periods), eq_c(n_periods), eq_a(n_periods);
    int32_t it_tmp = 0;
    ets_solve_mfg_equilibrium(
        n_periods, n_types, type_weights, c_abate, a_max, e_baseline, cap_path, b0_total,
        penalty, discount, msr_enabled, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt,
        msr_cancel_enabled, msr_cancel_cap, 0.30, 1, 200, 1e-4,
        eq_p.data(), eq_tn.data(), eq_m.data(), eq_c.data(), eq_a.data(), nullptr, nullptr, &it_tmp
    );

    double inv_c_sum = 0.0;
    double agg_base_e = 0.0;
    for (int32_t i = 0; i < n_types; ++i) {
        inv_c_sum += type_weights[i] / std::max(1e-6, c_abate[i]);
        agg_base_e += type_weights[i] * e_baseline[i];
    }
    const double price_sens = 1.0 / std::max(1e-3, inv_c_sum);

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> norm01(0.0, 1.0);

    std::vector<double> all_prices;
    all_prices.reserve(static_cast<std::size_t>(n_paths) * static_cast<std::size_t>(n_periods));
    std::vector<double> p_traj(n_periods, 0.0);
    std::vector<double> tn_traj(n_periods, 0.0);

    double sum_p = 0.0;
    double sum_vol = 0.0;
    double sum_comp = 0.0;
    double sum_cost = 0.0;
    double sum_dom_ab = 0.0;
    double sum_leak = 0.0;

    for (int32_t s = 0; s < n_paths; ++s) {
        double bank = b0_total;
        double msr_cur = 0.0;
        double p_prev = eq_p[0];
        double path_cost = 0.0;
        double path_dom_ab = 0.0;
        double path_leak = 0.0;
        double path_p_sq_diff = 0.0;

        for (int32_t t = 0; t < n_periods; ++t) {
            const int32_t rem_t = n_periods - t;
            double msr_adj = 0.0, msr_can = 0.0;
            if (msr_enabled) {
                step_msr(bank, msr_cur, msr_hi_thresh, msr_lo_thresh, msr_intake_rate, msr_release_amt, msr_cancel_enabled, msr_cancel_cap, msr_adj, msr_can);
            }
            const double eff_cap = std::max(0.0, cap_path[t] + msr_adj);

            // Endogenous spot price formation:
            // Rational firms look ahead across remaining periods rem_t; myopic firms react only to current bank gap!
            double p_t = 0.0;
            if (myopic_mode == 0) {
                // Rational forward-looking adjustment relative to equilibrium TNAC trajectory
                const double bank_gap = eq_tn[t] - bank;
                p_t = std::clamp(eq_p[t] + 0.60 * price_sens * (bank_gap / static_cast<double>(std::max(1, rem_t))), 1.0, penalty);
            } else {
                // Myopic backward-looking rule: reacts strongly to single-period scarcity (creates boom-bust!)
                const double cur_deficit = (agg_base_e - eff_cap) - bank;
                p_t = std::clamp(0.35 * p_prev + 0.65 * (eq_p[0] + 1.15 * price_sens * std::max(-0.4 * agg_base_e, cur_deficit)), 1.0, penalty);
            }

            // Common macro demand shock + idiosyncratic firm shocks
            const double z_macro = norm01(rng);
            double e_real = 0.0;
            double a_tot = 0.0;
            for (int32_t i = 0; i < n_types; ++i) {
                const double z_i = 0.70 * z_macro + 0.7141428 * norm01(rng);
                const double e_i = std::max(0.0, e_baseline[i] + e_sigma[i] * z_i);
                const double a_i = std::clamp(p_t / c_abate[i], 0.0, a_max[i]);
                e_real += type_weights[i] * e_i;
                a_tot += type_weights[i] * a_i;
                path_cost += type_weights[i] * 0.5 * c_abate[i] * a_i * a_i;
            }
            path_dom_ab += a_tot;
            // Carbon leakage: foreign emissions increase proportionally to domestic price burden * (1 - CBAM coverage)
            const double leak_t = leakage_elast * (1.0 - cbam_coverage) * a_tot * (p_t / std::max(1.0, penalty));
            path_leak += leak_t;

            bank = bank + eff_cap - (e_real - a_tot);
            all_prices.push_back(p_t);
            sum_p += p_t;
            if (t > 0) {
                const double dp = p_t - p_prev;
                path_p_sq_diff += dp * dp;
            }
            p_prev = p_t;
            p_traj[t] += p_t;
            tn_traj[t] += bank;
        }
        // Terminal non-compliance penalty if bank < 0
        if (bank < 0.0) {
            path_cost += penalty * (-bank);
        } else {
            sum_comp += 1.0;
        }
        sum_vol += std::sqrt(path_p_sq_diff / static_cast<double>(std::max(1, n_periods - 1)));
        sum_cost += path_cost;
        sum_dom_ab += path_dom_ab;
        sum_leak += path_leak;
    }

    const double inv_p = 1.0 / static_cast<double>(n_paths);
    *out_mean_price = sum_p / static_cast<double>(n_paths * n_periods);
    *out_price_vol = sum_vol * inv_p;
    *out_compliance_rate = sum_comp * inv_p;
    *out_total_abate_cost = sum_cost * inv_p;
    *out_dom_abate = sum_dom_ab * inv_p;
    *out_leakage_rate = (sum_dom_ab > 1e-9) ? (sum_leak / sum_dom_ab) : 0.0;
    *out_net_global_abate = (sum_dom_ab - sum_leak) * inv_p;

    const std::size_t p95_idx = static_cast<std::size_t>(0.95 * static_cast<double>(all_prices.size() - 1));
    std::nth_element(all_prices.begin(), all_prices.begin() + p95_idx, all_prices.end());
    *out_price_p95 = all_prices[p95_idx];

    for (int32_t t = 0; t < n_periods; ++t) {
        if (out_price_traj_mean) out_price_traj_mean[t] = p_traj[t] * inv_p;
        if (out_tnac_traj_mean) out_tnac_traj_mean[t] = tn_traj[t] * inv_p;
    }
    return 0;
}
