# Mean-Field Game Equilibrium, EU ETS Market Stability Reserve Dynamics, and Carbon Border Adjustment Under Stochastic Emissions

**Author:** Nguyễn Viết Trường Toàn (Data Science Engineer @ HUIT)  
**Repository:** `nguyenviettruongtoan/carbon-ets-mfg-equilibrium`

---

## Abstract

Cap-and-trade emissions trading systems (ETS) couple heterogeneous industrial firms through an endogenous allowance price governed by intertemporal banking, Hotelling no-arbitrage, and nonlinear regulatory feedback rules such as the European Union's Market Stability Reserve (MSR). This paper presents a high-performance native C++17 and PyTorch research engine for solving multi-sector discrete-time **Mean-Field Game (MFG)** equilibria, stochastic **Hamilton–Jacobi–Bellman (HJB)** firm abatement policies, and **Carbon Border Adjustment Mechanism (CBAM)** leakage dynamics across 72,000 Monte Carlo paths per policy regime.

We establish five verifiable empirical findings:
1. **First Welfare Theorem Verification:** Without MSR distortion, our Hotelling-Newton MFG equilibrium matches the exact centralized Social Planner Quadratic Program (`14,628.19` discounted abatement cost) to within **0.0002%** (`-0.000187%`). Notably, exact Jacobian preconditioning eliminates classical Cobweb divergence even under undamped fixed-point sweeps (`16` iterations vs `117` for harmonic Fictitious Play).
2. **EU ETS MSR Cancellation & Volatility Trade-Off:** Enabling the EU ETS MSR (24% intake + invalidation) cancels **107.66 MtCO2** of surplus allowances, immediately lifting Year-0 spot prices by **+50.4%** (**EUR 65.81 → 98.95/tCO2**) and expanding cumulative abatement by **+20.6%** (**476.50 → 574.67 MtCO2**), at the cost of higher annual price volatility (**5.77 → 6.51 EUR/yr**, **6.76 EUR/yr** at 36% intake) and P95 price spikes reaching **EUR 168.54/tCO2**.
3. **Rational-Expectations MFG vs. Myopic Firms:** Myopic backward-looking firms exhibit **3.79×** higher annual price volatility (**21.82 vs. 5.76 EUR/yr**) and **+87.9%** higher compliance costs (**40,816 vs. 21,726**) under baseline shock volatility. Critically, MSR stabilizes myopic markets across all volatility regimes, whereas for rational firms MSR *amplifies* volatility at low-to-moderate shocks and only stabilizes at extreme volatility (`2.2×`: **8.73 → 8.04 EUR/yr**).
4. **Unilateral Cap Tightening Backfire (Negative Result) & CBAM Rescue:** Without border adjustments (`0%` CBAM), cutting the domestic cap by **-30%** increases total compliance cost by **+104.5%** (**34,567 → 70,701**) while **reducing net global abatement by -6.5%** (**338.90 → 316.99 MtCO2**) as carbon leakage climbs from **41.03%** to **46.69%**. Introducing **80% CBAM coverage** cuts leakage to **9.34%** and raises net global abatement to **539.11 MtCO2** (**+70.1%**).
5. **Amortized PyTorch Neural Control & Native C++17 Scaling:** A differentiable PyTorch abatement controller matches exact 5-point Gauss–Hermite C++17 HJB DP within **-0.22% to -0.004%** across $\sigma \in \{2, 6, 12\}$ (crushing static FOC by **275%–583%**), while the native C++17 core delivers up to **575.2×** speedup over pure Python (`3.39 ms` vs `1,948.18 ms`).

---

## 1. Mathematical Formulation

### 1.1 Multi-Sector Firm HJB Control & Mean-Field Coupling
Consider $M = 3$ industrial sectors (Clean Power/Gas, Mixed Manufacturing, Heavy Coal/Steel/Cement) with population weights $w_i$ ($\sum_i w_i = 1$), quadratic marginal abatement costs $\frac{1}{2} c_i a_{i,t}^2$, abatement capacity bounds $a_{i,t} \in [0, a_i^{\max}]$, and baseline stochastic emissions $E_{i,t} = \max(0, \bar{e}_i + \sigma_i Z_{i,t})$ over $T = 16$ annual compliance periods with discount factor $\delta = 0.96$ and effective non-compliance cost $P_{\text{pen}} = 180\text{ EUR/tCO2}$ (EU ETS Directive Art. 16(3) EUR 100 statutory fine plus surrender obligation).

Given an allowance price trajectory $\{S_t\}_{t=0}^{T-1}$, each firm's banking-constrained Bellman equation is:
$$V_t(b) = \min_{a \in [0, a^{\max}]} \left\{ \frac{1}{2} c a^2 + \mathbb{E}\!\left[ S_t (E_t - a - b - \phi_t)_+ + \delta V_{t+1}\!\left((b + \phi_t - E_t + a)_+\right) \right] \right\},$$
with terminal condition $V_T(b) = P_{\text{pen}}(-b)_+$, integrated via exact 5-point Gauss–Hermite quadrature.

In Mean-Field Game (MFG) competitive equilibrium, aggregate firm abatement $A_t = \sum_{i=1}^M w_i \operatorname{clip}(S_t / c_i, 0, a_i^{\max})$ couples with the Total Number of Allowances in Circulation (TNAC) $B_t$ and the EU ETS Market Stability Reserve (MSR) stock $R_t$:
$$B_{t+1} = B_t + \max(0, \text{Cap}_t + \Delta_{\text{MSR}}(B_t, R_t)) - (\bar{E} - A_t),$$
where $\Delta_{\text{MSR}}$ withdraws $\tau_{\text{in}} B_t$ when $B_t > \bar{B}_{\text{hi}} = 83.3$, releases $\min(\Delta_{\text{rel}}, R_t)$ when $B_t < \bar{B}_{\text{lo}} = 40.0$, and permanently invalidates $(R_t - R_{\text{cap}})_+$ when cancellation is enabled.

No-arbitrage intertemporal banking yields the Hotelling complementarity condition:
$$S_t = \delta S_{t+1} \quad \text{whenever } B_{t+1} > 0, \qquad S_t \ge \delta S_{t+1} \text{ if } B_{t+1} = 0, \qquad S_{T-1} \in [0, P_{\text{pen}}].$$

### 1.2 Exact First Welfare Theorem Ground Truth
Without MSR feedback ($\Delta_{\text{MSR}} \equiv 0$), the decentralized MFG competitive equilibrium must coincide with the centralized Social Planner Quadratic Program:
$$\min_{\{a_{t,i} \in [0, a_i^{\max}]\}} \sum_{t=0}^{T-1} \delta^t \sum_{i=1}^M \frac{1}{2} w_i c_i a_{t,i}^2 \quad \text{s.t.} \quad B_0 + \sum_{s=0}^t \left(\text{Cap}_s - \bar{E} + \sum_{i=1}^M w_i a_{s,i}\right) \ge 0 \;\;\forall t.$$
We solve this QP analytically via SLSQP with exact linear constraint Jacobians and verify exact numerical parity against our C++17 MFG solver.

### 1.3 Carbon Leakage and CBAM
In stochastic multi-path simulation (common macro shock $\rho = 0.70$ plus idiosyncratic sector shocks), unilateral carbon pricing induces foreign emissions leakage proportional to domestic price intensity and uncovered trade exposure:
$$L_t = \eta_{\text{leak}} (1 - \kappa_{\text{CBAM}}) A_t \frac{S_t}{P_{\text{pen}}}, \qquad A_{\text{net}}^{\text{global}} = \sum_{t=0}^{T-1} (A_t - L_t),$$
where $\kappa_{\text{CBAM}} \in [0, 1]$ denotes Carbon Border Adjustment Mechanism coverage.

---

## 2. System Architecture & Verification

- **Native C++17 Core (`src/cpp/core.h`, `src/cpp/core.cpp`):** Exported `extern "C"` kernels for `ets_solve_firm_dp` (5-point Gauss–Hermite HJB DP), `ets_solve_mfg_equilibrium` (Hotelling-Newton forward-backward MFG + nonlinear MSR), and `ets_simulate_stochastic_ets` (Mersenne Twister 64-bit multi-path correlated Monte Carlo).
- **Pure-Python Reference Parity (`src/ets/_ref.py`):** Exact algorithmic mirror verified in `tests/test_cpp_parity.py` to $< 10^{-8}$ numerical tolerance across HJB value functions, optimal abatement schedules, and MFG/MSR price trajectories.
- **Differentiable PyTorch Neural Controller (`src/ets/neural_policy.py`):** Amortized 3-layer MLP $\pi_\theta(t/T, b/b_{\max}, S_t/P_{\text{pen}})$ trained end-to-end by backpropagation through stochastic 16-period banking dynamics (`256` epochs, `512` paths/batch).

---

## 3. Empirical Results (12 Seeds × 6,000 Paths = 72,000 Trajectories / Regime)

All experiments were executed end-to-end using the compiled native C++17 backend (`71.0 s` total wall-clock runtime) with Student-$t$ 95% confidence intervals across independent random seeds.

### 3.1 Experiment 1: First Welfare Theorem & MFG Fixed-Point Ablation
Social Planner QP ground-truth discounted abatement cost: **`14,628.19`**.

| MFG Iterative Solver | Iterations to $10^{-4}$ | Final Residual | FWT Cost Gap vs QP (%) |
|---|---:|---:|---:|
| Undamped Fixed-Point ($\omega = 1.0$) | 16 | $6.94 \times 10^{-5}$ | $-0.000018\%$ |
| Aggressive Fixed-Point ($\omega = 0.75$) | 16 | $7.42 \times 10^{-5}$ | $-0.000015\%$ |
| Damped Picard ($\omega = 0.25$) | 52 | $8.20 \times 10^{-5}$ | $-0.000049\%$ |
| Fictitious Play ($1/(k+3)$) | 117 | $9.65 \times 10^{-5}$ | $-0.000187\%$ |

**Key Observation (Honest Algorithmic Finding):** Every variant matches the exact Social Planner QP to within `0.0002%`. Furthermore, once the terminal price update is preconditioned by the exact Hotelling-discounted aggregate abatement sensitivity $\sum_t \delta^{T-1-t} \sum_i w_i / c_i$, undamped fixed-point sweeps converge monotonically in `16` iterations rather than suffering Cobweb oscillation, whereas Robbins–Monro Fictitious Play requires `117` iterations due to step decay.

![MFG Convergence and Hotelling Price Paths](reports/figures/fig1_mfg_convergence.png)

### 3.2 Experiment 2: EU ETS MSR Tightening, Invalidation, and Price Volatility

| Scenario | Year-0 Spot (EUR) | Cancelled (MtCO2) | Stochastic Mean Price (EUR ±95% CI) | Annual Vol (EUR/yr) | P95 Spike (EUR) | Total Cost | Dom. Abate (Mt) |
|---|---:|---:|---:|---:|---:|---:|---:|
| No MSR | 65.81 | 0.00 | 85.29 ± 0.03 | 5.77 | 106.98 | 21,720.68 | 476.50 |
| MSR 12% (no cancel) | 97.58 | 0.00 | 131.12 ± 0.02 | 6.09 | 165.23 | 33,044.70 | 572.61 |
| MSR 12% + Cancel | 97.58 | 92.22 | 131.12 ± 0.02 | 6.09 | 165.24 | 33,109.39 | 572.61 |
| EU ETS MSR 24% + Cancel | 98.95 | 107.66 | 133.22 ± 0.02 | 6.51 | 168.54 | 34,567.67 | 574.67 |
| Aggressive MSR 36% + Cancel | 99.52 | 99.43 | 135.03 ± 0.02 | 6.76 | 170.03 | 35,383.79 | 576.00 |

Activating EU ETS 24% MSR + cancellation permanently invalidates **107.66 MtCO2** and drives an immediate **+50.4%** front-loaded price jump (**EUR 65.81 → 98.95/tCO2**), pulling forward **+98.17 MtCO2** of abatement. However, pushing intake to 36% yields diminishing abatement gains (**+1.33 MtCO2** over 24% MSR) while worsening annual volatility to **6.76 EUR/yr** and P95 price spikes to **EUR 170.03/tCO2**.

![MSR Tightening and Volatility Trade-Off](reports/figures/fig2_msr_green_paradox.png)

### 3.3 Experiment 3: Rational-Expectations MFG vs. Myopic Firms Across Volatility Stress

| Vol Scale | Rational (No MSR) Vol / Cost | Rational (EU MSR 24%) Vol / Cost | Myopic (No MSR) Vol / Cost | Myopic (EU MSR 24%) Vol / Cost |
|---:|---:|---:|---:|---:|
| 0.5× | 4.82 / 21,456 ± 15 | 5.96 / 33,968 ± 16 | 20.87 / 40,711 ± 16 | 18.31 / 37,452 ± 16 |
| 1.0× | 5.76 / 21,726 ± 29 | 6.51 / 34,574 ± 29 | 21.82 / 40,816 ± 32 | 19.36 / 37,342 ± 33 |
| 1.5× | 7.04 / 22,189 ± 41 | 7.13 / 35,349 ± 39 | 23.19 / 40,968 ± 49 | 20.91 / 37,337 ± 49 |
| 2.2× | 8.73 / 23,011 ± 57 | 8.04 / 36,557 ± 52 | 25.69 / 41,296 ± 71 | 24.05 / 37,724 ± 71 |

Myopic backward-looking behavior creates severe boom-bust cycles (**3.79×** higher price volatility and **+87.9%** higher compliance cost at `1.0×` volatility). A subtle regime-dependent interaction emerges: MSR *reduces* volatility for myopic markets at all shock levels (`21.82 → 19.36 EUR/yr`), yet *increases* volatility for rational MFG firms below `1.5×` volatility due to threshold-kink feedback, only stabilizing rational prices under extreme `2.2×` shocks (`8.73 → 8.04 EUR/yr`).

![Rational MFG vs Myopic Firms](reports/figures/fig3_rational_vs_myopic.png)

### 3.4 Experiment 4: Unilateral Cap Tightening Leakage Backfire (Negative Result) & CBAM

| Cap Regime | CBAM Coverage | Mean Price (EUR) | Leakage Rate (%) | Dom. Abate (Mt) | Net Global Abate (Mt ±95% CI) | Total Cost |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Cap (1.00) | 0% | 133.22 | 41.03 ± 0.01 | 574.67 | 338.90 ± 0.03 | 34,567 |
| Baseline Cap (1.00) | 80% | 133.22 | 8.21 ± 0.00 | 574.67 | 527.52 ± 0.01 | 34,567 |
| Tight Cap (-15%) | 0% | 142.58 | 43.82 ± 0.01 | 585.89 | 329.16 ± 0.04 | 48,679 |
| Tight Cap (-15%) | 80% | 142.58 | 8.76 ± 0.00 | 585.89 | 534.54 ± 0.02 | 48,679 |
| **Aggressive Cap (-30%)** | **0%** | **152.08** | **46.69 ± 0.01** | **594.64** | **316.99 ± 0.05** | **70,701** |
| Aggressive Cap (-30%) | 80% | 152.08 | 9.34 ± 0.00 | 594.64 | 539.11 ± 0.03 | 70,701 |
| Aggressive Cap (-30%) | 100% | 152.08 | 0.00 ± 0.00 | 594.64 | 594.64 ± 0.05 | 70,701 |

**Key Negative Result:** Unilateral aggressive cap tightening (`-30%`) **without CBAM** is strictly counterproductive globally: domestic compliance cost doubles (**+104.5%**, `34,567 → 70,701`) while net global emissions reduction *declines* by **-6.5%** (`338.90 → 316.99 MtCO2`) because surging carbon prices accelerate foreign leakage to **46.69%**. Pairing cap tightening with **80% CBAM** resolves this backfire, boosting net global abatement to **539.11 MtCO2** (**+70.1%**).

![Carbon Leakage and CBAM](reports/figures/fig4_cbam_leakage.png)

### 3.5 Experiment 5: PyTorch Differentiable Neural Abatement vs. Exact HJB DP & C++17 Scaling

| Emissions Shock $\sigma$ | Exact C++17 HJB DP Cost | PyTorch Neural Cost (±95% CI) | Neural Gap vs DP (%) | Static FOC Cost | Static FOC Gap (%) |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 781.67 | 779.98 ± 4.51 | -0.22% | 5,341.22 | +583.31% |
| 6.0 | 995.53 | 995.49 ± 7.80 | -0.004% | 5,341.26 | +436.52% |
| 12.0 | 1,431.69 | 1,430.54 ± 11.55 | -0.08% | 5,369.65 | +275.06% |

The amortized neural controller tracks exact 5-point Gauss–Hermite HJB DP within `< 0.25%` across all volatility levels (slightly below DP by `0.004%–0.22%` because the MLP outputs continuous abatement rather than a 33-point discrete grid), while static FOC myopic rules suffer **+275% to +583%** excess compliance costs by ignoring banking dynamics.

| Computational Kernel | Problem Size | Pure Python (ms) | Native C++17 (ms) | Speedup |
|---|---:|---:|---:|---:|
| Firm HJB DP (5-pt GH) | $N_b = 61$ | 726.67 | 1.45 | **501.4×** |
| Firm HJB DP (5-pt GH) | $N_b = 161$ | 1,948.18 | 3.39 | **575.2×** |
| MFG Equilibrium + MSR | 250 sweeps | 78.79 | 0.38 | **206.5×** |
| Stochastic ETS Simulation | 2,000 paths | 1,902.67 | 6.92 | **275.0×** |
| Stochastic ETS Simulation | 10,000 paths | 10,218.64 | 40.07 | **255.0×** |

![Neural Policy vs HJB DP](reports/figures/fig5_neural_vs_hjb.png)
![Native C++17 Scaling](reports/figures/fig6_cpp_scaling.png)

---

## 4. Limitations & Future Work

1. **Deterministic Rational Anchor in Stochastic Rollout:** The stochastic multi-path market clearing rule anchors rational expectations around the deterministic MFG equilibrium trajectory plus a remaining-horizon scarcity adjustment; full stochastic Master Equation / Common-Noise FBSDE solving could capture second-order precautionary banking premiums.
2. **Reduced-Form Carbon Leakage Elasticity:** Foreign leakage is modeled via a price-intensity elasticity rather than a two-region general-equilibrium trade matrix with foreign retaliatory tariffs.
3. **Static Sector Cost Curves:** Technological learning-by-doing and irreversible green capital investment (CCS, green hydrogen) are abstracted into period-by-period convex abatement curves and represent natural extensions via 2D state-space HJB DP.
