# carbon-ets-mfg-equilibrium

[![CI](https://github.com/nguyenviettruongtoan/carbon-ets-mfg-equilibrium/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenviettruongtoan/carbon-ets-mfg-equilibrium/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/Core-C%2B%2B17-00599C?logo=cplusplus)
![PyTorch](https://img.shields.io/badge/Neural_Control-PyTorch-EE4C2C?logo=pytorch)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Mean-Field Game (MFG) Equilibrium, EU ETS Market Stability Reserve (MSR) Dynamics, Stochastic HJB Firm Control, and CBAM Carbon Leakage Engine** — built with a zero-dependency native **C++17** numerical core (up to **575.2×** speedup over pure Python), exact First Welfare Theorem QP verification, and an end-to-end differentiable **PyTorch** abatement controller.

---

## Key Verified Results (12 Seeds × 6,000 Paths = 72,000 Trajectories / Regime)

| Experiment | Headline Verified Metric |
|---|---|
| **1. First Welfare Theorem (MFG vs. Social Planner QP)** | Decentralized MFG matches exact QP (`14,628.19`) to **0.0002%** (`-0.000187%`) |
| **2. EU ETS MSR 24% + Invalidation** | Cancels **107.66 MtCO2**, lifts Year-0 price **+50.4%** (**EUR 65.81 → 98.95**), raises abatement **+20.6%**, but increases volatility (**5.77 → 6.51 EUR/yr**) |
| **3. Rational MFG vs. Myopic Firms** | Myopic firms suffer **3.79×** higher price volatility (**21.82 vs 5.76 EUR/yr**) & **+87.9%** higher compliance cost |
| **4. Unilateral Cap Tightening Backfire (Negative Result) & CBAM** | `-30%` cap with `0%` CBAM doubles cost (**+104.5%**) yet **cuts net global abatement -6.5%** (`338.90 → 316.99 Mt`) via `46.69%` leakage; `80%` CBAM restores **539.11 Mt** (**+70.1%**) |
| **5. PyTorch Neural Control vs. Exact C++17 HJB DP** | Neural controller matches 5-pt Gauss–Hermite HJB DP within **-0.22% to -0.004%** across $\sigma \in \{2, 6, 12\}$ (vs **+275%–583%** static FOC gap) |
| **6. Native C++17 Computational Speedup** | **575.2×** on Firm HJB DP (`3.39 ms` vs `1,948.2 ms`), **255.0×** on 10k-path Stochastic ETS (`40.1 ms` vs `10.2 s`), **206.5×** on MFG+MSR |

---

## Visual Gallery

| MFG Convergence & Hotelling Paths | EU ETS MSR Tightening & Volatility |
|---|---|
| ![MFG Convergence](reports/figures/fig1_mfg_convergence.png) | ![MSR Green Paradox](reports/figures/fig2_msr_green_paradox.png) |

| Rational MFG vs. Myopic Firms | Carbon Leakage & CBAM Rescue |
|---|---|
| ![Rational vs Myopic](reports/figures/fig3_rational_vs_myopic.png) | ![CBAM Leakage](reports/figures/fig4_cbam_leakage.png) |

| PyTorch Neural Policy vs. HJB DP | Native C++17 Systems Scaling |
|---|---|
| ![Neural vs HJB](reports/figures/fig5_neural_vs_hjb.png) | ![C++17 Scaling](reports/figures/fig6_cpp_scaling.png) |

---

## Repository Structure

```text
carbon-ets-mfg-equilibrium/
├── src/
│   ├── cpp/                        # Native C++17 core (HJB DP, MFG+MSR equilibrium, Monte Carlo)
│   │   ├── core.h
│   │   └── core.cpp
│   └── ets/                        # Python API, ctypes bindings, reference mirror, PyTorch controller
│       ├── build_cpp.py            # Cross-platform g++ (Linux/macOS) & MSVC (Windows) builder
│       ├── backend.py              # Native C++17 loader with transparent fallback
│       ├── _ref.py                 # Exact pure-Python mirror for parity & speedup benchmarks
│       ├── market.py               # EU ETS Phase-4 calibration & exact Social Planner QP
│       ├── neural_policy.py        # Differentiable PyTorch abatement controller
│       └── stats.py                # Student-t 95% confidence intervals
├── experiments/
│   ├── run_all.py                  # 5-experiment multi-seed suite (--quick / full)
│   ├── render_artifacts.py         # 6 publication-grade PNG figures + Plotly dashboard (22.8 KB)
│   └── make_report_docx.py         # Automated Vietnamese executive Word report generator
├── tests/                          # First Welfare Theorem, MSR, CBAM, C++/Python parity, PyTorch & artifacts
├── reports/                        # Verified CSV/JSON outputs & reports/figures/*.png
├── dashboard/index.html            # Interactive Plotly CDN dashboard (22.8 KB)
├── PAPER.md                        # Full technical paper with formulas, results & limitations
├── Dockerfile                      # Reproducible containerized build & test image
└── .github/workflows/ci.yml        # Automated C++17 build, pytest & quick-experiment CI
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Build native C++17 shared library (.so on Linux/macOS, .dll on Windows)
python src/ets/build_cpp.py

# 3. Run full test suite (First Welfare Theorem, MSR, CBAM, C++/Python parity, PyTorch)
PYTHONPATH=src pytest -v

# 4. Run full 5-experiment suite & render 6 figures + interactive Plotly dashboard
PYTHONPATH=src python -m experiments.run_all
PYTHONPATH=src python -m experiments.render_artifacts
```

Open [`dashboard/index.html`](dashboard/index.html) in any browser to explore interactive MSR trajectories, volatility stress tests, CBAM leakage curves, and C++17 scaling benchmarks, or read the full scientific report in [`PAPER.md`](PAPER.md).

---

## Author & License

- **Author:** Nguyễn Viết Trường Toàn — Data Science Engineer @ HUIT ([`@nguyenviettruongtoan`](https://github.com/nguyenviettruongtoan))
- **License:** MIT License (see [`LICENSE`](LICENSE))
