"""Tests for PyTorch neural abatement policy and committed artifact integrity."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ets import backend
from ets.neural_policy import train_neural_abatement_policy

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_torch_neural_policy_approaches_exact_hjb_dp():
    pytest.importorskip("torch")
    p = np.linspace(38.0, 62.0, 10)
    dp = backend.solve_firm_dp(10, 61, -10.0, 90.0, 12.0, 2.5, 35.0, 40.0, 5.0, 32.0, 100.0, 0.96, p, n_quad=5)
    nn = train_neural_abatement_policy(10, 12.0, 2.5, 35.0, 40.0, 5.0, 32.0, 100.0, 0.96, p, epochs=100, seed=1)
    # Neural policy should achieve within 8% of exact HJB DP cost
    assert nn["eval_cost"] < dp["v0"] * 1.08
    assert nn["eval_cost"] > dp["v0"] * 0.92


@pytest.mark.skipif(not (REPORTS / "summary.json").exists(), reason="Full artifacts not generated yet")
def test_reports_figures_and_dashboard():
    meta = json.loads((REPORTS / "summary.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "full"
    for name in [
        "mfg_convergence.csv",
        "msr_green_paradox.csv",
        "rational_vs_myopic.csv",
        "cbam_leakage.csv",
        "neural_vs_hjb_dp.csv",
        "cpp_benchmark.csv",
    ]:
        p = REPORTS / name
        assert p.exists(), f"Missing {p}"
        assert len(pd.read_csv(p)) > 0
    figs = sorted((REPORTS / "figures").glob("*.png"))
    assert len(figs) >= 6
    dash = ROOT / "dashboard" / "index.html"
    assert dash.exists() and dash.stat().st_size < 300_000 and "cdn.plot.ly" in dash.read_text(encoding="utf-8")
