"""EU ETS Phase-4 calibrated market scenario and exact social-planner QP ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class ETSMarketConfig:
    n_periods: int = 16
    # 3 firm sectors (scaled to 100 MtCO2/yr normalized economy):
    # [0] Clean Power/Gas (low abatement cost), [1] Mixed Manufacturing, [2] Heavy Coal/Steel/Cement
    type_weights: tuple[float, ...] = (0.35, 0.40, 0.25)
    c_abate: tuple[float, ...] = (1.60, 3.20, 6.00)
    a_max: tuple[float, ...] = (45.0, 38.0, 32.0)
    e_baseline: tuple[float, ...] = (85.0, 105.0, 125.0)  # weighted mean = 103.0 Mt/yr
    e_sigma: tuple[float, ...] = (6.0, 8.0, 10.0)
    cap_start: float = 96.0       # Declining cap (EU ETS LRF ~4.3%/yr)
    cap_lrf: float = 0.043
    b0_total: float = 115.0       # Initial banked surplus TNAC (> MSR upper threshold 83.3)
    penalty: float = 180.0        # Effective non-compliance cost (EUR 100 statutory fine + surrender obligation)
    discount: float = 0.96
    msr_hi_thresh: float = 83.3
    msr_lo_thresh: float = 40.0
    msr_intake_rate: float = 0.24
    msr_release_amt: float = 10.0
    msr_cancel_cap: float = 40.0

    def arrays(self, cap_scale: float = 1.0) -> dict[str, np.ndarray]:
        t = np.arange(self.n_periods, dtype=np.float64)
        cap = np.maximum(20.0, self.cap_start * cap_scale * (1.0 - self.cap_lrf * t))
        return {
            "type_weights": np.asarray(self.type_weights, dtype=np.float64),
            "c_abate": np.asarray(self.c_abate, dtype=np.float64),
            "a_max": np.asarray(self.a_max, dtype=np.float64),
            "e_baseline": np.asarray(self.e_baseline, dtype=np.float64),
            "e_sigma": np.asarray(self.e_sigma, dtype=np.float64),
            "cap_path": cap,
        }


def solve_social_planner_qp(cfg: ETSMarketConfig, cap_scale: float = 1.0) -> dict:
    """Exact discounted social-planner minimum abatement cost QP without MSR (ground truth!).
    By First Welfare Theorem, discounted MFG competitive equilibrium (no MSR) MUST match this!
    """
    arr = cfg.arrays(cap_scale)
    tw, ca, am, eb, cap = arr["type_weights"], arr["c_abate"], arr["a_max"], arr["e_baseline"], arr["cap_path"]
    T, M = cfg.n_periods, tw.size
    agg_e = float(np.dot(tw, eb))
    disc = cfg.discount ** np.arange(T, dtype=np.float64)

    # Decision variables: abatement a_{t,i} in [0, a_max_i], flattened (T*M)
    def obj(x: np.ndarray) -> float:
        a = x.reshape(T, M)
        per_t = np.sum(tw[None, :] * 0.5 * ca[None, :] * (a ** 2), axis=1)
        return float(np.dot(disc, per_t))

    def grad(x: np.ndarray) -> np.ndarray:
        a = x.reshape(T, M)
        g = disc[:, None] * tw[None, :] * ca[None, :] * a
        return g.ravel()

    # Cumulative banking non-negativity with exact linear Jacobian:
    # b0 + sum_{s<=t} (cap_s - (agg_e - sum_i w_i a_{s,i})) >= 0
    cons = []
    for t in range(T):
        cum_cap = cfg.b0_total + float(np.sum(cap[: t + 1])) - (t + 1) * agg_e
        j_vec = np.zeros(T * M, dtype=np.float64)
        for s in range(t + 1):
            j_vec[s * M : (s + 1) * M] = tw

        def _c(x, jv=j_vec, cc=cum_cap):
            return cc + float(np.dot(jv, x))

        def _cj(x, jv=j_vec):
            return jv

        cons.append({"type": "ineq", "fun": _c, "jac": _cj})

    bounds = [(0.0, float(am[i])) for _ in range(T) for i in range(M)]
    x0 = np.full(T * M, 15.0)
    res = minimize(obj, x0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-8, "maxiter": 400})
    a_opt = res.x.reshape(T, M)
    # Shadow price S_t = c_i * a_{t,i} for interior sectors (>= c_j * a_max_j for capacity-bound sectors)
    p_shadow = np.max(a_opt * ca[None, :], axis=1)
    return {"total_disc_cost": float(res.fun), "type_abate": a_opt, "shadow_price": p_shadow, "success": bool(res.success)}
