"""PyTorch amortized neural abatement controller benchmarked against exact C++17 HJB DP."""

from __future__ import annotations

import numpy as np


def train_neural_abatement_policy(
    n_periods: int,
    b_init: float,
    c_abate: float,
    a_max: float,
    e_mean: float,
    e_sigma: float,
    alloc_free: float,
    penalty: float,
    discount: float,
    price_path: np.ndarray,
    epochs: int = 160,
    batch_size: int = 256,
    lr: float = 1.5e-2,
    seed: int = 0,
) -> dict:
    """Train a differentiable PyTorch neural policy (t/T, b_t/scale, S_t/100) -> a_t in [0, a_max]
    by direct stochastic backpropagation through the multi-period banking & compliance dynamics.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(3, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    p_t_vec = torch.tensor(price_path, dtype=torch.float32)

    def rollout_cost(z_noise: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = z_noise.shape[0]
        b = torch.full((B,), float(b_init), dtype=torch.float32)
        tot_cost = torch.zeros(B, dtype=torch.float32)
        abates = []
        disc = 1.0
        for t in range(n_periods):
            s_t = p_t_vec[t]
            inp = torch.stack([
                torch.full((B,), float(t) / max(1, n_periods - 1)),
                b / 50.0,
                torch.full((B,), float(s_t) / 100.0),
            ], dim=-1)
            a_t = float(a_max) * torch.sigmoid(model(inp).squeeze(-1))
            abates.append(a_t)
            e_t = torch.clamp(float(e_mean) + float(e_sigma) * z_noise[:, t], min=0.0)
            b_raw = b + float(alloc_free) - (e_t - a_t)
            buy_cost = s_t * torch.relu(-b_raw)
            b = torch.relu(b_raw)
            tot_cost = tot_cost + disc * (0.5 * float(c_abate) * a_t * a_t + buy_cost)
            disc *= float(discount)
        return tot_cost.mean(), torch.stack(abates, dim=1)

    loss_hist = []
    for _ in range(epochs):
        opt.zero_grad()
        z = torch.randn(batch_size, n_periods)
        loss, _ = rollout_cost(z)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        loss_hist.append(float(loss.item()))

    model.eval()
    with torch.no_grad():
        torch.manual_seed(999 + seed)
        z_eval = torch.randn(4000, n_periods)
        eval_cost, ab_eval = rollout_cost(z_eval)
        mean_a = ab_eval.mean(dim=0).numpy().astype(np.float64)

    return {
        "eval_cost": float(eval_cost.item()),
        "mean_abate_path": mean_a,
        "final_train_loss": loss_hist[-1],
    }
