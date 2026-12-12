import numpy as np
import torch

from .lq import LQProblem


class LearnedDriftLQ(LQProblem):
    def __init__(self, drift_model, A, B, Q, R, QT, sig, horizon):
        self.drift_model = drift_model
        super().__init__(A, B, Q, R, QT, sig, horizon)

    def f(self, t, x, u):
        return self.drift_model(x) + u @ self._tB.T


def rollout_cost(policy, drift, B, Q, R, QT, sig, horizon, steps, x0, dw):
    dt = horizon / steps
    Bt, Qt, Rt, QTt = (torch.as_tensor(m, dtype=torch.float32) for m in (B, Q, R, QT))
    x = x0
    cost = torch.zeros(x.shape[0])
    for k in range(steps):
        t = torch.full((x.shape[0], 1), k * dt)
        u = policy(t, x)
        cost = cost + (((x @ Qt) * x).sum(-1) + ((u @ Rt) * u).sum(-1)) * dt
        x = x + (drift(x) + u @ Bt.T) * dt + sig * dw[k]
    return cost + ((x @ QTt) * x).sum(-1)


@torch.no_grad()
def simulate_cost(policy, drift_true, B, Q, R, QT, sig, horizon, steps, x0, dw):
    return rollout_cost(policy, drift_true, B, Q, R, QT, sig, horizon, steps, x0, dw).numpy()


def make_dw(n, dim, steps, horizon, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(steps, n, dim, generator=g) * (horizon / steps) ** 0.5
