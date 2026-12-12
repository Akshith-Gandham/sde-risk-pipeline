import numpy as np
import torch
from scipy.integrate import solve_ivp


class GridDrift:
    def __init__(self, grid, values):
        self.grid = torch.as_tensor(grid, dtype=torch.float32)
        self.values = torch.as_tensor(values, dtype=torch.float32)

    def __call__(self, z):
        z = z.detach().squeeze(-1).clamp(self.grid[0], self.grid[-1])
        idx = torch.searchsorted(self.grid, z).clamp(1, len(self.grid) - 1)
        z0, z1 = self.grid[idx - 1], self.grid[idx]
        w = ((z - z0) / (z1 - z0)).unsqueeze(-1)
        return self.values[idx - 1] * (1 - w) + self.values[idx] * w


def zero_drift(z):
    return torch.zeros(z.shape[0], 3)


class LiquidationProblem:
    dim = 5
    n_ctrl = 2

    def __init__(self, cov3, drift_fn, eta=2.0, alpha=0.6, gamma=0.0, lam=0.1, psi=10.0, horizon=5.0,
                 lo=(-8, -8, -3, 0, 0), hi=(8, 8, 3, 1.2, 1.2), eps=1e-4):
        self.cov3 = np.asarray(cov3, dtype=float)
        cov = np.zeros((5, 5))
        cov[:3, :3] = self.cov3
        self.cov = torch.as_tensor(cov, dtype=torch.float32)
        self.C = torch.as_tensor(self.cov3[:2, :2], dtype=torch.float32)
        self.drift_fn = drift_fn
        self.eta, self.alpha, self.gamma, self.lam, self.psi, self.T, self.eps = eta, alpha, gamma, lam, psi, horizon, eps
        self.lo = torch.as_tensor(lo, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, dtype=torch.float32)
        self.scale = (self.hi - self.lo) / 2 + 1e-6
        self.scale[3:] = 1.0

    def f(self, t, x, u):
        mu = self.drift_fn(x[:, 2:3])
        return torch.cat([mu[:, 0:1] - self.gamma * u[:, 0:1], mu[:, 1:2] - self.gamma * u[:, 1:2],
                          mu[:, 2:3], -u], dim=1)

    def sigma(self, t, x, u):
        return self.cov.expand(x.shape[0], 5, 5)

    def impact(self, u):
        return self.eta * ((u**2 + self.eps) ** ((1 + self.alpha) / 2)).sum(-1)

    def running_cost(self, t, x, u):
        r, q = x[:, :2], x[:, 3:5]
        return -(u * r).sum(-1) + self.impact(u) + self.lam * ((q @ self.C) * q).sum(-1)

    def terminal_cost(self, x):
        r, q = x[:, :2], x[:, 3:5]
        return -(q * r).sum(-1) + self.psi * (q**2).sum(-1)

    def sample_x(self, n):
        return self.lo + (self.hi - self.lo) * torch.rand(n, 5)

    def sample(self, n):
        return torch.rand(n, 1) * self.T, self.sample_x(n)

    def sample_terminal(self, n):
        return torch.full((n, 1), self.T), self.sample_x(n)

    def riccati_control(self, t, x):
        d = 2
        C = self.C.numpy().astype(float)

        def rhs(tau, y):
            P = y.reshape(d, d)
            return (self.lam * C - P @ P / self.eta).ravel()

        sol = solve_ivp(rhs, [0.0, self.T], (self.psi * np.eye(d)).ravel(), dense_output=True, rtol=1e-10, atol=1e-12)
        tau = (self.T - t.detach().numpy().ravel())
        P = sol.sol(tau).T.reshape(-1, d, d)
        q = x[:, 3:5].detach().numpy()
        u = np.einsum("nij,nj->ni", P, q) / self.eta
        return torch.as_tensor(u, dtype=torch.float32)


class LiqValue(torch.nn.Module):
    def __init__(self, scale, width=64, depth=3):
        super().__init__()
        from .gpi_pinn import mlp
        self.net = mlp(4, 1, width, depth)
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, t, x):
        inp = torch.cat([t, x[:, 2:3] / self.scale[2], x[:, 3:5]], dim=-1)
        return -(x[:, 3:5] * x[:, 0:2]).sum(-1, keepdim=True) + self.net(inp)


class LiqPolicy(torch.nn.Module):
    def __init__(self, scale, width=64, depth=3):
        super().__init__()
        from .gpi_pinn import mlp
        self.net = mlp(4, 2, width, depth)
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, t, x):
        inp = torch.cat([t, x[:, 2:3] / self.scale[2], x[:, 3:5]], dim=-1)
        return self.net(inp)
