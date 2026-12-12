import os

import numpy as np
import pandas as pd
import torch

from sdepipe.control.liquidation import LiqPolicy, LiquidationProblem, zero_drift

GAMMA, LAM, PSI, T, EPS = 0.1, 0.1, 10.0, 5.0, 1e-4
STEPS = 20


def load_windows(test_from="2023-01-01", data="data"):
    d = torch.load(f"{data}/drift.pt", weights_only=False)
    px = pd.read_csv(f"{data}/prices.csv", index_col=0, parse_dates=True)
    lp = np.log(px).values
    z_all = np.clip(np.nan_to_num(np.load(f"{data}/z_kalman_std.npy")), -3.0, 3.0)
    start = int(np.searchsorted(px.index, pd.Timestamp(test_from)))
    starts = np.arange(start, len(px) - int(T))
    offs = np.arange(int(T) + 1)
    return {
        "cov": d["cov3"].numpy(),
        "r_path": 100 * (lp[starts[:, None] + offs] - lp[starts][:, None, :]),
        "z_path": z_all[starts[:, None] + offs],
        "dates": px.index[starts],
    }


def make_problem(cov, eta=2.0, alpha=0.6):
    return LiquidationProblem(cov, zero_drift, eta=eta, alpha=alpha, gamma=GAMMA, lam=LAM, psi=PSI, horizon=T)


def load_policy(name, scale, results="results"):
    path = f"{results}/liq_{name}.pt"
    if not os.path.exists(path):
        return None
    pol = LiqPolicy(scale)
    pol.load_state_dict(torch.load(path)["policy"])
    return pol


def _at(path, tau):
    i = min(int(tau), int(T) - 1)
    f = tau - i
    return path[:, i] * (1 - f) + path[:, i + 1] * f


def run_policy(policy_fn, win, prob, eta=2.0, alpha=0.6):
    r_path, z_path = win["r_path"], win["z_path"]
    W = r_path.shape[0]
    dt = T / STEPS
    q = torch.ones(W, 2)
    cum = torch.zeros(W, 2)
    cost = torch.zeros(W)
    risk = torch.zeros(W)
    for k in range(STEPS):
        t = k * dt
        r0 = torch.as_tensor(_at(r_path, t), dtype=torch.float32)
        r1 = torch.as_tensor(_at(r_path, t + dt), dtype=torch.float32)
        z0 = torch.as_tensor(_at(z_path, t), dtype=torch.float32)
        x = torch.cat([r0 - GAMMA * cum, z0[:, None], q], dim=1)
        with torch.no_grad():
            u = policy_fn(torch.full((W, 1), t), x)
        sold = torch.minimum(torch.clamp(u * dt, min=0.0), q)
        ue = sold / dt
        price = (r0 + r1) / 2 - GAMMA * (cum + sold / 2)
        risk = risk + LAM * ((q @ prob.C) * q).sum(-1) * dt
        cost = cost - (sold * price).sum(-1) + eta * ((ue**2 + EPS) ** ((1 + alpha) / 2)).sum(-1) * dt
        q, cum = q - sold, cum + sold
    rT = torch.as_tensor(r_path[:, -1], dtype=torch.float32) - GAMMA * cum
    cost = cost - (q * rT).sum(-1) + PSI * (q**2).sum(-1)
    return cost.numpy(), risk.numpy()


def twap(t, x):
    return torch.full((x.shape[0], 2), 1.0 / T)
