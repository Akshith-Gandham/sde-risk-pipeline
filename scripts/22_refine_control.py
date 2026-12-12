import copy
import sys

import numpy as np
import torch

from sdepipe.control.liquidation import GridDrift, LiqPolicy, LiquidationProblem

torch.set_num_threads(4)
d3 = torch.load("data/drift_v3.pt", weights_only=False)
cov3 = d3["cov3"].numpy()
common = dict(eta=2.0, alpha=0.6, gamma=0.1, lam=0.1, psi=10.0, horizon=5.0)
L = torch.linalg.cholesky(torch.as_tensor(cov3 + 1e-9 * np.eye(3), dtype=torch.float32))
STEPS = 20
dt = 5.0 / STEPS


def rollout(prob, policy, z0, noise):
    n = z0.shape[0]
    x = torch.cat([torch.zeros(n, 2), z0, torch.ones(n, 2)], dim=1)
    total = torch.zeros(n)
    for k in range(STEPS):
        t = torch.full((n, 1), k * dt)
        u = policy(t, x)
        sold = torch.minimum(torch.clamp(u * dt, min=0.0), x[:, 3:5])
        ue = sold / dt
        total = total + prob.running_cost(t, x, ue) * dt
        drift = prob.f(t, x, ue)
        dw = (noise[k] @ L.T) * dt**0.5
        x = torch.cat([x[:, :3] + drift[:, :3] * dt + dw, torch.clamp(x[:, 3:5] + drift[:, 3:5] * dt, min=0.0)], dim=1)
    return total + prob.terminal_cost(x)


def refine(prob, start, seed, steps=400, batch=2048, lr=3e-4):
    pol = copy.deepcopy(start)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    for i in range(steps):
        z0 = torch.randn(batch, 1, generator=g)
        noise = torch.randn(STEPS, batch, 3, generator=g)
        loss = rollout(prob, pol, z0, noise).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 100 == 0:
            print(f"    step {i} train objective {loss.item():.4f}", flush=True)
    return pol


ge = torch.Generator().manual_seed(5)
z_eval = torch.randn(6000, 1, generator=ge)
n_eval = torch.randn(STEPS, 6000, 3, generator=ge)
zero_grid = torch.zeros_like(d3["mean"])
prob_zero = LiquidationProblem(cov3, GridDrift(d3["grid"], zero_grid), **common)
prob_mean = LiquidationProblem(cov3, GridDrift(d3["grid"], d3["mean"]), **common)
for seed, base in ((0, "nodrift"), (1, "nodrift_s1")):
    start = LiqPolicy(prob_zero.scale)
    start.load_state_dict(torch.load(f"results/liq_{base}.pt")["policy"])
    print(f"control seed {seed}: refining {base} under ZERO drift", flush=True)
    pol = refine(prob_zero, start, 100 + seed)
    name = "nft" if seed == 0 else "nft_s1"
    torch.save({"policy": pol.state_dict()}, f"results/liq_{name}.pt")
    kft = LiqPolicy(prob_zero.scale)
    kft.load_state_dict(torch.load(f"results/liq_{'kft' if seed == 0 else 'kft_s1'}.pt")["policy"])
    with torch.no_grad():
        for label, prob in (("zero-drift model", prob_zero), ("kalman-drift model", prob_mean)):
            a, b = rollout(prob, pol, z_eval, n_eval), rollout(prob, kft, z_eval, n_eval)
            diff = b - a
            print(f"  {label}: control(nft)={a.mean():.4f} drift-refined(kft)={b.mean():.4f}  kft - nft = {diff.mean():+.4f} +/- {1.96 * diff.std() / np.sqrt(len(diff)):.4f}", flush=True)
