import numpy as np
import torch

from sdepipe.control.liquidation import GridDrift, LiqPolicy, LiquidationProblem, zero_drift

torch.manual_seed(0)
d3 = torch.load("data/drift_v3.pt", weights_only=False)
cov3 = d3["cov3"].numpy()
common = dict(eta=2.0, alpha=0.6, gamma=0.1, lam=0.1, psi=10.0, horizon=5.0)
model_prob = LiquidationProblem(cov3, GridDrift(d3["grid"], d3["mean"]), **common)
L = torch.linalg.cholesky(torch.as_tensor(cov3 + 1e-9 * np.eye(3), dtype=torch.float32))
STEPS, N = 20, 6000
dt = 5.0 / STEPS
g = torch.Generator().manual_seed(5)
z0 = torch.randn(N, 1, generator=g)
noise = torch.randn(STEPS, N, 3, generator=g)


def load(name):
    pol = LiqPolicy(model_prob.scale)
    pol.load_state_dict(torch.load(f"results/liq_{name}.pt")["policy"])
    return pol


def run(policy):
    x = torch.cat([torch.zeros(N, 2), z0, torch.ones(N, 2)], dim=1)
    total = torch.zeros(N)
    with torch.no_grad():
        for k in range(STEPS):
            t = torch.full((N, 1), k * dt)
            u = policy(t, x)
            sold = torch.minimum(torch.clamp(u * dt, min=0.0), x[:, 3:5])
            ue = sold / dt
            total += model_prob.running_cost(t, x, ue) * dt
            drift = model_prob.f(t, x, ue)
            dw = (noise[k] @ L.T) * dt**0.5
            x = x + drift * dt
            x[:, :3] += dw
            x[:, 3:5] = torch.clamp(x[:, 3:5], min=0.0)
        total += model_prob.terminal_cost(x)
    return total.numpy()


res = {}
for n in ("nodrift", "nodrift_s1", "kblr", "kblr_s1", "krob2", "krob2_s1"):
    res[n] = run(load(n))
    print(f"{n:11s} in-model objective={res[n].mean():.4f}", flush=True)
for a, b in (("kblr", "nodrift"), ("kblr_s1", "nodrift_s1"), ("krob2", "nodrift"), ("krob2_s1", "nodrift_s1")):
    diff = res[a] - res[b]
    print(f"  {a:9s} - {b:11s}: {diff.mean():+.4f} +/- {1.96 * diff.std() / np.sqrt(N):.4f}")
