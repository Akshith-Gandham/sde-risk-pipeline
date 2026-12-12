import sys
import time

import numpy as np
import torch

from sdepipe.control.liquidation import LiqPolicy, LiqValue, LiquidationProblem, zero_drift
from sdepipe.control.train import fit_gpi_pinn

outer = int(sys.argv[1]) if len(sys.argv) > 1 else 15
torch.set_num_threads(3)
torch.manual_seed(0)
cov3 = np.array([[2.3, 1.6, 0.0], [1.6, 1.9, 0.0], [0.0, 0.0, 0.5]])
prob = LiquidationProblem(cov3, zero_drift, eta=2.0, alpha=1.0, gamma=0.0, lam=0.1, psi=10.0, horizon=5.0)
value = LiqValue(prob.scale)
policy = LiqPolicy(prob.scale)

g = torch.Generator().manual_seed(1)
t_ev = torch.rand(4000, 1, generator=g) * prob.T
x_ev = prob.lo + (prob.hi - prob.lo) * torch.rand(4000, 5, generator=g)
x_ev[:, 3:5] = torch.rand(4000, 2, generator=g)
u_ex = prob.riccati_control(t_ev, x_ev)
print(f"exact |u| rms={(u_ex**2).mean().sqrt():.4f}")


def log(k, c, a):
    with torch.no_grad():
        u = policy(t_ev, x_ev)
    err = ((u - u_ex) ** 2).mean().sqrt() / (u_ex**2).mean().sqrt()
    print(f"iter {k:2d} critic={c:.2e} actor={a:.3f} relL2(u)={err:.4f}", flush=True)


t0 = time.time()
fit_gpi_pinn(prob, value, policy, outer=outer, critic_steps=400, actor_steps=200, log=log)
print(f"done ({time.time() - t0:.0f}s)")
