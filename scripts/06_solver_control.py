import copy
import time

import numpy as np
import torch

from sdepipe.control.gpi_pinn import PolicyNet, ValueNet
from sdepipe.control.learned import LearnedDriftLQ, make_dw, simulate_cost
from sdepipe.control.lq import LQProblem
from sdepipe.control.train import fit_gpi_pinn
from sdepipe.risk.metrics import cvar

d, kappa_ou, sig, horizon, steps = 2, 2.0, 0.5, 1.0, 100
torch.manual_seed(0)
A, B, Q, R, QT = -kappa_ou * np.eye(d), np.eye(d), np.eye(d), np.eye(d), np.eye(d)
exact = LQProblem(A, B, Q, R, QT, sig, horizon)
drift_true = lambda x: -kappa_ou * x

g = torch.Generator().manual_seed(7)
x0 = torch.randn(2000, d, generator=g)
dw = make_dw(2000, d, steps, horizon, 8)
sim = lambda pol: simulate_cost(pol, drift_true, B, Q, R, QT, sig, horizon, steps, x0, dw)

ev_g = torch.Generator().manual_seed(11)
t_ev = torch.rand(4000, 1, generator=ev_g) * horizon
x_ev = (torch.rand(4000, d, generator=ev_g) * 2 - 1) * 1.5
u_ex = exact.exact_control(t_ev, x_ev)

prob = LearnedDriftLQ(drift_true, A, B, Q, R, QT, sig, horizon)
value, policy = ValueNet(d), PolicyNet(d, d)
for k, outer in enumerate([12, 4, 4, 4, 4]):
    t0 = time.time()
    fit_gpi_pinn(prob, value, policy, outer=outer)
    with torch.no_grad():
        u = policy(t_ev, x_ev)
    err = ((u - u_ex) ** 2).mean().sqrt() / (u_ex**2).mean().sqrt()
    c = sim(policy)
    print(f"stage {k} (+{outer} iters): relL2(u vs exact)={err:.4f} mean_cost={c.mean():.4f} cvar95={cvar(c, 0.95):.4f} ({time.time() - t0:.0f}s)", flush=True)
