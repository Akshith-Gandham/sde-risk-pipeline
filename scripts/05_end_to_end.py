import copy
import sys
import time

import numpy as np
import torch
import yaml

from sdepipe.control.gpi_pinn import PolicyNet, ValueNet
from sdepipe.control.learned import LearnedDriftLQ, make_dw, simulate_cost
from sdepipe.control.lq import LQProblem
from sdepipe.control.train import fit_gpi_pinn
from sdepipe.estimation.datasets import increments, split_paths, to_tensors
from sdepipe.estimation.train import fit_bnn
from sdepipe.risk.metrics import cvar
from sdepipe.sim.processes import make_process, ou_drift, simulate

n_draws = int(sys.argv[1]) if len(sys.argv) > 1 else 5
cfg = yaml.safe_load(open("configs/validate_estimator.yaml"))
d, kappa_ou, sig, horizon, steps = 2, 2.0, 0.5, 1.0, 100
rng = np.random.default_rng(cfg["seed"])
torch.manual_seed(cfg["seed"])
dt = horizon / steps

drift_np, sigma_np = make_process("ou", d)
paths = simulate(drift_np, sigma_np, rng.normal(size=(1000, d)), horizon, steps, rng)
tr, va, _ = split_paths(paths, rng=rng)
x_tr, y_tr, _ = increments(tr, dt)
x_va, y_va, _ = increments(va, dt)
xt, yt, xv, yv = to_tensors(x_tr, y_tr, x_va, y_va)
b = cfg["bnn"]
bnn = fit_bnn(xt, yt, xv, yv, tuple(b["hidden"]), b["prior_std"], b["kappa"], b["lr"], b["epochs"], b["batch_size"])
for p in bnn.parameters():
    p.requires_grad_(False)
print("bnn trained", flush=True)

A, B, Q, R, QT = -kappa_ou * np.eye(d), np.eye(d), np.eye(d), np.eye(d), np.eye(d)
exact = LQProblem(A, B, Q, R, QT, sig, horizon)
drift_true = lambda x: -kappa_ou * x

n_sim = 2000
g = torch.Generator().manual_seed(7)
x0 = torch.randn(n_sim, d, generator=g)
dw = make_dw(n_sim, d, steps, horizon, 8)
sim = lambda pol: simulate_cost(pol, drift_true, B, Q, R, QT, sig, horizon, steps, x0, dw)
report = lambda name, c: print(f"{name:14s} mean_cost={c.mean():.4f} cvar95={cvar(c, 0.95):.4f}", flush=True)

zero = lambda t, x: torch.zeros(x.shape[0], d)
opt = lambda t, x: exact.exact_control(t, x)
report("zero control", sim(zero))
c_opt = sim(opt)
report("exact optimal", c_opt)

ev_g = torch.Generator().manual_seed(11)
t_ev = torch.rand(4000, 1, generator=ev_g) * horizon
x_ev = (torch.rand(4000, d, generator=ev_g) * 2 - 1) * 1.5
u_ex = exact.exact_control(t_ev, x_ev)

base = None
draws, means, cvars, controls = [], [], [], []
for k in range(n_draws):
    bnn.draw()
    prob = LearnedDriftLQ(bnn, A, B, Q, R, QT, sig, horizon)
    if base is None:
        value, policy, outer = ValueNet(d), PolicyNet(d, d), 12
    else:
        value, policy, outer = copy.deepcopy(base[0]), copy.deepcopy(base[1]), 4
    t0 = time.time()
    fit_gpi_pinn(prob, value, policy, outer=outer)
    if base is None:
        base = (value, policy)
    with torch.no_grad():
        u = policy(t_ev, x_ev)
    controls.append(u)
    err = ((u - u_ex) ** 2).mean().sqrt() / (u_ex**2).mean().sqrt()
    c = sim(policy)
    means.append(c.mean())
    cvars.append(cvar(c, 0.95))
    print(f"draw {k}: relL2(u vs exact)={err:.4f} mean_cost={c.mean():.4f} cvar95={cvars[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)

U = torch.stack(controls)
print(f"control spread across draws (mean std): {U.std(0).mean():.4f}   exact |u| rms: {(u_ex**2).mean().sqrt():.4f}")
print(f"mean cost over draws: {np.mean(means):.4f} +- {np.std(means):.4f}  (exact optimal {c_opt.mean():.4f})")
print(f"cvar95 over draws:    {np.mean(cvars):.4f} +- {np.std(cvars):.4f}  (exact optimal {cvar(c_opt, 0.95):.4f})")
bnn.release()
