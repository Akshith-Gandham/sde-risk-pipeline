import copy
import time

import numpy as np
import torch
import yaml

from sdepipe.control.gpi_pinn import PolicyNet, ValueNet
from sdepipe.control.learned import LearnedDriftLQ, make_dw, rollout_cost, simulate_cost
from sdepipe.control.lq import LQProblem
from sdepipe.control.train import fit_gpi_pinn
from sdepipe.estimation.datasets import increments, split_paths, to_tensors
from sdepipe.estimation.train import fit_bnn
from sdepipe.risk.metrics import cvar
from sdepipe.sim.processes import make_process, simulate

cfg = yaml.safe_load(open("configs/validate_estimator.yaml"))
d, kappa_ou, sig, horizon, steps = 2, 2.0, 0.5, 1.0, 100
K_TRAIN, K_TEST, TOP = 10, 20, 3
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

A, B, Q, R, QT = -kappa_ou * np.eye(d), np.eye(d), np.eye(d), np.eye(d), np.eye(d)
exact = LQProblem(A, B, Q, R, QT, sig, horizon)
drift_true = lambda x: -kappa_ou * x

train_snaps = [bnn.snapshot() for _ in range(K_TRAIN)]
test_snaps = [bnn.snapshot() for _ in range(K_TEST)]
draw_fn = lambda snap: (lambda x: bnn.run(snap, x))
mean_fn = lambda x: torch.stack([bnn.run(s, x) for s in train_snaps]).mean(0)

n_eval = 2000
g = torch.Generator().manual_seed(7)
x0_eval = torch.randn(n_eval, d, generator=g)
dw_eval = make_dw(n_eval, d, steps, horizon, 8)
sim = lambda pol, fn: simulate_cost(pol, fn, B, Q, R, QT, sig, horizon, steps, x0_eval, dw_eval)

ev_g = torch.Generator().manual_seed(11)
t_ev = torch.rand(4000, 1, generator=ev_g) * horizon
x_ev = (torch.rand(4000, d, generator=ev_g) * 2 - 1) * 1.5
u_ex = exact.exact_control(t_ev, x_ev)


def evaluate(name, pol):
    with torch.no_grad():
        u = pol(t_ev, x_ev)
    err = (((u - u_ex) ** 2).mean().sqrt() / (u_ex**2).mean().sqrt()).item()
    c_true = sim(pol, drift_true)
    per_draw = np.array([sim(pol, draw_fn(s)).mean() for s in test_snaps])
    worst = np.sort(per_draw)[-TOP:].mean()
    print(f"{name:12s} relL2(u)={err:.3f} true: mean={c_true.mean():.4f} cvar95={cvar(c_true, 0.95):.4f} | "
          f"held-out draws: mean={per_draw.mean():.4f} worst{TOP}={worst:.4f} max={per_draw.max():.4f}", flush=True)


def finetune(policy, alpha, drifts, steps_opt=300, batch=512, lr=5e-4, seed=0):
    pol = copy.deepcopy(policy)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps_opt):
        x0 = torch.randn(batch, d, generator=gen)
        dw = make_dw(batch, d, steps, horizon, int(torch.randint(0, 10**6, (1,), generator=gen)))
        costs = torch.stack([rollout_cost(pol, fn, B, Q, R, QT, sig, horizon, steps, x0, dw).mean() for fn in drifts])
        top = torch.sort(costs).values[-TOP:].mean() if len(drifts) > TOP else costs.max()
        loss = (1 - alpha) * costs.mean() + alpha * top
        opt.zero_grad()
        loss.backward()
        opt.step()
    return pol


evaluate("exact", lambda t, x: exact.exact_control(t, x))
evaluate("zero", lambda t, x: torch.zeros(x.shape[0], d))

t0 = time.time()
prob = LearnedDriftLQ(mean_fn, A, B, Q, R, QT, sig, horizon)
value, policy = ValueNet(d), PolicyNet(d, d)
fit_gpi_pinn(prob, value, policy, outer=12)
print(f"plug-in GPI-PINN trained ({time.time() - t0:.0f}s)", flush=True)
evaluate("plug-in", policy)

train_fns = [draw_fn(s) for s in train_snaps]
for name, alpha, fns in (("plug-in-ft", 0.0, [mean_fn]), ("bayes-avg", 0.0, train_fns), ("robust-0.5", 0.5, train_fns), ("robust-1.0", 1.0, train_fns)):
    t0 = time.time()
    pol = finetune(policy, alpha, fns)
    print(f"{name} fine-tuned ({time.time() - t0:.0f}s)", flush=True)
    evaluate(name, pol)
