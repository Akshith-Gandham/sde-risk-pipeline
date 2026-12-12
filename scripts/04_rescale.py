import sys

import numpy as np
import torch
import yaml

from sdepipe.estimation.datasets import increments, split_paths, to_tensors
from sdepipe.estimation.train import fit_bnn, summarize
from sdepipe.risk.metrics import coverage, fit_std_scale
from sdepipe.sim.processes import make_process, simulate

cfg = yaml.safe_load(open("configs/validate_estimator.yaml"))
dim = int(sys.argv[1]) if len(sys.argv) > 1 else cfg["dim"]
n_paths = int(sys.argv[2]) if len(sys.argv) > 2 else cfg["n_paths"]
kappa = float(sys.argv[3]) if len(sys.argv) > 3 else cfg["bnn"]["kappa"]

rng = np.random.default_rng(cfg["seed"])
torch.manual_seed(cfg["seed"])
drift, sigma = make_process(cfg["process"], dim)
dt = cfg["horizon"] / cfg["steps"]
paths = simulate(drift, sigma, rng.normal(size=(n_paths + cfg["n_test_paths"], dim)),
                 cfg["horizon"], cfg["steps"], rng)
tr, va, _ = split_paths(paths[:n_paths], rng=rng)
test = paths[n_paths:]

x_tr, y_tr, _ = increments(tr, dt)
x_va, y_va, _ = increments(va, dt)
x_te = test[:, :-1].reshape(-1, dim)
truth_te, truth_va = drift(x_te), drift(x_va)

b = cfg["bnn"]
xt, yt, xv, yv, xe = to_tensors(x_tr, y_tr, x_va, y_va, x_te)
model = fit_bnn(xt, yt, xv, yv, tuple(b["hidden"]), b["prior_std"], kappa,
                b["lr"], b["epochs"], b["batch_size"])

m_va, s_va, _ = summarize(model, xv, b["mc_samples"])
m_te, s_te, _ = summarize(model, xe, b["mc_samples"])
m_va, s_va, m_te, s_te = m_va.numpy(), s_va.numpy(), m_te.numpy(), s_te.numpy()

scale = fit_std_scale(truth_va, m_va, s_va)
print(f"dim={dim} n_paths={n_paths} kappa={kappa:g}")
print(f"mse={np.mean((m_te - truth_te) ** 2):.4f}")
print(f"val scale={scale:.3f}")
print(f"test cov95 raw={coverage(truth_te, m_te, s_te):.3f}  rescaled={coverage(truth_te, m_te, scale * s_te):.3f}")
