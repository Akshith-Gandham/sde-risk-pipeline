import sys

import numpy as np
import torch
import yaml

from sdepipe.estimation.bspline import fit_bspline
from sdepipe.estimation.datasets import increments, split_paths, to_tensors
from sdepipe.estimation.train import fit_bnn, summarize
from sdepipe.risk.metrics import coverage
from sdepipe.sim.processes import make_process, simulate

cfg = yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else "configs/validate_estimator.yaml"))
rng = np.random.default_rng(cfg["seed"])
torch.manual_seed(cfg["seed"])

d = cfg["dim"]
drift, sigma = make_process(cfg["process"], d)
dt = cfg["horizon"] / cfg["steps"]
total = cfg["n_paths"] + cfg["n_test_paths"]
paths = simulate(drift, sigma, rng.normal(size=(total, d)), cfg["horizon"], cfg["steps"], rng)
train_p, val_p, _ = split_paths(paths[: cfg["n_paths"]], rng=rng)
test_p = paths[cfg["n_paths"]:]

x_tr, y_tr, _ = increments(train_p, dt)
x_va, y_va, _ = increments(val_p, dt)
x_te = test_p[:, :-1].reshape(-1, d)
truth = drift(x_te)

b = cfg["bnn"]
xt, yt, xv, yv, xe = to_tensors(x_tr, y_tr, x_va, y_va, x_te)
model = fit_bnn(xt, yt, xv, yv, tuple(b["hidden"]), b["prior_std"], b["kappa"],
                b["lr"], b["epochs"], b["batch_size"])
mean, std, _ = summarize(model, xe, b["mc_samples"])
mean, std = mean.numpy(), std.numpy()

spl = fit_bspline(x_tr, y_tr).predict(x_te)

print(f"BNN     mse={np.mean((mean - truth) ** 2):.4f}  coverage95={coverage(truth, mean, std):.3f}")
print(f"BSpline mse={np.mean((spl - truth) ** 2):.4f}")
