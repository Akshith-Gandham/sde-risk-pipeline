import itertools
import sys

import numpy as np
import torch
import yaml

from sdepipe.estimation.datasets import increments, split_paths, to_tensors
from sdepipe.estimation.train import fit_bnn, summarize
from sdepipe.risk.metrics import coverage
from sdepipe.sim.processes import make_process, simulate

cfg = yaml.safe_load(open("configs/validate_estimator.yaml"))
rng = np.random.default_rng(cfg["seed"])
torch.manual_seed(cfg["seed"])
d = cfg["dim"]
drift, sigma = make_process(cfg["process"], d)
dt = cfg["horizon"] / cfg["steps"]
total = cfg["n_paths"] + cfg["n_test_paths"]
paths = simulate(drift, sigma, rng.normal(size=(total, d)), cfg["horizon"], cfg["steps"], rng)
tr, va, _ = split_paths(paths[: cfg["n_paths"]], rng=rng)
x_tr, y_tr, _ = increments(tr, dt)
x_va, y_va, _ = increments(va, dt)
x_te = paths[cfg["n_paths"]:, :-1].reshape(-1, d)
truth = drift(x_te)
xt, yt, xv, yv, xe = to_tensors(x_tr, y_tr, x_va, y_va, x_te)

kappas = [float(k) for k in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1e-3, 1e-1, 1, 10, 100]
priors = [float(p) for p in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1.0]
for kappa, prior in itertools.product(kappas, priors):
    m = fit_bnn(xt, yt, xv, yv, tuple(cfg["bnn"]["hidden"]), prior, kappa, 1e-3, cfg["bnn"]["epochs"], 4096)
    mean, std, _ = summarize(m, xe, 50)
    mean, std = mean.numpy(), std.numpy()
    mse = np.mean((mean - truth) ** 2)
    err = np.abs(mean - truth).mean()
    print(f"kappa={kappa:g} prior={prior:g} mse={mse:.4f} mean_std={std.mean():.4f} mean_abs_err={err:.4f} cov95={coverage(truth, mean, std):.3f}", flush=True)
