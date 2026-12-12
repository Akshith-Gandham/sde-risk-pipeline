import sys
import time

import torch

from sdepipe.control.liquidation import GridDrift, LiqPolicy, LiqValue, LiquidationProblem, zero_drift
from sdepipe.control.train import fit_gpi_pinn

import os

variant = sys.argv[1]
outer = int(sys.argv[2]) if len(sys.argv) > 2 else 20
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
name = sys.argv[4] if len(sys.argv) > 4 else variant
torch.set_num_threads(3)
torch.manual_seed(seed)
d = torch.load("data/drift.pt", weights_only=False)
if variant == "nodrift":
    drift = zero_drift
elif variant == "plugin":
    drift = GridDrift(d["grid"], d["mean"])
elif variant == "draw":
    drift = GridDrift(d["grid"], d["single"])
elif variant in ("blr", "rob2", "rob4", "kblr", "krob2"):
    d2 = torch.load("data/drift_v3.pt" if variant.startswith("k") else "data/drift_v2.pt", weights_only=False)
    key = {"blr": "mean", "rob2": "rob2", "rob4": "rob4", "kblr": "mean", "krob2": "rob2"}[variant]
    drift = GridDrift(d2["grid"], d2[key])
    d["cov3"] = d2["cov3"]
else:
    raise ValueError(variant)

prob = LiquidationProblem(d["cov3"].numpy(), drift, eta=2.0, alpha=0.6, gamma=0.1, lam=0.1, psi=10.0, horizon=5.0)
value, policy = LiqValue(prob.scale), LiqPolicy(prob.scale)
path = f"results/liq_{name}.pt"
if os.path.exists(path):
    ck = torch.load(path)
    value.load_state_dict(ck["value"])
    policy.load_state_dict(ck["policy"])
    print("resumed", path)
t0 = time.time()
fit_gpi_pinn(prob, value, policy, outer=outer, log=lambda k, c, a: print(f"{name} iter {k} critic={c:.2e} actor={a:.3f} ({time.time() - t0:.0f}s)", flush=True))
torch.save({"policy": policy.state_dict(), "value": value.state_dict()}, path)
print("saved")
