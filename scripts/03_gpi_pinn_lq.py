import sys
import time

import torch

from sdepipe.control.gpi_pinn import PolicyNet, ValueNet
from sdepipe.control.lq import default_lq
from sdepipe.control.train import evaluate, fit_gpi_pinn

outer = int(sys.argv[1]) if len(sys.argv) > 1 else 20
torch.manual_seed(0)
prob = default_lq()
value, policy = ValueNet(prob.dim), PolicyNet(prob.dim, prob.n_ctrl)
t0 = time.time()


def log(k, c, a):
    ev, eu = evaluate(prob, value, policy, n=2000)
    print(f"iter {k:2d} critic={c:.2e} actor={a:.3f} relL2(V)={ev:.4f} relL2(u)={eu:.4f}", flush=True)


fit_gpi_pinn(prob, value, policy, outer=outer, log=log)
ev, eu = evaluate(prob, value, policy)
print(f"final held-out relL2: value={ev:.4f} control={eu:.4f} ({time.time() - t0:.0f}s)")
