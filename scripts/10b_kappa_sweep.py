import numpy as np
import pandas as pd
import torch

from sdepipe.estimation.train import fit_bnn

torch.manual_seed(0)
px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px)
train_mask = px.index <= "2022-12-31"
X = np.column_stack([np.ones(train_mask.sum()), lp["B"][train_mask]])
beta = np.linalg.lstsq(X, lp["A"][train_mask].values, rcond=None)[0][1]
sp = lp["A"] - beta * lp["B"]
z = ((sp - sp[train_mask].mean()) / sp[train_mask].std()).values
ret = 100 * lp.diff().values
labels = np.column_stack([ret[1:, 0], ret[1:, 1], z[1:] - z[:-1]])
idx = np.where(train_mask[:-1])[0]
cut = int(len(idx) * 0.85)
tr, va = idx[:cut], idx[cut:]
ls = labels[idx].std(0)
to = lambda a: torch.as_tensor(a, dtype=torch.float32)
xt, yt, xv, yv = to(z[:-1][tr, None]), to(labels[tr] / ls), to(z[:-1][va, None]), to(labels[va] / ls)
grid = torch.tensor([[-2.0], [0.0], [2.0]])
base = ((yv - yt.mean(0)) ** 2).mean(0).numpy().round(4)
print("val mse of constant predictor:", base)
for kappa in (1.0, 0.1, 0.01, 0.001):
    m = fit_bnn(xt, yt, xv, yv, (32, 32), 1.0, kappa, 1e-3, 500, 256)
    pv = m.predict(xv, 50).mean(0)
    mse = ((pv - yv) ** 2).mean(0).numpy().round(4)
    d = m.predict(grid, 300) * to(ls)
    print(f"kappa={kappa:g} val_mse={mse} mu_z(-2,0,2)={d.mean(0)[:,2].numpy().round(3)} std={d.std(0)[:,2].numpy().round(3)}", flush=True)
