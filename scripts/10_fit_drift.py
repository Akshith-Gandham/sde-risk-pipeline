import numpy as np
import pandas as pd
import torch

from sdepipe.estimation.train import fit_bnn

torch.manual_seed(0)
px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px)
train_mask = px.index <= "2022-12-31"

X = np.column_stack([np.ones(train_mask.sum()), lp["B"][train_mask]])
coef = np.linalg.lstsq(X, lp["A"][train_mask].values, rcond=None)[0]
beta = coef[1]
spread = lp["A"] - beta * lp["B"]
mu_s, sd_s = spread[train_mask].mean(), spread[train_mask].std()
z = ((spread - mu_s) / sd_s).values
ret = 100 * lp.diff().values

z_t, z_next = z[:-1], z[1:]
labels = np.column_stack([ret[1:, 0], ret[1:, 1], z_next - z_t])
idx_train = np.where(train_mask[:-1])[0]
cut = int(len(idx_train) * 0.85)
tr, va = idx_train[:cut], idx_train[cut:]

cov3 = np.cov(labels[idx_train].T)
print(open('data/pair.txt').read())
print(f"beta={beta:.3f}  n_train={len(tr)} n_val={len(va)}  label var={np.diag(cov3).round(3)}")
print("daily cov (r1,r2,z):\n", cov3.round(3))

to = lambda a: torch.as_tensor(a, dtype=torch.float32)
ls = labels[idx_train].std(0)
xt, yt = to(z_t[tr, None]), to(labels[tr] / ls)
xv, yv = to(z_t[va, None]), to(labels[va] / ls)
model = fit_bnn(xt, yt, xv, yv, (32, 32), 1.0, 0.1, 1e-3, 500, 256)
for p in model.parameters():
    p.requires_grad_(False)

grid = torch.linspace(-3, 3, 241).unsqueeze(-1)
draws = model.predict(grid, 400) * to(ls)
mean, std = draws.mean(0), draws.std(0)
single = draws[0]

b = np.polyfit(z_t[idx_train], labels[idx_train, 2], 1)
resid = labels[idx_train, 2] - np.polyval(b, z_t[idx_train])
se_b = resid.std() / (z_t[idx_train].std() * np.sqrt(len(idx_train)))
print(f"OLS dz = {b[1]:.4f} + {b[0]:.4f} z   (se of slope {se_b:.4f}, half-life {np.log(2) / max(-b[0], 1e-9):.1f} days)")
for zz in (-2, -1, 0, 1, 2):
    i = int(round((zz + 3) / 6 * 240))
    print(f"z={zz:+d}: mu_r1={mean[i,0]:+.3f}±{std[i,0]:.3f}  mu_r2={mean[i,1]:+.3f}±{std[i,1]:.3f}  mu_z={mean[i,2]:+.3f}±{std[i,2]:.3f}  (%/day, z/day)")

torch.save({"grid": grid.squeeze(-1), "mean": mean, "std": std, "single": single, "cov3": torch.as_tensor(cov3),
            "beta": beta, "mu_s": mu_s, "sd_s": sd_s}, "data/drift.pt")
np.save("data/z.npy", z)
