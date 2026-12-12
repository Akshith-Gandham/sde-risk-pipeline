import numpy as np
import pandas as pd
import torch

from sdepipe.estimation.train import fit_bnn

torch.manual_seed(0)
px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px).values
old = torch.load("data/drift.pt", weights_only=False)
beta = float(old["beta"])
spread = pd.Series(lp[:, 0] - beta * lp[:, 1], index=px.index)
ret = 100 * np.diff(lp, axis=0)
rel = ret[:, 0] - ret[:, 1]
dates = px.index[1:]
train_end = pd.Timestamp("2022-12-31")


def nw_t(x, y, lag=5):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    xu = X * (y - X @ b)[:, None]
    S = xu.T @ xu
    for l in range(1, lag + 1):
        G = xu[l:].T @ xu[:-l]
        S += (1 - l / (lag + 1)) * (G + G.T)
    A = np.linalg.inv(X.T @ X)
    se = np.sqrt((A @ S @ A)[1, 1])
    return b[1], b[1] / se


best = None
print("window selection on train only (next-day relative return on z):")
for W in (40, 60, 120, 250):
    z = ((spread - spread.rolling(W).mean()) / spread.rolling(W).std()).values
    ok = ~np.isnan(z[:-1]) & (dates <= train_end)
    b, t = nw_t(z[:-1][ok], rel[ok])
    okt = ~np.isnan(z[:-1]) & (dates > train_end)
    bt, tt = nw_t(z[:-1][okt], rel[okt])
    print(f"  W={W:3d} train slope={b:+.3f} t={t:+.2f} | (test slope={bt:+.3f} t={tt:+.2f}, not used for selection)")
    if best is None or t < best[1]:
        best = (W, t)
W = best[0]
print("selected W =", W)

z = ((spread - spread.rolling(W).mean()) / spread.rolling(W).std()).values
np.save("data/z_roll.npy", z)
zl, dz = z[:-1], np.diff(z)
labels = np.column_stack([ret[:, 0], ret[:, 1], dz])
valid = ~np.isnan(zl) & ~np.isnan(dz)
tr = valid & (dates <= train_end)
te = valid & (dates > train_end)
print(f"z train mean/std={zl[tr].mean():+.2f}/{zl[tr].std():.2f}  test mean/std={zl[te].mean():+.2f}/{zl[te].std():.2f}  test max|z|={np.abs(zl[te]).max():.2f}")

sd_out = labels[tr].std(0)
cov3 = np.cov(labels[tr].T)
Xd = np.column_stack([np.ones(len(zl)), zl])
Lam = np.diag([1 / 0.1**2, 1 / 0.5**2])
V = np.linalg.inv(Xd[tr].T @ Xd[tr] + Lam)
coef = (V @ Xd[tr].T @ (labels[tr] / sd_out)) * sd_out


def blr_pred(zz):
    return np.column_stack([np.ones(len(zz)), zz]) @ coef


def r2(pred, y, base):
    return 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum()


yt = labels[te]
base = labels[tr].mean(0)
blr = blr_pred(zl[te])
print("coef (intercept, slope) per output [r1, r2, dz]:\n", coef.T.round(4))

to = lambda a: torch.as_tensor(a, dtype=torch.float32)
idx = np.where(tr)[0]
cut = int(len(idx) * 0.85)
a, b = idx[:cut], idx[cut:]
bnn = fit_bnn(to(zl[a, None]), to(labels[a] / sd_out), to(zl[b, None]), to(labels[b] / sd_out), (32, 32), 1.0, 0.1, 1e-3, 500, 256)
bnn_pred = bnn.predict(to(np.clip(zl[te], -3.5, 3.5)[:, None]), 50).mean(0).numpy() * sd_out
print("\nout-of-sample R2 vs train-mean baseline (test period):")
for name, p in (("BLR", blr), ("BNN", bnn_pred)):
    print(f"  {name}: r1={r2(p[:, 0], yt[:, 0], base[0]):+.4f} r2={r2(p[:, 1], yt[:, 1], base[1]):+.4f} "
          f"rel={r2(p[:, 0] - p[:, 1], yt[:, 0] - yt[:, 1], base[0] - base[1]):+.4f} dz={r2(p[:, 2], yt[:, 2], base[2]):+.4f}")
yrs = dates[te].year
for y in sorted(set(yrs)):
    m = yrs == y
    print(f"  BLR {y}: rel R2={r2(blr[m, 0] - blr[m, 1], yt[m, 0] - yt[m, 1], base[0] - base[1]):+.4f}")

grid = np.linspace(-3, 3, 241)
G = np.column_stack([np.ones(len(grid)), grid])
mean = G @ coef
sd = np.sqrt(np.einsum("gi,ij,gj->g", G, V, G))[:, None] * sd_out[None, :]
soft = lambda k: np.sign(mean) * np.maximum(np.abs(mean) - k * sd, 0)
print("\ndrift at z=+/-2 (mean +/- posterior sd), %/day:")
for zz in (-2, 2):
    i = int(round((zz + 3) / 6 * 240))
    print(f"  z={zz:+d}: r1={mean[i, 0]:+.3f}±{sd[i, 0]:.3f} r2={mean[i, 1]:+.3f}±{sd[i, 1]:.3f} dz={mean[i, 2]:+.4f}±{sd[i, 2]:.4f}")
torch.save({"grid": torch.as_tensor(grid, dtype=torch.float32), "mean": to(mean), "sd": to(sd), "rob2": to(soft(2)), "rob4": to(soft(4)),
            "cov3": torch.as_tensor(cov3), "W": W, "coef": torch.as_tensor(coef), "V": torch.as_tensor(V), "sd_out": torch.as_tensor(sd_out)},
           "data/drift_v2.pt")
