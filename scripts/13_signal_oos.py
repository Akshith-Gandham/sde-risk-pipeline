import numpy as np
import pandas as pd
import torch

from sdepipe.control.liquidation import GridDrift

px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px).values
z = np.load("data/z.npy")
d = torch.load("data/drift.pt", weights_only=False)
ret = 100 * np.diff(lp, axis=0)
dz = np.diff(z)
zl = z[:-1]
dates = px.index[1:]


def nw_ols(x, y, lag=5):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    xu = X * u[:, None]
    S = xu.T @ xu
    for l in range(1, lag + 1):
        G = xu[l:].T @ xu[:-l]
        S += (1 - l / (lag + 1)) * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    cov = XtX_inv @ S @ XtX_inv
    return b[1], np.sqrt(cov[1, 1])


def report(name, mask):
    x, y = zl[mask], dz[mask]
    b, se = nw_ols(x, y)
    hl = np.log(2) / -b if b < 0 else float("inf")
    rel = ret[mask, 0] - ret[mask, 1]
    br, ser = nw_ols(x, rel)
    print(f"{name:12s} n={mask.sum():4d}  dz slope={b:+.4f} (t={b / se:+.2f}, half-life {hl:6.1f}d)   "
          f"rel-return slope={br:+.3f} (t={br / ser:+.2f})  z mean={x.mean():+.2f} std={x.std():.2f}")


train = dates <= "2022-12-31"
test = dates >= "2023-01-01"
report("train", train)
report("test", test)
for y in (2023, 2024, 2025, 2026):
    report(f"test {y}", np.asarray((dates.year == y)))

grid = GridDrift(d["grid"], d["mean"])
mu = grid(torch.as_tensor(zl, dtype=torch.float32)[:, None]).numpy()
for name, m in (("train", train), ("test", test)):
    pz, rel_pred = mu[m, 2], mu[m, 0] - mu[m, 1]
    sse = ((dz[m] - pz) ** 2).sum()
    sse0 = ((dz[m] - dz[train].mean()) ** 2).sum()
    rel = ret[m, 0] - ret[m, 1]
    sse_r = ((rel - rel_pred) ** 2).sum()
    sse_r0 = ((rel - (ret[train, 0] - ret[train, 1]).mean()) ** 2).sum()
    print(f"BNN posterior-mean {name}: R2(dz)={1 - sse / sse0:+.4f}  R2(rel return)={1 - sse_r / sse_r0:+.4f}  "
          f"sign acc(rel return)={np.mean(np.sign(rel_pred) == np.sign(rel)):.3f}")
