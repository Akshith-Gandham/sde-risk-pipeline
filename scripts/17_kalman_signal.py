import numpy as np
import pandas as pd

px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px).values
N = len(px)
ret = 100 * np.diff(lp, axis=0)
rel = ret[:, 0] - ret[:, 1]
dates = px.index[1:]
train_end = pd.Timestamp("2022-12-31")
ntr = int((px.index <= train_end).sum())


def nw(x, y, lag=5):
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    xu = X * (y - X @ b)[:, None]
    S = xu.T @ xu
    for l in range(1, lag + 1):
        G = xu[l:].T @ xu[:-l]
        S += (1 - l / (lag + 1)) * (G + G.T)
    A = np.linalg.inv(X.T @ X)
    return b[1], b[1] / np.sqrt((A @ S @ A)[1, 1])


def kalman_z(delta):
    X = np.column_stack([np.ones(ntr), lp[:ntr, 1]])
    th = np.linalg.lstsq(X, lp[:ntr, 0], rcond=None)[0]
    Ve = np.var(lp[:ntr, 0] - X @ th)
    P = np.eye(2) * 1e-4
    Vw = delta / (1 - delta) * np.eye(2)
    z = np.full(N, np.nan)
    betas = np.zeros(N)
    for t in range(N):
        h = np.array([1.0, lp[t, 1]])
        P = P + Vw
        e = lp[t, 0] - h @ th
        S = h @ P @ h + Ve
        z[t] = e / np.sqrt(S)
        K = P @ h / S
        th = th + K * e
        P = P - np.outer(K, h) @ P
        betas[t] = th[1]
    return z, betas


def r2(pred, y, base):
    return 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum()


tr = dates <= train_end
te = ~tr
base = rel[tr].mean()
print("Kalman standardized-innovation signal; next-day relative return on z (delta chosen on train only)")
best = None
out = {}
for delta in (1e-6, 1e-5, 1e-4, 1e-3):
    z, betas = kalman_z(delta)
    zl = z[:-1]
    b, t = nw(zl[tr], rel[tr])
    pred = np.polyval([b, rel[tr].mean() - b * zl[tr].mean()], zl[te])
    bt, tt = nw(zl[te], rel[te])
    o = r2(pred, rel[te], base)
    out[delta] = (z, betas, b)
    print(f"  delta={delta:.0e} train slope={b:+.3f} t={t:+.2f} | test slope={bt:+.3f} t={tt:+.2f} OOS R2={o:+.4f}  beta range {betas.min():.2f}-{betas.max():.2f}")
    if best is None or t < best[1]:
        best = (delta, t)
print("selected delta =", best[0])

z, betas, b = out[best[0]]
zl = z[:-1]
a0 = rel[tr].mean() - b * zl[tr].mean()
pred_all = a0 + b * zl
yrs = dates[te].year
print("\nOOS R2 by year (selected delta):")
for y in sorted(set(yrs)):
    m = np.asarray(dates.year == y)
    print(f"  {y}: R2={r2(pred_all[m], rel[m], base):+.4f}  corr(pred, realized)={np.corrcoef(pred_all[m], rel[m])[0, 1]:+.3f}")

H, WIN = 5, 250
gate = np.zeros(len(rel))
for t in range(len(rel)):
    lo = max(0, t - WIN)
    mat = np.arange(lo, t)
    if len(mat) < 60:
        continue
    pm, ym = pred_all[mat] - pred_all[mat].mean(), rel[mat] - rel[mat].mean()
    gate[t] = float((pm * ym).sum() / (pm**2).sum() >= 0.5)
g = gate[te].astype(bool)
pred_g = np.where(gate.astype(bool), pred_all, base)
print(f"\ntrailing-slope gate (>=0.5, same rule as before): on {g.mean():.2f} of test days")
print(f"  OOS R2 ungated={r2(pred_all[te], rel[te], base):+.4f}  gated={r2(pred_g[te], rel[te], base):+.4f}  on gate-on days only={r2(pred_all[te][g], rel[te][g], base):+.4f}")
np.save("data/z_kalman.npy", z)
