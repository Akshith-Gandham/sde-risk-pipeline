import numpy as np
import pandas as pd
import torch

px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px).values
d2 = torch.load("data/drift_v2.pt", weights_only=False)
z = np.load("data/z_roll.npy")
coef = d2["coef"].numpy()
V = d2["V"].numpy()
sd_out = d2["sd_out"].numpy()
N = len(px)
H, ALPHA, WIN, GAMMA, MIN_B = 5, 0.10, 250, 0.02, 0.5
ret = 100 * np.diff(lp, axis=0)
rel = ret[:, 0] - ret[:, 1]
train_end = np.searchsorted(px.index, pd.Timestamp("2023-01-01"))

rel_coef = coef[:, 0] - coef[:, 1]
train_rel_sd = rel[:train_end - 1].std()
m = np.full(N, np.nan)
sdp = np.full(N, np.nan)
ok = ~np.isnan(z)
m[ok] = H * (rel_coef[0] + rel_coef[1] * z[ok])
G = np.column_stack([np.ones(ok.sum()), z[ok]])
epi = np.sqrt(np.einsum("gi,ij,gj->g", G, V, G)) * np.sqrt(sd_out[0] ** 2 + sd_out[1] ** 2)
sdp[ok] = np.sqrt(H * train_rel_sd**2 + (H * epi) ** 2)
y = np.full(N, np.nan)
for t in range(N - H):
    y[t] = rel[t:t + H].sum()

score = np.abs(y - m) / sdp
from scipy.stats import norm
zq = norm.ppf(1 - ALPHA / 2)
test_t = np.arange(train_end, N - H)
test_t = test_t[~np.isnan(score[test_t])]

cover = {"static": [], "rolling": [], "aci": []}
width = {"static": [], "rolling": [], "aci": []}
alpha_t = ALPHA
for t in test_t:
    mat = np.arange(max(0, t - H - WIN + 1), t - H + 1)
    mat = mat[~np.isnan(score[mat])]
    q_roll = np.quantile(score[mat], 1 - ALPHA)
    a = min(max(alpha_t, 1.0 / (len(mat) + 1)), 0.99)
    q_aci = np.quantile(score[mat], 1 - a)
    for name, q in (("static", zq), ("rolling", q_roll), ("aci", q_aci)):
        cover[name].append(score[t] <= q)
        width[name].append(q * sdp[t])
    last = t - H
    if last >= 0 and not np.isnan(score[last]) and last >= train_end:
        alpha_t = alpha_t + GAMMA * (ALPHA - float(score[last] > q_aci))
yrs = px.index[test_t].year
print(f"{int((1 - ALPHA) * 100)}% predictive intervals for {H}-day relative return, test period")
print(f"{'':10s} overall   " + "  ".join(str(y) for y in sorted(set(yrs))) + "   mean width")
for name in cover:
    c = np.array(cover[name])
    by = [c[yrs == y].mean() for y in sorted(set(yrs))]
    print(f"{name:10s} {c.mean():.3f}     " + "  ".join(f"{b:.3f}" for b in by) + f"   {np.mean(width[name]):.3f}")

gate = np.zeros(N)
for t in range(N):
    mat = np.arange(max(0, t - H - WIN + 1), t - H + 1)
    mat = mat[(mat >= 0)]
    mat = mat[~np.isnan(m[mat]) & ~np.isnan(y[mat])]
    if len(mat) < 60:
        continue
    pm, ym = m[mat] - m[mat].mean(), y[mat] - y[mat].mean()
    b = (pm * ym).sum() / (pm**2).sum()
    gate[t] = float(b >= MIN_B)
np.save("data/gate.npy", gate)
tt = np.arange(train_end, N - H)
print(f"\ngate on (trailing calibration slope >= {MIN_B}): train years {gate[:train_end][np.arange(N)[:train_end] >= 300].mean():.2f}, test {gate[tt].mean():.2f}")
for y_ in sorted(set(px.index[tt].year)):
    mm = px.index[tt].year == y_
    print(f"  {y_}: gate on {gate[tt][mm].mean():.2f}")
