import time

import numpy as np
import pandas as pd
import torch

from sdepipe.control.liquidation import LiqPolicy, LiquidationProblem, zero_drift
from sdepipe.risk.bootstrap import paired_ci
from sdepipe.manifest import write_result
from sdepipe.risk.metrics import cvar

ETA, ALPHA, GAMMA, LAM, PSI, T, EPS = 2.0, 0.6, 0.1, 0.1, 10.0, 5.0, 1e-4
STEPS = 20
dt = T / STEPS
rng = np.random.default_rng(0)
t_start = time.time()
metrics = {}

d = torch.load("data/drift.pt", weights_only=False)
prob = LiquidationProblem(d["cov3"].numpy(), zero_drift, eta=ETA, alpha=ALPHA, gamma=GAMMA, lam=LAM, psi=PSI, horizon=T)
px = pd.read_csv("data/prices.csv", index_col=0, parse_dates=True)
lp = np.log(px).values
z_raw = np.nan_to_num(np.load("data/z_kalman_std.npy"))
z_all = np.clip(z_raw, -3.0, 3.0)
_d3 = torch.load("data/drift_v3.pt", weights_only=False)
_c = _d3["coef"].numpy()
_rc = _c[:, 0] - _c[:, 1]
_rel_all = 100 * np.diff(np.log(pd.read_csv("data/prices.csv", index_col=0).values), axis=0)
_rel_all = _rel_all[:, 0] - _rel_all[:, 1]
_pred = _rc[0] + _rc[1] * z_raw[:-1]
gate_all = np.zeros(len(z_raw))
for _t in range(len(_rel_all)):
    _m = np.arange(max(0, _t - 250), _t)
    if len(_m) < 60:
        continue
    _p, _y = _pred[_m] - _pred[_m].mean(), _rel_all[_m] - _rel_all[_m].mean()
    gate_all[_t] = float((_p * _y).sum() / (_p**2).sum() >= 0.5)
test_start = int(np.searchsorted(px.index, pd.Timestamp("2023-01-01")))
starts = np.arange(test_start, len(px) - int(T))
W = len(starts)
offs = np.arange(int(T) + 1)
r_path = 100 * (lp[starts[:, None] + offs] - lp[starts][:, None, :])
z_path = z_all[starts[:, None] + offs]
print(f"{W} overlapping windows, {px.index[starts[0]].date()} to {px.index[starts[-1]].date()} starts")


def at(path, tau):
    i = min(int(tau), int(T) - 1)
    f = tau - i
    return path[:, i] * (1 - f) + path[:, i + 1] * f


def run(policy_fn):
    q = torch.ones(W, 2)
    cum = torch.zeros(W, 2)
    cost = torch.zeros(W)
    risk = torch.zeros(W)
    for k in range(STEPS):
        t = k * dt
        r0, r1 = torch.as_tensor(at(r_path, t), dtype=torch.float32), torch.as_tensor(at(r_path, t + dt), dtype=torch.float32)
        z0 = torch.as_tensor(at(z_path, t), dtype=torch.float32)
        x = torch.cat([r0 - GAMMA * cum, z0[:, None], q], dim=1)
        with torch.no_grad():
            u = policy_fn(torch.full((W, 1), t), x)
        sold = torch.minimum(torch.clamp(u * dt, min=0.0), q)
        ue = sold / dt
        price = (r0 + r1) / 2 - GAMMA * (cum + sold / 2)
        risk = risk + LAM * ((q @ prob.C) * q).sum(-1) * dt
        cost = cost - (sold * price).sum(-1) + ETA * ((ue**2 + EPS) ** ((1 + ALPHA) / 2)).sum(-1) * dt
        q, cum = q - sold, cum + sold
    rT = torch.as_tensor(r_path[:, -1], dtype=torch.float32) - GAMMA * cum
    cost = cost - (q * rT).sum(-1) + PSI * (q**2).sum(-1)
    return cost.numpy(), q.numpy(), risk.numpy()


def twap(t, x):
    return torch.full((x.shape[0], 2), 1.0 / T)


policies = {"twap": twap}
import os
for v in ("nodrift", "nodrift_s1", "nft", "nft_s1", "kft", "kft_s1", "kft2", "kft2_s1"):
    if not os.path.exists(f"results/liq_{v}.pt"):
        continue
    pol = LiqPolicy(prob.scale)
    pol.load_state_dict(torch.load(f"results/liq_{v}.pt")["policy"])
    policies[v] = pol

print("\ninitial sell rate u(0; z, q=1,1) per asset (fraction/day):")
for name, pol in policies.items():
    row = []
    for zz in (-2.0, 0.0, 2.0):
        x = torch.tensor([[0.0, 0.0, zz, 1.0, 1.0]])
        row.append(pol(torch.zeros(1, 1), x)[0].detach().numpy().round(3))
    print(f"  {name:10s} z=-2:{row[0]}  z=0:{row[1]}  z=+2:{row[2]}")

res = {n: run(p) for n, p in policies.items()}
obj = {n: c + rk for n, (c, q, rk) in res.items()}
cost = {n: c for n, (c, q, rk) in res.items()}


def avg(base):
    names = [n for n in (base, base + "_s1") if n in obj]
    return np.mean([obj[n] for n in names], axis=0), np.mean([cost[n] for n in names], axis=0)


combo = {}
for base in ("nodrift", "nft", "kft", "kft2"):
    if base in obj:
        combo[base] = avg(base)
gate_w = gate_all[starts].astype(bool)
for base in ("kft", "kft2"):
    if base in combo:
        combo["gated_" + base] = (np.where(gate_w, combo[base][0], combo["nft"][0]),
                                  np.where(gate_w, combo[base][1], combo["nft"][1]))
combo["twap"] = (obj["twap"], cost["twap"])

print(f"\n{W} windows, gate on in {gate_w.mean():.2f} of them")
print("per-run objective (cost + risk penalty):")
for n in obj:
    print(f"  {n:10s} objective={obj[n].mean():.4f}  cost={cost[n].mean():.4f}  cvar95(cost)={cvar(cost[n], 0.95):.4f}")
print("\nseed-averaged policies:")
for n, (o, c) in combo.items():
    print(f"  {n:12s} objective={o.mean():.4f}  cost={c.mean():.4f}  cvar95(cost)={cvar(c, 0.95):.4f}")


print("\npaired objective difference (negative = first is cheaper), block bootstrap 95% CI:")
pairs = [("nodrift", "twap"), ("nft", "nodrift"), ("kft", "nft"), ("kft2", "nft"), ("kft", "kft2"), ("gated_kft", "nft"), ("gated_kft2", "nft")]
for a, b in pairs:
    if a not in combo or b not in combo:
        continue
    m, lo, hi = paired_ci(combo[a][0], combo[b][0], block=10)
    print(f"  {a:11s} - {b:8s}: mean={m:+.4f}  CI=[{lo:+.4f}, {hi:+.4f}]")
    metrics[f"{a}-{b}"] = {"mean": m, "lo": lo, "hi": hi}
if "nodrift" in obj and "nodrift_s1" in obj:
    diff = obj["nodrift_s1"] - obj["nodrift"]
    print(f"\nsolver noise floor (nodrift seed1 - seed0): {diff.mean():+.4f}")

print("\nblock-length sensitivity of the 95% CI (circular block bootstrap):")
for a, b in [("kft", "nft"), ("kft2", "nft"), ("gated_kft", "nft"), ("gated_kft2", "nft")]:
    if a not in combo or b not in combo:
        continue
    row = []
    for blk in (1, 5, 10, 20, 40):
        m, lo, hi = paired_ci(combo[a][0], combo[b][0], block=blk)
        row.append(f"b={blk}: [{lo:+.4f},{hi:+.4f}]")
    print(f"  {a:11s} - {b:4s}: " + "  ".join(row))

if "nodrift" in obj and "nodrift_s1" in obj:
    metrics["noise_floor_nodrift"] = float((obj["nodrift_s1"] - obj["nodrift"]).mean())
if "kft" in obj and "kft_s1" in obj:
    metrics["noise_floor_kft"] = float((obj["kft_s1"] - obj["kft"]).mean())
metrics["windows"] = int(W)
for blk in (1, 5, 10, 20, 40):
    m, lo, hi = paired_ci(combo["kft"][0], combo["nft"][0], block=blk)
    metrics[f"kft-nft_block{blk}"] = {"mean": m, "lo": lo, "hi": hi}
write_result("results/backtest_refined.json", metrics, seeds=[0, 1], data_files=["data/prices.csv"], config={"eta": ETA, "alpha": ALPHA, "gamma": GAMMA, "lam": LAM, "psi": PSI, "T": T, "block": 10}, started=t_start)
print("DONE:backtest_refined")
