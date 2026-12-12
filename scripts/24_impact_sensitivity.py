import argparse
import json
import time

import numpy as np

from sdepipe.manifest import write_result
from sdepipe.control.backtest import load_policy, load_windows, make_problem, run_policy, twap
from sdepipe.risk.bootstrap import paired_ci

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/impact_sensitivity.json")
ap.add_argument("--block", type=int, default=10)
args = ap.parse_args()
t_start = time.time()

ETAS = (0.5, 1.0, 2.0, 4.0)
ALPHAS = (0.4, 0.6, 0.8)
BASES = ("nodrift", "nft", "kft", "kft2")

win = load_windows()
prob = make_problem(win["cov"])
pols = {}
for b in BASES:
    ps = [load_policy(n, prob.scale) for n in (b, b + "_s1")]
    pols[b] = [p for p in ps if p is not None]
print(f"{len(win['dates'])} windows, policies trained at eta=2.0 alpha=0.6, evaluated under other impact laws")

out = {"block": args.block, "grid": []}
print(f"\n{'eta':>4} {'alpha':>5} | {'nodrift-twap':>13} | {'kft-nft':>26} | {'kft2-nft':>26}")
for eta in ETAS:
    for alpha in ALPHAS:
        obj = {}
        for name, plist in pols.items():
            runs = []
            for p in plist:
                c, r = run_policy(p, win, prob, eta, alpha)
                runs.append(c + r)
            obj[name] = np.mean(runs, axis=0)
        c, r = run_policy(twap, win, prob, eta, alpha)
        obj["twap"] = c + r
        cell = {"eta": eta, "alpha": alpha}
        for a, b in (("nodrift", "twap"), ("kft", "nft"), ("kft2", "nft")):
            m, lo, hi = paired_ci(obj[a], obj[b], block=args.block)
            cell[f"{a}-{b}"] = {"mean": m, "lo": lo, "hi": hi}
        out["grid"].append(cell)
        f = lambda k: f"{cell[k]['mean']:+.4f} [{cell[k]['lo']:+.4f},{cell[k]['hi']:+.4f}]"
        print(f"{eta:4.1f} {alpha:5.1f} | {cell['nodrift-twap']['mean']:+13.4f} | {f('kft-nft'):>26} | {f('kft2-nft'):>26}")

metrics = {f"eta{c['eta']}_alpha{c['alpha']}".replace(".", "p"): {k: v for k, v in c.items() if k not in ("eta", "alpha")} for c in out["grid"]}
write_result(args.out, metrics, seeds=[0, 1], data_files=["data/prices.csv"], config={"etas": ETAS, "alphas": ALPHAS, "block": args.block, "trained_at": [2.0, 0.6]}, started=t_start)
print("DONE:impact_sensitivity")
