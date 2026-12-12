import itertools

import numpy as np
import pandas as pd
import yfinance as yf

PAIRS = [("XOM", "CVX"), ("KO", "PEP"), ("V", "MA"), ("HD", "LOW"), ("JPM", "BAC"),
         ("GS", "MS"), ("DUK", "SO"), ("WMT", "TGT"), ("XLE", "XOP"), ("EWA", "EWC")]
TRAIN_END = "2022-12-31"

tickers = sorted({t for p in PAIRS for t in p})
px = yf.download(tickers, start="2013-01-01", auto_adjust=True, progress=False)["Close"].dropna()
px.to_csv("data/universe.csv")
lp = np.log(px)
tr = lp[lp.index <= TRAIN_END]

rows = []
for a, b in PAIRS:
    X = np.column_stack([np.ones(len(tr)), tr[b]])
    coef = np.linalg.lstsq(X, tr[a].values, rcond=None)[0]
    s = tr[a].values - coef[1] * tr[b].values
    ds, sl = np.diff(s), s[:-1]
    A = np.column_stack([np.ones(len(sl)), sl])
    g, res = np.linalg.lstsq(A, ds, rcond=None)[:2]
    resid = ds - A @ g
    se = np.sqrt(resid.var(ddof=2) / ((sl - sl.mean()) ** 2).sum())
    rows.append((a, b, coef[1], g[1] / se, np.log(2) / max(-g[1], 1e-9)))
tab = pd.DataFrame(rows, columns=["a", "b", "beta", "DF_t", "half_life_days"]).sort_values("DF_t")
print(tab.to_string(index=False))
best = tab.iloc[0]
print("selected on train only:", best["a"], best["b"])
px[[best["a"], best["b"]]].rename(columns={best["a"]: "A", best["b"]: "B"}).to_csv("data/prices.csv")
open("data/pair.txt", "w").write(f"{best['a']},{best['b']}")
