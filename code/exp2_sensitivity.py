"""Experiment 2 sensitivity: MEF hyper-parameters and pool composition.

Reads the stored out-of-sample forecasts (exp2_gscpi_forecasts.csv) so no model is refitted.
The variant that adds the random walk to the expert pool was specified after the main
results were seen and is reported as a post hoc sensitivity analysis, not as the
pre-specified model.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import *

fc = pd.read_csv(os.path.join(TAB, "exp2_gscpi_forecasts.csv"))
MODS = ["macro", "freight", "commodity", "uncertainty", "disaster"]
POOL = ["AR-only ridge"] + [f"Expert:{m}" for m in MODS] + ["LightGBM (all)"]

def mef_combine(df, h, members, lam=0.9, window=36, warm=12):
    F = df[members].values; yv = df.y.values; n = len(df)
    comb = np.full(n, np.nan)
    for i in range(n):
        j_max = i - h
        if j_max < warm:
            w = np.ones(len(members)) / len(members)
        else:
            js = np.arange(max(0, j_max - window + 1), j_max + 1)
            disc = lam ** (j_max - js)
            mse = (disc[:, None] * (F[js] - yv[js, None]) ** 2).sum(0) / disc.sum()
            s = -np.log(mse + 1e-6); w = np.exp(s - s.max()); w /= w.sum()
        comb[i] = F[i] @ w
    return comb

rows = []
for h, df in fc.groupby("h"):
    df = df.reset_index(drop=True)
    rw = df["Random walk"] - df.y
    base = mef_combine(df, h, POOL)
    for lam in [0.8, 0.9, 0.95, 1.0]:
        for window in [24, 36, 60]:
            for pool_name, pool in [("pre-specified pool", POOL), ("pool + random walk (post hoc)", POOL + ["Random walk"])]:
                c = mef_combine(df, h, pool, lam=lam, window=window)
                e = c - df.y
                st, p = diebold_mariano(e, rw, h=h)
                rows.append(dict(h=h, lam=lam, window=window, pool=pool_name, RMSE=np.sqrt(np.mean(e ** 2)),
                                 rel_RMSE_vs_RW=np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(rw ** 2)), DM_vs_RW=st, p_vs_RW=p))
S = pd.DataFrame(rows)
savetab(S, "exp2_mef_sensitivity")
print(S[(S.lam == 0.9) & (S.window == 36)].round(3).to_string())
print(S.groupby(["h", "pool"]).rel_RMSE_vs_RW.agg(["min", "median", "max"]).round(3).to_string())
