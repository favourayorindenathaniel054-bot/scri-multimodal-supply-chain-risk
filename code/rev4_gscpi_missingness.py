"""Revision 2, analysis 4. Missingness sensitivity for the GSCPI forecasting layer (Layer 2a).

Several freight and macro series start late (Cass freight indices in 2016-17, the PPI
for freight trucking in 2009-10, the broad dollar index in 2006-07). In the main design,
LightGBM sees these as NaN and can split on availability, and the ridge experts see a
zero-filled level shift. This script re-estimates the SHAP attribution and the modality
ablation under two missingness-controlled designs:

  complete-case window  all 106 predictors, estimation sample restricted to months in
                        which every predictor is observed (from 2017-02); SHAP only
                        (the window is too short for a rolling-origin evaluation).
  masked design         the eight late-starting predictors are removed and the
                        estimation sample starts in 2001-02, so every remaining
                        predictor is observed in every training month. The full
                        expanding-window evaluation (h = 1, 3, 6, 12), the MEF
                        combination and the modality ablation are rerun.

It also re-scores the original forecasts on origins from 2017-02 onward, where every
predictor is observed at forecast time.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import shap
from common import *
from panel import build_monthly_panel

warnings.filterwarnings("ignore")
t0 = time.time()
P, FEATS = build_monthly_panel()
P = P.copy()
idx = P.index
y_all = P["GSCPI"]
ALL = sum(FEATS.values(), [])
MODS = [m for m in FEATS if m != "autoregressive"]
MOD_OF = {c: m for m, cs in FEATS.items() for c in cs}
HS = [1, 3, 6, 12]
START = pd.Period("2008-01", "M")
LGBP = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=1, verbose=-1)

first_valid = pd.Series({c: P[c].first_valid_index() for c in ALL})
CC_START = first_valid.max()                      # all predictors observed
LATE = first_valid[first_valid > pd.Period("2005-12", "M")].index.tolist()
MASK_START = first_valid.drop(LATE).max()         # all retained predictors observed
KEEP = [c for c in ALL if c not in LATE]
FEATS_M = {m: [c for c in cs if c in KEEP] for m, cs in FEATS.items()}
print("complete-case start", CC_START, "| masked start", MASK_START, "| late features", LATE, flush=True)
savetab(pd.DataFrame({"feature": LATE, "modality": [MOD_OF[c] for c in LATE],
                      "first_valid": [str(first_valid[c]) for c in LATE]}), "rev4_late_starting_features")

# ------------------------------------------------------------------ SHAP, h = 3
h = 3
last = idx[-1 - h]
def shap_imp(cols, start, tag):
    trn = idx[(idx >= start) & (idx <= last)]
    X = P.loc[trn, cols]
    mdl = lgb.LGBMRegressor(**LGBP).fit(X, y_all.shift(-h).loc[trn].values)
    sv = shap.TreeExplainer(mdl).shap_values(X)
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)})
    imp["modality"] = imp.feature.map(MOD_OF)
    imp["design"] = tag; imp["n_months"] = len(trn)
    return imp

imps = pd.concat([shap_imp(ALL, pd.Period("1998-06", "M"), "original"),
                  shap_imp(ALL, CC_START, "complete-case window"),
                  shap_imp(KEEP, MASK_START, "masked (late series removed)")])
savetab(imps, "rev4_gscpi_shap_designs")
grp = imps.groupby(["design", "modality"]).mean_abs_shap.sum().unstack(0)
share = grp / grp.sum()
savetab(share.reset_index(), "rev4_gscpi_shap_modality_share")
print(share.round(3), flush=True)
rows = []
base = imps[imps.design == "original"].set_index("feature").mean_abs_shap
for d in ["complete-case window", "masked (late series removed)"]:
    other = imps[imps.design == d].set_index("feature").mean_abs_shap
    com = base.index.intersection(other.index)
    rho, p = spearmanr(base[com], other[com])
    top = imps[imps.design == d].sort_values("mean_abs_shap", ascending=False).head(5).feature.tolist()
    rows.append(dict(design=d, n_features=len(com), spearman_rho=rho, p=p, top5="; ".join(top)))
rows.append(dict(design="original", n_features=len(base), spearman_rho=1.0, p=np.nan,
                 top5="; ".join(base.sort_values(ascending=False).head(5).index)))
savetab(pd.DataFrame(rows), "rev4_gscpi_shap_rank_agreement")
print(pd.DataFrame(rows), flush=True)

# ------------------------------------------------------------------ masked expanding-window evaluation
def ridge_pred(Xtr, ytr, Xte, a):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=a).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))

def choose_alpha(Xtr, ytr, grid=(1, 10, 100, 1000)):
    n, v = len(Xtr), 24
    errs = [np.mean((ridge_pred(Xtr[:n - v], ytr[:n - v], Xtr[n - v:], a) - ytr[n - v:]) ** 2) for a in grid]
    return grid[int(np.argmin(errs))]

def mef_combine(F, yv, h, lam=0.9, window=36, warm=12):
    n, k = F.shape
    comb = np.full(n, np.nan)
    for i in range(n):
        j = i - h
        if j < warm:
            w = np.ones(k) / k
        else:
            js = np.arange(max(0, j - window + 1), j + 1)
            disc = lam ** (j - js)
            mse = (disc[:, None] * (F[js] - yv[js, None]) ** 2).sum(0) / disc.sum()
            s = -np.log(mse + 1e-6); w = np.exp(s - s.max()); w /= w.sum()
        comb[i] = F[i] @ w
    return comb

Xm = P[KEEP].ffill()
AR = FEATS_M["autoregressive"]
EX = {"AR-only ridge": AR}
EX.update({f"Expert:{m}": AR + FEATS_M[m] for m in MODS})
out = []
for h in HS:
    alpha_cache = {}
    for t in idx[idx >= START]:
        tpos = idx.get_loc(t)
        if tpos + h >= len(idx) or np.isnan(y_all.iloc[tpos + h]):
            continue
        trn = idx[(idx >= MASK_START) & (idx <= idx[tpos - h])]
        ytr = y_all.shift(-h).loc[trn].values
        row = {"origin": str(t), "h": h, "y": y_all.iloc[tpos + h], "Random walk": y_all.iloc[tpos]}
        for name, cols in EX.items():
            key = (name, t.year)
            if key not in alpha_cache:
                alpha_cache[key] = choose_alpha(Xm.loc[trn, cols].values, ytr)
            row[name] = float(ridge_pred(Xm.loc[trn, cols].values, ytr, Xm.loc[[t], cols].values, alpha_cache[key])[0])
        mdl = lgb.LGBMRegressor(**LGBP).fit(P.loc[trn, KEEP], ytr)
        row["LightGBM (all)"] = float(mdl.predict(P.loc[[t], KEEP])[0])
        out.append(row)
    print("masked h", h, round(time.time() - t0), "s", flush=True)
FC = pd.DataFrame(out)
savetab(FC, "rev4_gscpi_masked_forecasts")

members = list(EX) + ["LightGBM (all)"]
res, abl = [], []
for h in HS:
    d = FC[FC.h == h].reset_index(drop=True)
    yv = d.y.values
    d["MEF"] = mef_combine(d[members].values, yv, h)
    rw = np.sqrt(np.mean((d["Random walk"] - yv) ** 2))
    full = np.sqrt(np.mean((d.MEF - yv) ** 2))
    st, p = diebold_mariano(d.MEF - yv, d["Random walk"] - yv, h=h)
    res.append(dict(h=h, n=len(d), RMSE_RW=rw, RMSE_MEF=full, rel_MEF_RW=full / rw, DM_vs_RW=st, p_vs_RW=p,
                    RMSE_LGBM=np.sqrt(np.mean((d["LightGBM (all)"] - yv) ** 2))))
    for m in MODS + ["all exogenous modalities"]:
        mem = ["AR-only ridge"] if m.startswith("all") else [x for x in members if x != f"Expert:{m}"]
        c = mef_combine(d[mem].values, yv, h)
        r = np.sqrt(np.mean((c - yv) ** 2))
        st, p = diebold_mariano(c - yv, d.MEF - yv, h=h)
        abl.append(dict(h=h, removed=m, RMSE=r, pct_change=100 * (r - full) / full, DM=st, p_value=p))
res, abl = pd.DataFrame(res), pd.DataFrame(abl)
savetab(res, "rev4_gscpi_masked_accuracy"); savetab(abl, "rev4_gscpi_masked_ablation")
print(res.round(3)); print(abl.pivot(index="removed", columns="h", values="pct_change").round(2), flush=True)

# ------------------------------------------------------------------ original forecasts re-scored on complete-case origins
O = pd.read_csv(os.path.join(TAB, "exp2_gscpi_forecasts.csv"))
omem = ["AR-only ridge"] + [f"Expert:{m}" for m in MODS] + ["LightGBM (all)"]
cc = []
for h in HS:
    d = O[O.h == h].reset_index(drop=True)
    yv = d.y.values
    full_c = mef_combine(d[omem].values, yv, h)
    aro = mef_combine(d[["AR-only ridge"]].values, yv, h)
    sel = (d.origin.map(lambda s: pd.Period(s, "M")) >= CC_START).values
    rmse = lambda f: np.sqrt(np.mean((f[sel] - yv[sel]) ** 2))
    row = dict(h=h, n=int(sel.sum()), RMSE_RW=rmse(d["Random walk"].values), RMSE_MEF=rmse(full_c),
               RMSE_ARonly=rmse(aro))
    for m in MODS:
        row[f"pct_drop_{m}"] = 100 * (rmse(mef_combine(d[[x for x in omem if x != f'Expert:{m}']].values, yv, h)) - row["RMSE_MEF"]) / row["RMSE_MEF"]
    row["pct_ARonly"] = 100 * (row["RMSE_ARonly"] - row["RMSE_MEF"]) / row["RMSE_MEF"]
    cc.append(row)
cc = pd.DataFrame(cc)
savetab(cc, "rev4_gscpi_completecase_origins")
print(cc.round(3).T, flush=True)
print("done", round(time.time() - t0), "s")
