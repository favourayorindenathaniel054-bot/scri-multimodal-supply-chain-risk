"""Experiment 2. Multimodal forecasting of systemic supply-chain pressure (NY Fed GSCPI).

Expanding-window, rolling-origin evaluation: at every month-end origin t from 2008-01
onward, each model is fitted on data available up to t and forecasts GSCPI(t+h) for
h = 1, 3, 6, 12 (direct multi-step). Models: random walk, direct AR(p) with BIC lag
choice, diffusion-index factor model, ridge, elastic net, random forest, LightGBM,
and the proposed Multimodal Expert Fusion (MEF).
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from common import *
from panel import build_monthly_panel

warnings.filterwarnings("ignore")
t0 = time.time()
P, FEATS = build_monthly_panel()
P = P.copy()
MODS = [m for m in FEATS if m != "autoregressive"]
ALL = sum(FEATS.values(), [])
HS = [1, 3, 6, 12]
START = pd.Period("2008-01", "M")
idx = P.index

def lin_fill(df):
    return df.ffill().fillna(0.0)

Xlin = lin_fill(P[ALL])
y_all = P["GSCPI"]

def ar_direct(y, h, maxp=6):
    """Direct h-step AR with lag order chosen by BIC on the estimation sample."""
    best = None
    for p in range(1, maxp + 1):
        Z = pd.concat({f"l{k}": y.shift(k) for k in range(p)}, axis=1)
        tgt = y.shift(-h)
        D = pd.concat([Z, tgt.rename("t")], axis=1).dropna()
        if len(D) < 30:
            continue
        lr = LinearRegression().fit(D.drop(columns="t"), D.t)
        res = D.t - lr.predict(D.drop(columns="t"))
        bic = len(D) * np.log(np.mean(res ** 2)) + (p + 1) * np.log(len(D))
        if best is None or bic < best[0]:
            best = (bic, p, lr)
    _, p, lr = best
    z = np.array([[y.iloc[-1 - k] for k in range(p)]])
    return float(lr.predict(z)[0])

def ridge_fit_pred(Xtr, ytr, Xte, alpha):
    sc = StandardScaler().fit(Xtr)
    m = Ridge(alpha=alpha).fit(sc.transform(Xtr), ytr)
    return m.predict(sc.transform(Xte)), m, sc

def choose_alpha(Xtr, ytr, grid=(1, 10, 100, 1000)):
    """Time-ordered validation (last 24 months) to choose the ridge penalty."""
    n = len(Xtr); v = 24
    best = None
    for a in grid:
        p, _, _ = ridge_fit_pred(Xtr[:n - v], ytr[:n - v], Xtr[n - v:], a)
        e = np.mean((p - ytr[n - v:]) ** 2)
        if best is None or e < best[0]:
            best = (e, a)
    return best[1]

LGBP = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=1, verbose=-1)

BASE_MODELS = ["Random walk", "AR(p)", "Factor (AR+PCA)", "Ridge (all)", "Elastic net (all)",
               "Random forest (all)", "LightGBM (all)"]
EXPERTS = ["AR-only ridge"] + [f"Expert:{m}" for m in MODS]

def run_horizon(h, feature_sets=None, refit_every=1, tag="main", collect_experts=True):
    """Return DataFrame of forecasts per origin for horizon h."""
    out = []
    lgb_model = rf_model = None
    alpha_cache = {}
    for t in idx[idx >= START]:
        tpos = idx.get_loc(t)
        if tpos + h >= len(idx) or np.isnan(y_all.iloc[tpos + h]):
            continue
        # training pairs (features at s, target at s+h) with s+h <= t
        tr_end = tpos - h
        trn = idx[(idx >= pd.Period("1998-06", "M"))][: max(0, tr_end - idx.get_loc(pd.Period("1998-06", "M")) + 1)]
        if len(trn) < 60:
            continue
        ytr = y_all.shift(-h).loc[trn].values
        row = {"origin": str(t), "target_month": str(idx[tpos + h]), "y": y_all.iloc[tpos + h], "h": h}
        if tag == "main":
            row["Random walk"] = y_all.iloc[tpos]
            row["AR(p)"] = ar_direct(y_all.loc[:t].dropna(), h)
        AR = FEATS["autoregressive"]
        # factor model: AR block + first 6 PCs of non-AR features
        nonar = [c for c in ALL if c not in AR]
        if tag == "main":
            sc = StandardScaler().fit(Xlin.loc[trn, nonar])
            pca = PCA(n_components=6, random_state=SEED).fit(sc.transform(Xlin.loc[trn, nonar]))
            F_tr = np.column_stack([Xlin.loc[trn, AR].values, pca.transform(sc.transform(Xlin.loc[trn, nonar]))])
            F_te = np.column_stack([Xlin.loc[[t], AR].values, pca.transform(sc.transform(Xlin.loc[[t], nonar]))])
            row["Factor (AR+PCA)"] = float(LinearRegression().fit(F_tr, ytr).predict(F_te)[0])
        feats = feature_sets or {"all": ALL}
        for fname, cols in feats.items():
            key = (fname, t.year)
            if key not in alpha_cache:
                alpha_cache[key] = choose_alpha(Xlin.loc[trn, cols].values, ytr)
            a = alpha_cache[key]
            pr, _, _ = ridge_fit_pred(Xlin.loc[trn, cols].values, ytr, Xlin.loc[[t], cols].values, a)
            if tag == "main":
                row["Ridge (all)"] = float(pr[0])
                sc2 = StandardScaler().fit(Xlin.loc[trn, cols])
                en = ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000).fit(sc2.transform(Xlin.loc[trn, cols]), ytr)
                row["Elastic net (all)"] = float(en.predict(sc2.transform(Xlin.loc[[t], cols]))[0])
                if rf_model is None or (tpos % refit_every == 0):
                    rf_model = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.33,
                                                     n_jobs=1, random_state=SEED).fit(Xlin.loc[trn, cols], ytr)
                row["Random forest (all)"] = float(rf_model.predict(Xlin.loc[[t], cols])[0])
                if lgb_model is None or (tpos % refit_every == 0):
                    lgb_model = lgb.LGBMRegressor(**LGBP).fit(P.loc[trn, cols], ytr)
                row["LightGBM (all)"] = float(lgb_model.predict(P.loc[[t], cols])[0])
        # modality experts: AR block + one modality, ridge
        if collect_experts:
            ex_sets = {"AR-only ridge": AR}
            ex_sets.update({f"Expert:{m}": AR + FEATS[m] for m in MODS})
            for en_, cols in ex_sets.items():
                key = (en_, t.year)
                if key not in alpha_cache:
                    alpha_cache[key] = choose_alpha(Xlin.loc[trn, cols].values, ytr)
                pr, _, _ = ridge_fit_pred(Xlin.loc[trn, cols].values, ytr, Xlin.loc[[t], cols].values, alpha_cache[key])
                row[en_] = float(pr[0])
        out.append(row)
    return pd.DataFrame(out)

def mef_combine(df, h, members, lam=0.9, window=36, warm=12, temp=1.0):
    """Multimodal Expert Fusion: discounted inverse-MSE weights over members.

    At origin t only errors of forecasts whose targets are already observed (target
    month <= t) enter the weights, so the combination is fully real-time.
    """
    F = df[members].values
    yv = df.y.values
    n = len(df)
    comb = np.full(n, np.nan)
    W = np.full((n, len(members)), np.nan)
    for i in range(n):
        j_max = i - h  # forecasts made h months earlier have realised targets
        if j_max < warm:
            w = np.ones(len(members)) / len(members)
        else:
            js = np.arange(max(0, j_max - window + 1), j_max + 1)
            disc = lam ** (j_max - js)
            mse = (disc[:, None] * (F[js] - yv[js, None]) ** 2).sum(0) / disc.sum()
            s = -np.log(mse + 1e-6) / temp
            w = np.exp(s - s.max()); w /= w.sum()
        W[i] = w
        comb[i] = F[i] @ w
    return comb, W

all_fc, weights = {}, {}
for h in HS:
    df = run_horizon(h)
    members = EXPERTS + ["LightGBM (all)"]
    df["MEF (proposed)"], W = mef_combine(df, h, members)
    df["Equal-weight experts"] = df[members].mean(1)
    weights[h] = pd.DataFrame(W, columns=members, index=df.origin)
    all_fc[h] = df
    print("h", h, "n", len(df), round(time.time() - t0), "s", flush=True)

MODELS = BASE_MODELS + EXPERTS + ["Equal-weight experts", "MEF (proposed)"]
fc_long = pd.concat(all_fc.values())
savetab(fc_long, "exp2_gscpi_forecasts")
for h, W in weights.items():
    savetab(W.reset_index(), f"exp2_mef_weights_h{h}")

# ------------------------------------------------------------------ accuracy and tests
def period_mask(df, which):
    tm = pd.PeriodIndex(df.target_month, freq="M")
    if which == "full":
        return np.ones(len(df), bool)
    if which == "2008-2019":
        return (tm <= pd.Period("2019-12", "M"))
    if which == "2020-2022 (COVID)":
        return (tm >= pd.Period("2020-01", "M")) & (tm <= pd.Period("2022-12", "M"))
    if which == "2023-2026":
        return (tm >= pd.Period("2023-01", "M"))

acc, dm_rows = [], []
for h, df in all_fc.items():
    for per in ["full", "2008-2019", "2020-2022 (COVID)", "2023-2026"]:
        mk = period_mask(df, per)
        rw_rmse = np.sqrt(np.mean((df.loc[mk, "Random walk"] - df.loc[mk, "y"]) ** 2))
        for m in MODELS:
            e = df.loc[mk, m] - df.loc[mk, "y"]
            acc.append(dict(h=h, period=per, model=m, n=int(mk.sum()), RMSE=np.sqrt(np.mean(e ** 2)),
                            MAE=np.mean(np.abs(e)), rel_RMSE_vs_RW=np.sqrt(np.mean(e ** 2)) / rw_rmse,
                            direction_acc=np.mean(np.sign(df.loc[mk, m] - df.loc[mk, "Random walk"]) ==
                                                  np.sign(df.loc[mk, "y"] - df.loc[mk, "Random walk"]))))
    e_p = df["MEF (proposed)"] - df.y
    for m in MODELS:
        if m == "MEF (proposed)":
            continue
        st, p = diebold_mariano(e_p, df[m] - df.y, h=h)
        dm_rows.append(dict(h=h, comparison=f"MEF vs {m}", DM_stat=st, p_value=p))
acc = pd.DataFrame(acc)
dm = pd.DataFrame(dm_rows)
dm["p_holm_within_h"] = dm.groupby("h").p_value.transform(lambda s: holm(s.values))
savetab(acc, "exp2_gscpi_accuracy")
savetab(dm, "exp2_gscpi_dm_tests")
# also DM of every model vs random walk and vs AR
dm2 = []
for h, df in all_fc.items():
    for ref in ["Random walk", "AR(p)"]:
        for m in MODELS:
            if m == ref:
                continue
            st, p = diebold_mariano(df[m] - df.y, df[ref] - df.y, h=h)
            dm2.append(dict(h=h, model=m, benchmark=ref, DM_stat=st, p_value=p))
dm2 = pd.DataFrame(dm2)
dm2["p_holm"] = dm2.groupby(["h", "benchmark"]).p_value.transform(lambda s: holm(s.values))
savetab(dm2, "exp2_gscpi_dm_vs_benchmarks")

# high-pressure regime detection: GSCPI(t+h) > 1 SD, scored by each point forecast
reg = []
for h, df in all_fc.items():
    yb = (df.y > 1.0).astype(int)
    for m in ["Random walk", "AR(p)", "Ridge (all)", "LightGBM (all)", "Random forest (all)", "MEF (proposed)"]:
        auc, lo, hi = bootstrap_ci(roc_auc_score, yb.values, df[m].values, n_boot=500, block=12)
        reg.append(dict(h=h, model=m, AUC=auc, AUC_lo=lo, AUC_hi=hi, base_rate=yb.mean()))
savetab(pd.DataFrame(reg), "exp2_gscpi_regime_auc")

# ------------------------------------------------------------------ modality ablation on MEF
abl = []
for h, df in all_fc.items():
    base = np.sqrt(np.mean((df["MEF (proposed)"] - df.y) ** 2))
    members = EXPERTS + ["LightGBM (all)"]
    for m in MODS + ["LightGBM (all)"]:
        drop = f"Expert:{m}" if m in MODS else m
        mem = [x for x in members if x != drop]
        c, _ = mef_combine(df, h, mem)
        r = np.sqrt(np.mean((c - df.y) ** 2))
        st, p = diebold_mariano(c - df.y, df["MEF (proposed)"] - df.y, h=h)
        abl.append(dict(h=h, removed=m, RMSE=r, dRMSE_vs_full=r - base, pct_change=100 * (r - base) / base,
                        DM_stat=st, p_value=p))
    # AR-only (no exogenous modality)
    c, _ = mef_combine(df, h, ["AR-only ridge"])
    abl.append(dict(h=h, removed="all exogenous modalities", RMSE=np.sqrt(np.mean((c - df.y) ** 2)),
                    dRMSE_vs_full=np.sqrt(np.mean((c - df.y) ** 2)) - base,
                    pct_change=100 * (np.sqrt(np.mean((c - df.y) ** 2)) - base) / base))
abl = pd.DataFrame(abl)
savetab(abl, "exp2_gscpi_modality_ablation")

# LightGBM leave-one-modality-out (re-estimated) for h=3, the operational planning horizon
lomo = []
for m in MODS:
    cols = [c for c in ALL if c not in FEATS[m]]
    preds, ys = [], []
    mdl = None
    for t in idx[idx >= START]:
        tpos = idx.get_loc(t); h = 3
        if tpos + h >= len(idx) or np.isnan(y_all.iloc[tpos + h]):
            continue
        trn = idx[(idx >= pd.Period("1998-06", "M")) & (idx <= idx[tpos - h])]
        if mdl is None or tpos % 6 == 0:
            mdl = lgb.LGBMRegressor(**LGBP).fit(P.loc[trn, cols], y_all.shift(-h).loc[trn].values)
        preds.append(mdl.predict(P.loc[[t], cols])[0]); ys.append(y_all.iloc[tpos + h])
    preds, ys = np.array(preds), np.array(ys)
    lomo.append(dict(removed=m, RMSE=np.sqrt(np.mean((preds - ys) ** 2))))
savetab(pd.DataFrame(lomo), "exp2_lightgbm_lomo_h3")

# ------------------------------------------------------------------ SHAP (full-sample LightGBM, h=3)
h = 3
trn = idx[(idx >= pd.Period("1998-06", "M")) & (idx <= idx[-1 - h])]
mdl = lgb.LGBMRegressor(**LGBP).fit(P.loc[trn, ALL], y_all.shift(-h).loc[trn].values)
sv = shap.TreeExplainer(mdl).shap_values(P.loc[trn, ALL])
imp = pd.DataFrame({"feature": ALL, "mean_abs_shap": np.abs(sv).mean(0)})
imp["modality"] = imp.feature.map({c: m for m, cs in FEATS.items() for c in cs})
imp = imp.sort_values("mean_abs_shap", ascending=False)
savetab(imp, "exp2_gscpi_shap_h3")
gimp = imp.groupby("modality").mean_abs_shap.sum().sort_values(ascending=False)
savetab(gimp.reset_index(), "exp2_gscpi_shap_modality_h3")
plt.figure()
shap.summary_plot(sv, P.loc[trn, ALL], max_display=15, show=False, plot_size=(6.5, 5))
plt.title("SHAP values, LightGBM GSCPI forecast, h = 3 months", fontsize=10)
plt.savefig(os.path.join(FIG, "fig7_gscpi_shap_beeswarm.png"), dpi=300, bbox_inches="tight", facecolor="white")
plt.close("all")

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
for ax, h in zip(axes, [1, 6]):
    df = all_fc[h]
    x = pd.PeriodIndex(df.target_month, freq="M").to_timestamp()
    ax.plot(x, df.y, color=INK, lw=1.6, label="Observed GSCPI")
    ax.plot(x, df["AR(p)"], color=PAL[3], lw=1.1, label="AR(p)")
    ax.plot(x, df["LightGBM (all)"], color=PAL[1], lw=1.1, label="LightGBM (all)")
    ax.plot(x, df["MEF (proposed)"], color=PAL[0], lw=1.6, label="MEF (proposed)")
    ax.set_ylabel("GSCPI (SD units)")
    ax.set_title(f"({'a' if h == 1 else 'b'}) {h}-month-ahead forecasts, expanding window")
axes[0].legend(fontsize=7, ncol=4, loc="upper left")
savefig(fig, "fig5_gscpi_forecasts")

fig, ax = plt.subplots(figsize=(8, 3.4))
W = weights[3]
x = pd.PeriodIndex(W.index, freq="M").to_timestamp()
cols = W.columns
ax.stackplot(x, W.T.values, colors=PAL[:len(cols)], labels=[c.replace("Expert:", "") for c in cols],
             edgecolor="white", linewidth=0.3)
ax.set(ylabel="Combination weight", ylim=(0, 1), title="MEF expert weights over time, h = 3 months")
ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
savefig(fig, "fig6_mef_weights_h3")

rel = acc[(acc.period == "full")].pivot(index="model", columns="h", values="rel_RMSE_vs_RW").reindex(MODELS)
fig, ax = plt.subplots(figsize=(6, 5.2))
im = ax.imshow(rel.values, cmap="RdBu_r", vmin=0.6, vmax=1.4, aspect="auto")
ax.set_xticks(range(len(HS)), [f"h={h}" for h in HS]); ax.set_yticks(range(len(rel)), rel.index)
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]):
        ax.text(j, i, f"{rel.values[i, j]:.2f}", ha="center", va="center", fontsize=7, color=INK)
ax.grid(False)
plt.colorbar(im, ax=ax, label="RMSE relative to random walk")
ax.set_title("Out-of-sample RMSE relative to random walk, 2008-2026")
savefig(fig, "fig8_gscpi_relative_rmse")

print(acc[acc.period == "full"].pivot(index="model", columns="h", values="RMSE").reindex(MODELS).round(3).to_string())
print(dm.round(3).to_string())
print(abl.round(3).to_string())
print(pd.DataFrame(lomo).round(3)); print(gimp)
print("total", round(time.time() - t0), "s")
