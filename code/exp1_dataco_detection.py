"""Experiment 1. Firm-level disruption detection: late-delivery risk on DataCo.

Design choices that guard against leakage
  * Only ex-ante attributes known when the order is placed are used. Columns that are
    realised after shipment (actual shipping days, delivery status, order status,
    shipping date, profit fields) are excluded.
  * Historical risk encodings are expanding means that only use orders placed at
    least seven days earlier, so their outcomes would have been observed.
  * Evaluation is rolling-origin (expanding window) with four quarterly test folds.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, accuracy_score,
                             brier_score_loss, matthews_corrcoef, roc_curve, precision_recall_curve)
from sklearn.isotonic import IsotonicRegression
import lightgbm as lgb
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from common import *

warnings.filterwarnings("ignore")
t0 = time.time()

# ------------------------------------------------------------------ load
d = pd.read_csv(os.path.join(DATA, "dataco/DataCoSupplyChainDataset.csv"), encoding="latin-1")
d["od"] = pd.to_datetime(d["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
d = d.sort_values(["od", "Order Id", "Order Item Id"]).reset_index(drop=True)
y = d["Late_delivery_risk"].values

# ------------------------------------------------------------------ feature groups
CAT = ["Type", "Shipping Mode", "Customer Segment", "Market", "Order Region", "Order Country",
       "Category Name", "Department Name", "Customer Country", "Customer State"]
NUM_ORDER = ["Days for shipment (scheduled)", "Order Item Product Price", "Order Item Quantity",
             "Order Item Discount Rate", "Order Item Total", "Latitude", "Longitude"]

X = pd.DataFrame(index=d.index)
for c in CAT:
    X[c] = d[c].astype("category")
for c in NUM_ORDER:
    X[c] = d[c].astype(float)
X["items_in_order"] = d.groupby("Order Id")["Order Item Id"].transform("count")
X["order_value"] = d.groupby("Order Id")["Order Item Total"].transform("sum")
X["same_country"] = (d["Order Country"].str.lower() == d["Customer Country"].str.lower()).astype(int)
G_ORDER = CAT + NUM_ORDER + ["items_in_order", "order_value", "same_country"]

# temporal context
X["hour"] = d.od.dt.hour
X["dow"] = d.od.dt.dayofweek
X["dom"] = d.od.dt.day
X["month"] = d.od.dt.month
X["weekend"] = (X.dow >= 5).astype(int)
G_TIME = ["hour", "dow", "dom", "month", "weekend"]

# operational load: orders placed in trailing windows (overall, by region, by mode)
ts = d.set_index("od")
def trailing_count(key, window):
    one = pd.Series(1.0, index=d.od)
    if key is None:
        r = one.rolling(window).sum().values
    else:
        r = np.empty(len(d))
        for k, idx in d.groupby(key).indices.items():
            s = pd.Series(1.0, index=d.od.values[idx]).rolling(window).sum().values
            r[idx] = s
    return r
for w in ["1D", "7D"]:
    X[f"load_all_{w}"] = trailing_count(None, w)
    X[f"load_region_{w}"] = trailing_count("Order Region", w)
    X[f"load_mode_{w}"] = trailing_count("Shipping Mode", w)
    X[f"load_regmode_{w}"] = trailing_count(["Order Region", "Shipping Mode"], w)
G_LOAD = [c for c in X.columns if c.startswith("load_")]

# historical risk encodings with a 7-day outcome-observation lag
def lagged_rate(keys, lag_days=7, prior=20):
    gm = y.mean()
    day = d.od.dt.floor("D")
    tmp = pd.DataFrame({"day": day, "y": y})
    for k in keys:
        tmp[k] = d[k].values
    agg = tmp.groupby(keys + ["day"]).y.agg(["sum", "count"]).reset_index().sort_values("day")
    agg[["cs", "cn"]] = agg.groupby(keys)[["sum", "count"]].cumsum()
    agg["avail"] = agg["day"] + pd.Timedelta(days=lag_days)
    out = np.full(len(d), np.nan)
    tmp["ix"] = np.arange(len(d))
    for kv, sub in tmp.groupby(keys):
        kv = kv if isinstance(kv, tuple) else (kv,)
        a = agg
        for k, v in zip(keys, kv):
            a = a[a[k] == v]
        if len(a) == 0:
            continue
        m = pd.merge_asof(sub.sort_values("day")[["day", "ix"]], a[["avail", "cs", "cn"]].sort_values("avail"),
                          left_on="day", right_on="avail", direction="backward",
                          allow_exact_matches=False)
        cs, cn = m.cs.fillna(0).values, m.cn.fillna(0).values
        out[m.ix.values] = (cs + prior * gm) / (cn + prior)
    return out
ENC_KEYS = {"hist_mode": ["Shipping Mode"], "hist_region_mode": ["Order Region", "Shipping Mode"],
            "hist_country_mode": ["Order Country", "Shipping Mode"], "hist_city": ["Order City"],
            "hist_category": ["Category Name"], "hist_customer": ["Order Customer Id"],
            "hist_product_mode": ["Product Card Id", "Shipping Mode"]}
for name, keys in ENC_KEYS.items():
    X[name] = lagged_rate(keys)
G_HIST = list(ENC_KEYS)

# macro context modality (monthly, published with a one-month lag)
g = pd.read_excel(os.path.join(DATA, "gscpi/gscpi_data.xlsx"), engine="xlrd").dropna()
g["m"] = pd.to_datetime(g["Date"], format="%d-%b-%Y").dt.to_period("M")
fred = pd.read_csv(os.path.join(DATA, "fred/merged_monthly.csv"), parse_dates=["date"])
fred["m"] = fred.date.dt.to_period("M")
epu = pd.read_excel(os.path.join(DATA, "uncertainty/Global_Policy_Uncertainty_Data.xlsx")).dropna(subset=["Month"])
epu["m"] = pd.PeriodIndex.from_fields(year=epu.Year.astype(int), month=epu.Month.astype(int), freq="M")
gpr = pd.read_excel(os.path.join(DATA, "uncertainty/data_gpr_export.xls"))
gpr["m"] = pd.to_datetime(gpr.month).dt.to_period("M")
macro = (g[["m", "GSCPI"]].merge(fred[["m", "VIXCLS", "DCOILWTICO", "TSIFRGHT", "FRGSHPUSM649NCIS", "ISRATIO"]], on="m", how="outer")
         .merge(epu[["m", "GEPU_current"]], on="m", how="outer").merge(gpr[["m", "GPR"]], on="m", how="outer")
         .sort_values("m"))
macro_l = macro.set_index("m").shift(1)  # one-month publication lag
macro_l.columns = ["macro_" + c for c in macro_l.columns]
mm = d.od.dt.to_period("M")
for c in macro_l.columns:
    X[c] = mm.map(macro_l[c]).astype(float).values
G_MACRO = list(macro_l.columns)

GROUPS = {"order": G_ORDER, "temporal": G_TIME, "load": G_LOAD, "history": G_HIST, "macro": G_MACRO}
FULL = sum(GROUPS.values(), [])
RAW = G_ORDER + G_TIME
print("features", len(FULL), "built in", round(time.time() - t0), "s")

# ------------------------------------------------------------------ folds
P = d.od.dt.to_period("Q")
FOLDS = [("2017Q1", "2017-01", "2017-03"), ("2017Q2", "2017-04", "2017-06"),
         ("2017Q3", "2017-07", "2017-09"), ("2017Q4+", "2017-10", "2018-01")]
mper = d.od.dt.to_period("M")

def split(lo, hi):
    tr = (mper < pd.Period(lo, "M")).values
    te = ((mper >= pd.Period(lo, "M")) & (mper <= pd.Period(hi, "M"))).values
    return tr, te

# ------------------------------------------------------------------ models
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                  random_state=SEED, n_jobs=4, verbose=-1)

def fit_lgb(Xtr, ytr, Xte, params=LGB_PARAMS):
    m = lgb.LGBMClassifier(**params)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], m

def to_codes(df):
    o = df.copy()
    for c in o.columns:
        if str(o[c].dtype) == "category":
            o[c] = o[c].cat.codes
    return o

def fit_xgb(Xtr, ytr, Xte):
    m = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=8, subsample=0.8,
                          colsample_bytree=0.7, min_child_weight=5, tree_method="hist",
                          enable_categorical=True, random_state=SEED, n_jobs=4)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]

LIN_CAT = ["Type", "Shipping Mode", "Customer Segment", "Market", "Order Region", "Category Name",
           "Department Name"]
def linear_prep(cols):
    num = [c for c in cols if c not in CAT]
    cat = [c for c in LIN_CAT if c in cols]
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
                              ("n", make_pipeline(__import__("sklearn.impute", fromlist=["SimpleImputer"]).SimpleImputer(strategy="median"), StandardScaler()), num)])

def fit_lr(Xtr, ytr, Xte, cols):
    m = make_pipeline(linear_prep(cols), LogisticRegression(max_iter=2000, C=1.0))
    m.fit(Xtr[cols], ytr)
    return m.predict_proba(Xte[cols])[:, 1]

def fit_mlp(Xtr, ytr, Xte, cols):
    m = make_pipeline(linear_prep(cols), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3,
                      early_stopping=True, max_iter=60, random_state=SEED))
    m.fit(Xtr[cols], ytr)
    return m.predict_proba(Xte[cols])[:, 1]

def fit_rf(Xtr, ytr, Xte):
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                               n_jobs=4, random_state=SEED)
    m.fit(to_codes(Xtr).fillna(-1), ytr)
    return m.predict_proba(to_codes(Xte).fillna(-1))[:, 1]

def proposed(Xtr, ytr, Xte, cols=FULL):
    """MM-RiskNet: modality-aware stacked ensemble.

    Level 0: LightGBM and XGBoost on the full multimodal feature set plus a logistic model
    on linear-friendly features. Level 1: logistic meta-learner fitted on a temporally
    held-out slice (last 20% of training time), followed by isotonic calibration.
    Level-0 models are then refitted on all training data.
    """
    n = len(Xtr)
    cut = int(n * 0.8)
    A, B = Xtr.iloc[:cut], Xtr.iloc[cut:]
    ya, yb = ytr[:cut], ytr[cut:]
    lr_cols = [c for c in cols if c not in ("Order Country", "Customer Country", "Customer State")]
    zb = np.column_stack([fit_lgb(A[cols], ya, B[cols])[0], fit_xgb(A[cols], ya, B[cols]),
                          fit_lr(A, ya, B, lr_cols)])
    meta = LogisticRegression(max_iter=1000).fit(np.log(zb / (1 - zb + 1e-9) + 1e-9), yb)
    zs = meta.predict_proba(np.log(zb / (1 - zb + 1e-9) + 1e-9))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(zs, yb)
    pl, mdl = fit_lgb(Xtr[cols], ytr, Xte[cols])
    zt = np.column_stack([pl, fit_xgb(Xtr[cols], ytr, Xte[cols]), fit_lr(Xtr, ytr, Xte, lr_cols)])
    pt = meta.predict_proba(np.log(zt / (1 - zt + 1e-9) + 1e-9))[:, 1]
    return np.clip(iso.predict(pt), 1e-4, 1 - 1e-4), mdl

MODELS = ["Majority", "Mode rule", "Logistic (raw)", "MLP (raw)", "Random forest (raw)",
          "XGBoost (raw)", "LightGBM (raw)", "LightGBM (full)", "MM-RiskNet (proposed)"]

def metrics(yt, p, thr=0.5):
    yh = (p >= thr).astype(int)
    out = dict(AUC=np.nan, PR_AUC=np.nan)
    if len(np.unique(p)) > 1:
        out = dict(AUC=roc_auc_score(yt, p), PR_AUC=average_precision_score(yt, p))
    out.update(F1=f1_score(yt, yh), Accuracy=accuracy_score(yt, yh), MCC=matthews_corrcoef(yt, yh),
               Brier=brier_score_loss(yt, p), ECE=expected_calibration_error(yt, p))
    return out

rows, oof = [], {m: np.full(len(d), np.nan) for m in MODELS}
abl_rows = []
test_mask_all = np.zeros(len(d), bool)
last_model = None
for fname, lo, hi in FOLDS:
    tr, te = split(lo, hi)
    test_mask_all |= te
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    preds = {}
    preds["Majority"] = np.full(te.sum(), ytr.mean())
    rate = pd.Series(ytr).groupby(d.loc[tr, "Shipping Mode"].values).mean()
    preds["Mode rule"] = d.loc[te, "Shipping Mode"].map(rate).values
    preds["Logistic (raw)"] = fit_lr(Xtr, ytr, Xte, [c for c in RAW if c not in ("Order Country", "Customer Country", "Customer State")])
    preds["MLP (raw)"] = fit_mlp(Xtr, ytr, Xte, [c for c in RAW if c not in ("Order Country", "Customer Country", "Customer State")])
    preds["Random forest (raw)"] = fit_rf(Xtr[RAW], ytr, Xte[RAW])
    preds["XGBoost (raw)"] = fit_xgb(Xtr[RAW], ytr, Xte[RAW])
    preds["LightGBM (raw)"] = fit_lgb(Xtr[RAW], ytr, Xte[RAW])[0]
    preds["LightGBM (full)"], last_model = fit_lgb(Xtr[FULL], ytr, Xte[FULL])
    preds["MM-RiskNet (proposed)"], _ = proposed(Xtr, ytr, Xte)
    for m, p in preds.items():
        oof[m][te] = p
        r = metrics(yte, p); r.update(fold=fname, model=m, n_train=int(tr.sum()), n_test=int(te.sum()))
        rows.append(r)
    # modality ablation (leave-one-group-out) on LightGBM (full)
    for gname, gcols in GROUPS.items():
        cols = [c for c in FULL if c not in gcols]
        p = fit_lgb(Xtr[cols], ytr, Xte[cols])[0]
        r = metrics(yte, p); r.update(fold=fname, removed=gname); abl_rows.append(r)
    # mode-only diagnostic: drop mode and scheduled days to measure dependence on service class
    cols = [c for c in FULL if c not in ("Shipping Mode", "Days for shipment (scheduled)", "hist_mode",
                                         "hist_region_mode", "hist_country_mode", "hist_product_mode",
                                         "load_mode_1D", "load_mode_7D", "load_regmode_1D", "load_regmode_7D")]
    p = fit_lgb(Xtr[cols], ytr, Xte[cols])[0]
    r = metrics(yte, p); r.update(fold=fname, removed="service class (mode + derived)"); abl_rows.append(r)
    print(fname, "done", round(time.time() - t0), "s", flush=True)

res = pd.DataFrame(rows)
savetab(res[["fold", "model", "n_train", "n_test", "AUC", "PR_AUC", "F1", "Accuracy", "MCC", "Brier", "ECE"]],
        "exp1_dataco_fold_metrics")
summ = res.groupby("model")[["AUC", "PR_AUC", "F1", "Accuracy", "MCC", "Brier", "ECE"]].agg(["mean", "std"])
summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reindex(MODELS).reset_index()
savetab(summ, "exp1_dataco_summary_mean_sd")

# pooled out-of-sample predictions, bootstrap CIs and paired tests vs proposed
yt = y[test_mask_all]
pooled = []
ref = oof["MM-RiskNet (proposed)"][test_mask_all]
for m in MODELS:
    p = oof[m][test_mask_all]
    r = {"model": m}
    if m != "Majority":
        r["AUC"], r["AUC_lo"], r["AUC_hi"] = bootstrap_ci(roc_auc_score, yt, p, n_boot=500)
    r["F1"], r["F1_lo"], r["F1_hi"] = bootstrap_ci(lambda a, b: f1_score(a, (b >= .5).astype(int)), yt, p, n_boot=500)
    r["Accuracy"] = accuracy_score(yt, (p >= .5).astype(int))
    if m != "MM-RiskNet (proposed)":
        chi2, pv, b, c = mcnemar(yt, (ref >= .5).astype(int), (p >= .5).astype(int))
        r.update(McNemar_chi2=chi2, McNemar_p=pv, proposed_only_correct=b, baseline_only_correct=c)
        if m != "Majority":
            dd, lo, hi, pb = paired_bootstrap_diff(roc_auc_score, yt, ref, p, n_boot=500)
            r.update(dAUC_proposed_minus=dd, dAUC_lo=lo, dAUC_hi=hi, dAUC_p=pb)
    pooled.append(r)
pooled = pd.DataFrame(pooled)
mask = pooled.McNemar_p.notna()
pooled.loc[mask, "McNemar_p_holm"] = holm(pooled.loc[mask, "McNemar_p"].values)
mask = pooled.dAUC_p.notna()
pooled.loc[mask, "dAUC_p_holm"] = holm(pooled.loc[mask, "dAUC_p"].values)
savetab(pooled, "exp1_dataco_pooled_tests")

abl = pd.DataFrame(abl_rows)
base = res[res.model == "LightGBM (full)"].set_index("fold")
abl["dAUC_vs_full"] = abl.apply(lambda r: r.AUC - base.loc[r.fold, "AUC"], axis=1)
abl["dF1_vs_full"] = abl.apply(lambda r: r.F1 - base.loc[r.fold, "F1"], axis=1)
abl_s = abl.groupby("removed")[["AUC", "F1", "dAUC_vs_full", "dF1_vs_full"]].agg(["mean", "std"])
abl_s.columns = [f"{a}_{b}" for a, b in abl_s.columns]
savetab(abl, "exp1_dataco_ablation_folds")
savetab(abl_s.reset_index(), "exp1_dataco_ablation_summary")

# per-mode performance of the proposed model (heterogeneity)
het = []
for mode in d["Shipping Mode"].unique():
    mk = (d["Shipping Mode"].values == mode)[test_mask_all]
    pp = ref[mk]
    het.append(dict(mode=mode, n=int(mk.sum()), late_rate=yt[mk].mean(),
                    AUC=roc_auc_score(yt[mk], pp) if len(np.unique(yt[mk])) > 1 else np.nan,
                    F1=f1_score(yt[mk], (pp >= .5).astype(int)), Accuracy=accuracy_score(yt[mk], (pp >= .5).astype(int))))
savetab(pd.DataFrame(het), "exp1_dataco_by_shipping_mode")

# ------------------------------------------------------------------ figures
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
show = ["Mode rule", "Logistic (raw)", "Random forest (raw)", "LightGBM (raw)", "MM-RiskNet (proposed)"]
for i, m in enumerate(show):
    p = oof[m][test_mask_all]
    fpr, tpr, _ = roc_curve(yt, p)
    pr, rc, _ = precision_recall_curve(yt, p)
    lw = 2.2 if "proposed" in m else 1.4
    axes[0].plot(fpr, tpr, color=PAL[i], lw=lw, label=f"{m} ({roc_auc_score(yt, p):.3f})")
    axes[1].plot(rc, pr, color=PAL[i], lw=lw, label=f"{m} ({average_precision_score(yt, p):.3f})")
axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.8)
axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC, pooled test folds")
axes[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall")
axes[0].legend(fontsize=7, loc="lower right"); axes[1].legend(fontsize=7, loc="lower left")
savefig(fig, "fig1_dataco_roc_pr")

# calibration
fig, ax = plt.subplots(figsize=(4.2, 4))
for i, m in enumerate(["LightGBM (raw)", "LightGBM (full)", "MM-RiskNet (proposed)"]):
    p = oof[m][test_mask_all]
    bins = pd.qcut(p, 10, duplicates="drop")
    cal = pd.DataFrame({"p": p, "y": yt}).groupby(bins, observed=True).mean()
    ax.plot(cal.p, cal.y, marker="o", ms=4, color=PAL[[3, 1, 0][i]], label=f"{m} (ECE {expected_calibration_error(yt, p):.3f})")
ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=0.8)
ax.set(xlabel="Predicted probability", ylabel="Observed late-delivery rate", title="Reliability diagram")
ax.legend(fontsize=7)
savefig(fig, "fig2_dataco_calibration")

# ablation bar
fig, ax = plt.subplots(figsize=(5.2, 3))
a = abl_s.sort_values("dAUC_vs_full_mean")
ax.barh(a.index, a["dAUC_vs_full_mean"], xerr=a["dAUC_vs_full_std"], color=PAL[0], height=0.55,
        error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
ax.axvline(0, color=INK2, lw=0.8)
ax.set(xlabel="Change in AUC when the group is removed (mean ± SD over 4 folds)", title="Feature-group ablation, LightGBM (full)")
savefig(fig, "fig3_dataco_ablation")

# SHAP on the last fold's LightGBM (full)
tr, te = split(*FOLDS[-1][1:])
Xs = X[te][FULL].sample(4000, random_state=SEED)
expl = shap.TreeExplainer(last_model)
sv = expl.shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.DataFrame({"feature": FULL, "mean_abs_shap": np.abs(sv).mean(0)})
imp["group"] = imp.feature.map({c: g for g, cs in GROUPS.items() for c in cs})
imp = imp.sort_values("mean_abs_shap", ascending=False)
savetab(imp, "exp1_dataco_shap_importance")
gimp = imp.groupby("group").mean_abs_shap.sum().sort_values(ascending=False)
savetab(gimp.reset_index(), "exp1_dataco_shap_group_importance")
plt.figure()
shap.summary_plot(sv, Xs.pipe(to_codes), max_display=15, show=False, plot_size=(6.5, 5))
plt.title("SHAP values, LightGBM (full), test fold 2017Q4+", fontsize=10)
plt.savefig(os.path.join(FIG, "fig4_dataco_shap_beeswarm.png"), dpi=300, bbox_inches="tight", facecolor="white")
plt.close("all")

np.save(os.path.join(RESULTS, "exp1_oof_proposed.npy"), np.where(test_mask_all, oof["MM-RiskNet (proposed)"], np.nan))
print(summ.round(4).to_string())
print(pooled.round(4).to_string())
print(abl_s.round(4).to_string())
print(gimp)
print("total", round(time.time() - t0), "s")
