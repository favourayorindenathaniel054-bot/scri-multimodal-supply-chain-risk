"""Experiment 5. External validation of the detection framework on USAID SCMS shipments.

Target: shipment delivered after its scheduled delivery date. Only attributes fixed when
the shipment is planned are used (freight cost and insurance are invoiced afterwards and
are excluded). Evaluation: expanding window, annual test folds 2012-2015 by scheduled date.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_recall_curve
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from common import *
from panel import load_gscpi, load_uncertainty_monthly

warnings.filterwarnings("ignore")
t0 = time.time()
s = pd.read_csv(os.path.join(DATA, "usaid_scms/Supply_Chain_Shipment_Pricing_Data.csv"))
s["sched"] = pd.to_datetime(s["scheduled delivery date"], format="%d-%b-%y")
s["deliv"] = pd.to_datetime(s["delivered to client date"], format="%d-%b-%y")
s["po"] = pd.to_datetime(s["po sent to vendor date"], format="%m/%d/%y", errors="coerce")
s["pq"] = pd.to_datetime(s["pq first sent to client date"], format="%m/%d/%y", errors="coerce")
s = s.sort_values("sched").reset_index(drop=True)
y = ((s.deliv - s.sched).dt.days > 0).astype(int).values

CAT = ["country", "managed by", "fulfill via", "vendor inco term", "shipment mode", "product group",
       "sub classification", "vendor", "dosage form", "first line designation", "brand", "manufacturing site"]
X = pd.DataFrame(index=s.index)
for c in CAT:
    X[c] = s[c].astype(str).astype("category")
num = lambda c: pd.to_numeric(s[c], errors="coerce")
X["log_qty"] = np.log1p(num("line item quantity"))
X["log_value"] = np.log1p(num("line item value"))
X["log_pack_price"] = np.log1p(num("pack price"))
X["log_unit_price"] = np.log1p(num("unit price"))
X["log_weight"] = np.log1p(num("weight (kilograms)"))
X["weight_in_other_asn"] = s["weight (kilograms)"].astype(str).str.contains("See").astype(int)
X["planned_lead_days"] = (s.sched - s.po).dt.days
X["pq_to_sched_days"] = (s.sched - s.pq).dt.days
X["po_missing"] = s.po.isna().astype(int)
X["sched_month"] = s.sched.dt.month
X["sched_dow"] = s.sched.dt.dayofweek
X["lines_same_asn"] = s.groupby("asn/dn #")["id"].transform("count")
RAW = list(X.columns)

# historical encodings with a 60-day observation lag (outcome known once delivered)
def lagged(keys, lag=60, prior=10):
    gm = y.mean()
    out = np.full(len(s), np.nan)
    for _, ix in s.groupby(keys).indices.items():
        t = s.sched.values[ix]; yy = y[ix]
        o = np.argsort(t); t, yy, ix2 = t[o], yy[o], ix[o]
        cs = np.cumsum(yy); avail = t + np.timedelta64(lag, "D")
        k = np.searchsorted(avail, t, side="left")  # number of earlier outcomes observable
        out[ix2] = (np.where(k > 0, cs[np.maximum(k - 1, 0)], 0) + prior * gm) / (k + prior)
    return out
HIST = {"hist_vendor": ["vendor"], "hist_country": ["country"], "hist_country_mode": ["country", "shipment mode"],
        "hist_fulfill_mode": ["fulfill via", "shipment mode"], "hist_site": ["manufacturing site"]}
for k, v in HIST.items():
    X[k] = lagged([c for c in v])
# macro context at scheduled month minus one
g = load_gscpi(); unc = load_uncertainty_monthly()
fred = pd.read_csv(os.path.join(DATA, "fred/merged_monthly.csv"), parse_dates=["date"]); fred["m"] = fred.date.dt.to_period("M")
fred = fred.set_index("m")
mm = (s.sched.dt.to_period("M") - 1)
X["macro_gscpi"] = mm.map(g).astype(float).values
X["macro_gepu"] = mm.map(unc.GEPU_current).astype(float).values
X["macro_gpr"] = mm.map(unc.GPR).astype(float).values
X["macro_brent"] = mm.map(fred.DCOILBRENTEU).astype(float).values
X["macro_airfreight_ppi"] = mm.map(fred.WPU3012).astype(float).values
FULL = list(X.columns)
GROUPS = {"shipment": RAW, "history": list(HIST), "macro": [c for c in FULL if c.startswith("macro_")]}

LGBP = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, n_jobs=1, verbose=-1)
def codes(df):
    o = df.copy()
    for c in o.columns:
        if str(o[c].dtype) == "category":
            o[c] = o[c].cat.codes
    return o.fillna(-1)
LCAT = ["country", "managed by", "fulfill via", "vendor inco term", "shipment mode", "product group", "sub classification", "first line designation"]
def lin(cols):
    n = [c for c in cols if c not in CAT]; ct = [c for c in LCAT if c in cols]
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", min_frequency=10), ct),
                              ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), n)])
def proposed(Xtr, ytr, Xte):
    cut = int(len(Xtr) * 0.8)
    A, B, ya, yb = Xtr.iloc[:cut], Xtr.iloc[cut:], ytr[:cut], ytr[cut:]
    def lv0(Xa, ya_, Xb):
        p1 = lgb.LGBMClassifier(**LGBP).fit(Xa[FULL], ya_).predict_proba(Xb[FULL])[:, 1]
        p2 = RandomForestClassifier(400, min_samples_leaf=3, n_jobs=1, random_state=SEED).fit(codes(Xa[FULL]), ya_).predict_proba(codes(Xb[FULL]))[:, 1]
        p3 = make_pipeline(lin(FULL), LogisticRegression(max_iter=3000, C=0.5)).fit(Xa[FULL], ya_).predict_proba(Xb[FULL])[:, 1]
        return np.column_stack([p1, p2, p3])
    lg = lambda z: np.log(np.clip(z, 1e-4, 1 - 1e-4) / (1 - np.clip(z, 1e-4, 1 - 1e-4)))
    zb = lv0(A, ya, B)
    meta = LogisticRegression(max_iter=1000).fit(lg(zb), yb)
    iso = IsotonicRegression(out_of_bounds="clip").fit(meta.predict_proba(lg(zb))[:, 1], yb)
    zt = lv0(Xtr, ytr, Xte)
    return np.clip(iso.predict(meta.predict_proba(lg(zt))[:, 1]), 1e-4, 1 - 1e-4)

MODELS = ["Prior rate", "Logistic (raw)", "Random forest (raw)", "LightGBM (raw)", "LightGBM (full)", "MM-RiskNet (proposed)"]
yr = s.sched.dt.year.values
oof = {m: np.full(len(s), np.nan) for m in MODELS}
rows, abl = [], []
for Y in [2012, 2013, 2014, 2015]:
    tr, te = yr < Y, yr == Y
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    P = {"Prior rate": np.full(te.sum(), ytr.mean()),
         "Logistic (raw)": make_pipeline(lin(RAW), LogisticRegression(max_iter=3000, C=0.5)).fit(Xtr[RAW], ytr).predict_proba(Xte[RAW])[:, 1],
         "Random forest (raw)": RandomForestClassifier(400, min_samples_leaf=3, n_jobs=1, random_state=SEED).fit(codes(Xtr[RAW]), ytr).predict_proba(codes(Xte[RAW]))[:, 1],
         "LightGBM (raw)": lgb.LGBMClassifier(**LGBP).fit(Xtr[RAW], ytr).predict_proba(Xte[RAW])[:, 1],
         "LightGBM (full)": lgb.LGBMClassifier(**LGBP).fit(Xtr[FULL], ytr).predict_proba(Xte[FULL])[:, 1],
         "MM-RiskNet (proposed)": proposed(Xtr, ytr, Xte)}
    for m, p in P.items():
        oof[m][te] = p
        rows.append(dict(year=Y, model=m, n=int(te.sum()), late_rate=yte.mean(),
                         AUC=roc_auc_score(yte, p) if m != "Prior rate" else 0.5, PR_AUC=average_precision_score(yte, p),
                         Brier=brier_score_loss(yte, p)))
    for gname, gcols in GROUPS.items():
        if gname == "shipment":
            continue
        cols = [c for c in FULL if c not in gcols]
        p = lgb.LGBMClassifier(**LGBP).fit(Xtr[cols], ytr).predict_proba(Xte[cols])[:, 1]
        abl.append(dict(year=Y, removed=gname, AUC=roc_auc_score(yte, p), PR_AUC=average_precision_score(yte, p)))
    print(Y, round(time.time() - t0), "s", flush=True)
res = pd.DataFrame(rows); savetab(res, "exp5_scms_fold_metrics")
summ = res.groupby("model")[["AUC", "PR_AUC", "Brier"]].agg(["mean", "std"]); summ.columns = [f"{a}_{b}" for a, b in summ.columns]
savetab(summ.reindex(MODELS).reset_index(), "exp5_scms_summary")
abl = pd.DataFrame(abl); full = res[res.model == "LightGBM (full)"].set_index("year")
abl["dAUC"] = abl.apply(lambda r: r.AUC - full.loc[r.year, "AUC"], axis=1)
savetab(abl, "exp5_scms_ablation")

te = yr >= 2012; yt = y[te]; ref = oof["MM-RiskNet (proposed)"][te]
pooled = []
for m in MODELS:
    p = oof[m][te]
    r = dict(model=m, PR_AUC=average_precision_score(yt, p))
    if m != "Prior rate":
        r["AUC"], r["AUC_lo"], r["AUC_hi"] = bootstrap_ci(roc_auc_score, yt, p, n_boot=1000)
    if m not in ("MM-RiskNet (proposed)", "Prior rate"):
        r["dAUC"], r["dAUC_lo"], r["dAUC_hi"], r["p_boot"] = paired_bootstrap_diff(roc_auc_score, yt, ref, p, n_boot=1000)
        def thr(pp):
            a, b, t = precision_recall_curve(yt, pp); f = 2 * a * b / (a + b + 1e-9); return t[np.nanargmax(f[:-1])]
        r["McNemar_chi2"], r["McNemar_p"], _, _ = mcnemar(yt, (ref >= thr(ref)).astype(int), (p >= thr(p)).astype(int))
    pooled.append(r)
pooled = pd.DataFrame(pooled); mk = pooled.p_boot.notna(); pooled.loc[mk, "p_boot_holm"] = holm(pooled.loc[mk, "p_boot"].values)
savetab(pooled, "exp5_scms_pooled_tests")

m = lgb.LGBMClassifier(**LGBP).fit(X[yr < 2015][FULL], y[yr < 2015])
sv = shap.TreeExplainer(m).shap_values(X[yr == 2015][FULL]); sv = sv[1] if isinstance(sv, list) else sv
_Xs = X[yr == 2015][FULL].copy()
for _c in _Xs.columns:
    if str(_Xs[_c].dtype) == "category":
        _Xs[_c] = _Xs[_c].cat.codes
os.makedirs(os.path.join(RESULTS, "shap"), exist_ok=True)
np.savez_compressed(os.path.join(RESULTS, "shap", "exp5_scms.npz"), sv=sv, X=_Xs.astype(float).values, cols=np.array(FULL),
                    groups=np.array([next((g for g, cs in GROUPS.items() if c in cs), "shipment") for c in FULL]))
imp = pd.DataFrame({"feature": FULL, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
savetab(imp, "exp5_scms_shap")
fig, ax = plt.subplots(figsize=(5.5, 4))
top = imp.head(12)[::-1]
ax.barh(top.feature, top.mean_abs_shap, color=PAL[0], height=0.6)
ax.set(xlabel="Mean |SHAP| (log-odds)", title="USAID SCMS late-delivery model, 2015 test year")
savefig(fig, "fig16_scms_shap")
print(summ.round(3).to_string()); print(pooled.round(3).to_string()); print(abl.groupby("removed")[["AUC", "dAUC"]].mean().round(3))
print("total", round(time.time() - t0), "s")
