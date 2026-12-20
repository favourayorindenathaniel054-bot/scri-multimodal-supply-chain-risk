"""Revision 2, analysis 7. USAID SCMS: pooled versus within-year evaluation with
recalibration baselines applied to every model (reviewer comment on the primary metric).

For every model the same annual rolling-origin folds as exp5 are used. Three pooled
evaluations are reported next to the within-year (stratified) AUC:
  raw pooled            scores pooled across test years as produced (pre-specified metric)
  real-time recentred   in each test year, model logits are shifted by a constant so that
                        the mean predicted probability equals the late rate observed in the
                        most recent training year (deployable: uses no test labels)
  oracle recentred      the same shift, but matched to the realised test-year late rate
                        (not deployable; shows how much of the pooled gap is base-rate driven)
A within-year shift leaves the within-year AUC unchanged, so these baselines separate
ranking across years from ranking within years. Bootstrap CIs (1,000 draws) for the
pooled difference from the random forest are stratified by test year.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "exp5_scms_external_validation.py")).read()
exec(src[: src.index('MODELS = ["Prior rate"')])

MODELS = ["Logistic (raw)", "Random forest (raw)", "LightGBM (raw)", "LightGBM (full)", "MM-RiskNet (proposed)"]
yr = s.sched.dt.year.values
YEARS = [2012, 2013, 2014, 2015]
te_all = np.isin(yr, YEARS)
lg = lambda z: np.log(np.clip(z, 1e-4, 1 - 1e-4) / (1 - np.clip(z, 1e-4, 1 - 1e-4)))
sig = lambda z: 1 / (1 + np.exp(-z))

def shift_to(p, target):
    z = lg(p)
    d = brentq(lambda c: sig(z + c).mean() - target, -15, 15)
    return sig(z + d)

oof = {m: {k: np.full(len(s), np.nan) for k in ["raw", "rt", "oracle"]} for m in MODELS}
for Y in YEARS:
    tr, te = yr < Y, yr == Y
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    P = {"Logistic (raw)": make_pipeline(lin(RAW), LogisticRegression(max_iter=3000, C=0.5)).fit(Xtr[RAW], ytr).predict_proba(Xte[RAW])[:, 1],
         "Random forest (raw)": RandomForestClassifier(400, min_samples_leaf=3, n_jobs=1, random_state=SEED).fit(codes(Xtr[RAW]), ytr).predict_proba(codes(Xte[RAW]))[:, 1],
         "LightGBM (raw)": lgb.LGBMClassifier(**LGBP).fit(Xtr[RAW], ytr).predict_proba(Xte[RAW])[:, 1],
         "LightGBM (full)": lgb.LGBMClassifier(**LGBP).fit(Xtr[FULL], ytr).predict_proba(Xte[FULL])[:, 1],
         "MM-RiskNet (proposed)": proposed(Xtr, ytr, Xte)}
    recent = y[yr == Y - 1].mean()
    for m, p in P.items():
        oof[m]["raw"][te] = p
        oof[m]["rt"][te] = shift_to(p, recent)
        oof[m]["oracle"][te] = shift_to(p, yte.mean())
    print(Y, "recent rate", round(recent, 3), "test rate", round(yte.mean(), 3), round(time.time() - t0), "s", flush=True)

yt, fy = y[te_all], yr[te_all]
w = np.array([(fy == Y).sum() for Y in YEARS], float); w /= w.sum()
def within(p):
    return float(np.dot(w, [roc_auc_score(yt[fy == Y], p[fy == Y]) for Y in YEARS]))
rng = np.random.default_rng(SEED)
BIDX = [np.concatenate([rng.choice(np.where(fy == Y)[0], (fy == Y).sum()) for Y in YEARS]) for _ in range(1000)]
rows = []
for m in MODELS:
    r = dict(model=m, within_year_AUC=within(oof[m]["raw"][te_all]))
    for k, lab in [("raw", "pooled_raw"), ("rt", "pooled_realtime_recentred"), ("oracle", "pooled_oracle_recentred")]:
        p = oof[m][k][te_all]
        r[f"{lab}_AUC"] = roc_auc_score(yt, p)
        r[f"{lab}_ECE"] = expected_calibration_error(yt, p)
        if m != "Random forest (raw)":
            q = oof["Random forest (raw)"][k][te_all]
            d = np.array([roc_auc_score(yt[b], p[b]) - roc_auc_score(yt[b], q[b]) for b in BIDX])
            r[f"{lab}_dAUC_vs_RF"] = roc_auc_score(yt, p) - roc_auc_score(yt, q)
            r[f"{lab}_lo"], r[f"{lab}_hi"] = np.percentile(d, [2.5, 97.5])
            r[f"{lab}_p"] = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / 1000)
    rows.append(r)
R = pd.DataFrame(rows)
for lab in ["pooled_raw", "pooled_realtime_recentred", "pooled_oracle_recentred"]:
    msk = R[f"{lab}_p"].notna()
    R.loc[msk, f"{lab}_pHolm"] = holm(R.loc[msk, f"{lab}_p"].values)
savetab(R, "rev7_scms_pooled_vs_within")
pd.set_option("display.width", 250)
print(R.round(3).T.to_string())
print("done", round(time.time() - t0), "s")
