"""Revision R1. Calibration variants of MM-RiskNet on USAID SCMS (reviewer comment on H6).

The original MM-RiskNet fits an isotonic calibrator on the last 20% of each training
window. On SCMS this meta-segment is small and non-stationary, and pooled AUC mixes
probability scales across years. This script re-estimates the stacked model with four
calibration choices and reports both fold-wise and pooled discrimination, with
fold-stratified bootstrap tests against the random forest.

Variants (all fitted inside each rolling-origin fold, so no test information is used):
  isotonic     : original specification
  platt        : logistic (Platt) recalibration of the meta-learner score on the meta-segment
  temperature  : single temperature parameter on the meta logit, fitted by log-loss on the meta-segment
  none         : meta-learner output without a second calibration step
Also reported: "isotonic, no refit", where the level-0 models fitted on segment A are deployed
unchanged, so that the calibrator sees exactly the score distribution it was fitted on.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "exp5_scms_external_validation.py")).read()
exec(src[: src.index('MODELS = ["Prior rate"')])  # data, features, helpers and model definitions

lg = lambda z: np.log(np.clip(z, 1e-4, 1 - 1e-4) / (1 - np.clip(z, 1e-4, 1 - 1e-4)))

def lv0_fit(Xa, ya_):
    m1 = lgb.LGBMClassifier(**LGBP).fit(Xa[FULL], ya_)
    m2 = RandomForestClassifier(400, min_samples_leaf=3, n_jobs=4, random_state=SEED).fit(codes(Xa[FULL]), ya_)
    m3 = make_pipeline(lin(FULL), LogisticRegression(max_iter=3000, C=0.5)).fit(Xa[FULL], ya_)
    return lambda Xb: np.column_stack([m1.predict_proba(Xb[FULL])[:, 1], m2.predict_proba(codes(Xb[FULL]))[:, 1],
                                       m3.predict_proba(Xb[FULL])[:, 1]])

def variants(Xtr, ytr, Xte):
    cut = int(len(Xtr) * 0.8)
    A, B, ya, yb = Xtr.iloc[:cut], Xtr.iloc[cut:], ytr[:cut], ytr[cut:]
    fA = lv0_fit(A, ya)
    zb = fA(B)
    meta = LogisticRegression(max_iter=1000).fit(lg(zb), yb)
    sb = meta.decision_function(lg(zb))                      # meta logit on the meta-segment
    iso = IsotonicRegression(out_of_bounds="clip").fit(1 / (1 + np.exp(-sb)), yb)
    platt = LogisticRegression(max_iter=1000).fit(sb[:, None], yb)
    T = minimize_scalar(lambda t: log_loss(yb, 1 / (1 + np.exp(-sb / t)), labels=[0, 1]), bounds=(0.2, 10), method="bounded").x
    fAll = lv0_fit(Xtr, ytr)
    st = meta.decision_function(lg(fAll(Xte)))             # deployed (refitted) level-0
    st_nr = meta.decision_function(lg(fA(Xte)))            # level-0 from segment A only
    sig = lambda s: 1 / (1 + np.exp(-s))
    clip = lambda p: np.clip(p, 1e-4, 1 - 1e-4)
    return {"Isotonic (original)": clip(iso.predict(sig(st))),
            "Isotonic, no refit": clip(iso.predict(sig(st_nr))),
            "Platt": clip(platt.predict_proba(st[:, None])[:, 1]),
            "Temperature": clip(sig(st / T)),
            "No second-stage calibration": clip(sig(st))}, T

VARS = ["Isotonic (original)", "Isotonic, no refit", "Platt", "Temperature", "No second-stage calibration"]
yr = s.sched.dt.year.values
te_all = yr >= 2012
oof = {k: np.full(len(s), np.nan) for k in VARS + ["Random forest (raw)"]}
rows, temps = [], []
for Y in [2012, 2013, 2014, 2015]:
    tr, te = yr < Y, yr == Y
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    P, T = variants(Xtr, ytr, Xte); temps.append(dict(year=Y, temperature=T))
    P["Random forest (raw)"] = RandomForestClassifier(400, min_samples_leaf=3, n_jobs=4, random_state=SEED).fit(
        codes(Xtr[RAW]), ytr).predict_proba(codes(Xte[RAW]))[:, 1]
    for k, p in P.items():
        oof[k][te] = p
        rows.append(dict(year=Y, model=k, AUC=roc_auc_score(yte, p), Brier=brier_score_loss(yte, p),
                         ECE=expected_calibration_error(yte, p), n_unique_scores=len(np.unique(p))))
    print(Y, round(time.time() - t0), "s", flush=True)

res = pd.DataFrame(rows)
savetab(res, "rev1_scms_calibration_folds")
yt, fold = y[te_all], yr[te_all]

def stratified_boot(p1, p2=None, n_boot=1000, seed=SEED):
    """Bootstrap within each test year; statistic = n-weighted mean of within-year AUC (difference if p2)."""
    rng = np.random.default_rng(seed)
    idx = {f: np.where(fold == f)[0] for f in np.unique(fold)}
    w = np.array([len(v) for v in idx.values()], float); w /= w.sum()
    def stat(ii):
        a = [roc_auc_score(yt[i], p1[i]) - (roc_auc_score(yt[i], p2[i]) if p2 is not None else 0) for i in ii]
        return float(np.dot(w, a))
    est = stat(list(idx.values()))
    bs = np.array([stat([rng.choice(v, len(v)) for v in idx.values()]) for _ in range(n_boot)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()) if p2 is not None else np.nan
    return est, lo, hi, max(p, 1 / n_boot) if p2 is not None else np.nan

rf = oof["Random forest (raw)"][te_all]
out = []
for k in VARS + ["Random forest (raw)"]:
    p = oof[k][te_all]
    r = dict(model=k, fold_mean_AUC=res[res.model == k].AUC.mean(), fold_sd_AUC=res[res.model == k].AUC.std(),
             fold_mean_ECE=res[res.model == k].ECE.mean(), pooled_ECE=expected_calibration_error(yt, p),
             pooled_Brier=brier_score_loss(yt, p))
    r["pooled_AUC"], r["pooled_AUC_lo"], r["pooled_AUC_hi"] = bootstrap_ci(roc_auc_score, yt, p, n_boot=1000)
    r["within_year_AUC"], r["within_year_AUC_lo"], r["within_year_AUC_hi"], _ = stratified_boot(p)
    if k != "Random forest (raw)":
        r["d_within_vs_RF"], r["d_within_lo"], r["d_within_hi"], r["p_within"] = stratified_boot(p, rf)
        r["d_pooled_vs_RF"], r["d_pooled_lo"], r["d_pooled_hi"], r["p_pooled"] = paired_bootstrap_diff(roc_auc_score, yt, p, rf, n_boot=1000)
    out.append(r)
out = pd.DataFrame(out)
mk = out.p_within.notna(); out.loc[mk, "p_within_holm"] = holm(out.loc[mk, "p_within"].values)
mk = out.p_pooled.notna(); out.loc[mk, "p_pooled_holm"] = holm(out.loc[mk, "p_pooled"].values)
savetab(out, "rev1_scms_calibration_summary")
savetab(pd.DataFrame(temps), "rev1_scms_temperatures")
pd.set_option("display.width", 250)
print(out.round(3).to_string()); print(res.round(3).to_string())
print("total", round(time.time() - t0), "s")
