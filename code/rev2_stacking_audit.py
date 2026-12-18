"""Revision R2. Audit of the MM-RiskNet deployment protocol on DataCo (reviewer comment on Section 4.1).

In the original specification the meta-learner and isotonic calibrator are fitted on
segment B using level-0 models trained on segment A, but the deployed level-0 models are
refitted on A u B. The deployed score distribution can therefore differ from the one the
calibrator was fitted on. This script compares, on the same four rolling-origin folds:
  (a) original      : calibrate on B with A-models, deploy refitted (A u B) level-0 models
  (b) no refit      : deploy the A-trained level-0 models, so fitting and deployment match exactly
  (c) cross-fitted  : meta-learner and calibrator fitted on time-ordered out-of-fold level-0
                      predictions (expanding blocks within the training window), then deployed
                      with level-0 models refitted on the full window
Reported: fold AUC, Brier, ECE and pooled paired tests against (a) and LightGBM (all modalities).
"""
import os, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "exp1_dataco_detection.py")).read()
exec(src[: src.index('MODELS = ["Majority"')])

lgt = lambda z: np.log(np.clip(z, 1e-6, 1 - 1e-6) / (1 - np.clip(z, 1e-6, 1 - 1e-6)))
LR_COLS = [c for c in FULL if c not in ("Order Country", "Customer Country", "Customer State")]

def lv0(Xa, ya, Xb):
    pl, _ = fit_lgb(Xa[FULL], ya, Xb[FULL])
    return np.column_stack([pl, fit_xgb(Xa[FULL], ya, Xb[FULL]), fit_lr(Xa, ya, Xb, LR_COLS)])

def stack(Xtr, ytr, Xte):
    n = len(Xtr); cut = int(n * 0.8)
    A, B, ya, yb = Xtr.iloc[:cut], Xtr.iloc[cut:], ytr[:cut], ytr[cut:]
    # level-0 on A, predicting B and test
    pl, _ = fit_lgb(A[FULL], ya, pd.concat([B[FULL], Xte[FULL]]))
    px = fit_xgb(A[FULL], ya, pd.concat([B[FULL], Xte[FULL]]))
    pr = fit_lr(A, ya, pd.concat([B, Xte]), LR_COLS)
    Z = np.column_stack([pl, px, pr]); zb, zt_A = Z[:len(B)], Z[len(B):]
    meta = LogisticRegression(max_iter=1000).fit(lgt(zb), yb)
    iso = IsotonicRegression(out_of_bounds="clip").fit(meta.predict_proba(lgt(zb))[:, 1], yb)
    zt_full = lv0(Xtr, ytr, Xte)
    out = {"(a) Original (refit level-0)": iso.predict(meta.predict_proba(lgt(zt_full))[:, 1]),
           "(b) No refit (A-trained level-0)": iso.predict(meta.predict_proba(lgt(zt_A))[:, 1])}
    # (c) cross-fitted: expanding blocks over the last 40% of the window, each predicted by models fitted on all earlier data
    edges = [int(n * f) for f in (0.6, 0.7, 0.8, 0.9, 1.0)]
    Zc, yc = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        Zc.append(lv0(Xtr.iloc[:lo], ytr[:lo], Xtr.iloc[lo:hi])); yc.append(ytr[lo:hi])
    Zc, yc = np.vstack(Zc), np.concatenate(yc)
    half = len(yc) // 2  # meta-learner on the earlier half, calibrator on the later half (both out-of-fold)
    meta_c = LogisticRegression(max_iter=1000).fit(lgt(Zc[:half]), yc[:half])
    iso_c = IsotonicRegression(out_of_bounds="clip").fit(meta_c.predict_proba(lgt(Zc[half:]))[:, 1], yc[half:])
    out["(c) Cross-fitted meta and calibrator"] = iso_c.predict(meta_c.predict_proba(lgt(zt_full))[:, 1])
    out["LightGBM (all modalities)"] = zt_full[:, 0]
    return {k: np.clip(v, 1e-4, 1 - 1e-4) for k, v in out.items()}

KEYS = ["(a) Original (refit level-0)", "(b) No refit (A-trained level-0)", "(c) Cross-fitted meta and calibrator", "LightGBM (all modalities)"]
oof = {k: np.full(len(d), np.nan) for k in KEYS}
rows, mask = [], np.zeros(len(d), bool)
for fname, lo, hi in FOLDS:
    tr, te = split(lo, hi); mask |= te
    P = stack(X[tr], y[tr], X[te])
    for k, p in P.items():
        oof[k][te] = p
        rows.append(dict(fold=fname, model=k, AUC=roc_auc_score(y[te], p), Brier=brier_score_loss(y[te], p),
                         ECE=expected_calibration_error(y[te], p), Accuracy=accuracy_score(y[te], (p >= .5).astype(int))))
    print(fname, round(time.time() - t0), "s", flush=True)
res = pd.DataFrame(rows); savetab(res, "rev2_stacking_audit_folds")
yt = y[mask]; ref = oof[KEYS[0]][mask]
summ = res.groupby("model")[["AUC", "Brier", "ECE", "Accuracy"]].agg(["mean", "std"]); summ.columns = [f"{a}_{b}" for a, b in summ.columns]
summ = summ.reindex(KEYS).reset_index()
for k in KEYS:
    p = oof[k][mask]
    summ.loc[summ.model == k, "pooled_AUC"] = roc_auc_score(yt, p)
    summ.loc[summ.model == k, "pooled_ECE"] = expected_calibration_error(yt, p)
    if k != KEYS[0]:
        dd, lo, hi, pv = paired_bootstrap_diff(roc_auc_score, yt, p, ref, n_boot=500)
        summ.loc[summ.model == k, ["dAUC_vs_original", "dAUC_lo", "dAUC_hi", "p_boot"]] = [dd, lo, hi, pv]
savetab(summ, "rev2_stacking_audit_summary")
pd.set_option("display.width", 250); print(summ.round(4).to_string()); print("total", round(time.time() - t0), "s")
