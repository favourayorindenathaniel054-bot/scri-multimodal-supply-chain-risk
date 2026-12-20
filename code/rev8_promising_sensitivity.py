"""Revision 2, analysis 8. Delivery promising: does the conditional (multiclass LightGBM)
quantile justify itself over a mode-specific quantile table?

Re-estimates the out-of-sample distribution of shipping days exactly as exp4 and compares,
over cost ratios c_u:c_o in {1, 2, 3, 5, 9, 19}:
  status quo (scheduled days), global quantile, mode-specific quantile table,
  mode x market quantile table (a richer lookup table), and the conditional quantile.
Paired bootstrap (1,000 draws, resampling order lines) for the cost difference between
the conditional quantile and each table; Holm correction across ratios.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from common import *
from dataco_features import build_dataco

warnings.filterwarnings("ignore")
t0 = time.time()
d, X, y, GROUPS, FULL, RAW, CAT = build_dataco()
S = d["Days for shipping (real)"].values.astype(int)
mper = d.od.dt.to_period("M")
FOLDS = [("2017-01", "2017-03"), ("2017-04", "2017-06"), ("2017-07", "2017-09"), ("2017-10", "2018-01")]
LGBP = dict(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, random_state=SEED, n_jobs=3, verbose=-1)
K = S.max() + 1
probS = np.full((len(d), K), np.nan)
test = np.zeros(len(d), bool)
for lo, hi in FOLDS:
    tr = (mper < pd.Period(lo, "M")).values
    te = ((mper >= pd.Period(lo, "M")) & (mper <= pd.Period(hi, "M"))).values
    test |= te
    m = lgb.LGBMClassifier(objective="multiclass", **LGBP).fit(X.loc[tr, FULL], S[tr])
    pr = np.zeros((te.sum(), K)); pr[:, m.classes_] = m.predict_proba(X.loc[te, FULL]); probS[te] = pr
    print("fold", lo, round(time.time() - t0), "s", flush=True)
np.save(os.path.join(RESULTS, "rev8_probS_test.npy"), probS[test])

St = S[test]
trainA = (mper < pd.Period("2017-01", "M")).values
modes = d.loc[test, "Shipping Mode"].values
mk = (d["Shipping Mode"].astype(str) + "|" + d["Market"].astype(str)).values
rows, diffs = [], []
rng = np.random.default_rng(SEED)
BI = rng.integers(0, len(St), size=(1000, len(St)))
for ratio in [1, 2, 3, 5, 9, 19]:
    tau = ratio / (ratio + 1)
    q = {"Scheduled days (status quo)": d.loc[test, "Days for shipment (scheduled)"].values,
         "Global quantile": np.full(len(St), int(np.ceil(np.quantile(S[trainA], tau, method="inverted_cdf"))))}
    mq = pd.Series(S[trainA]).groupby(d.loc[trainA, "Shipping Mode"].values).quantile(tau, interpolation="higher")
    q["Mode-specific quantile table"] = pd.Series(modes).map(mq).values.astype(int)
    mkq = pd.Series(S[trainA]).groupby(mk[trainA]).quantile(tau, interpolation="higher")
    q["Mode x market quantile table"] = pd.Series(mk[test]).map(mkq).fillna(pd.Series(modes).map(mq)).values.astype(int)
    cdf = np.cumsum(probS[test], axis=1)
    q["Conditional quantile, LightGBM"] = np.argmax(cdf >= tau - 1e-12, axis=1)
    C = {k: ratio * np.clip(St - v, 0, None) + np.clip(v - St, 0, None) for k, v in q.items()}
    for k, v in q.items():
        rows.append(dict(ratio=ratio, policy=k, mean_cost=C[k].mean(), on_time=np.mean(St <= v), mean_promise=v.mean()))
    ref = C["Conditional quantile, LightGBM"]
    for k in ["Mode-specific quantile table", "Mode x market quantile table", "Global quantile"]:
        dd = ref - C[k]
        bs = dd[BI].mean(1)
        diffs.append(dict(ratio=ratio, comparison=f"conditional minus {k}", diff=dd.mean(),
                          pct=100 * dd.mean() / C[k].mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                          p=min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()) + 1 / 1000),
                          share_lines_same_promise=np.mean(q["Conditional quantile, LightGBM"] == q[k])))
R, D = pd.DataFrame(rows), pd.DataFrame(diffs)
D["p_holm"] = np.nan
for k, g in D.groupby("comparison"):
    D.loc[g.index, "p_holm"] = holm(g.p.values)
savetab(R, "rev8_promising_costs"); savetab(D, "rev8_promising_tests")
print(R.pivot(index="policy", columns="ratio", values="mean_cost").round(3).to_string())
print(D.round(4).to_string())
print("done", round(time.time() - t0), "s")
