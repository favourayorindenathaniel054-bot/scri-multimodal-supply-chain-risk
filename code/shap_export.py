"""Re-create the SHAP matrices of Exp 1 (last DataCo fold) and Exp 2 (GSCPI, h = 3) with the
same data, parameters and seeds as the experiment scripts, and store them in results/shap/ so
that publication figures can be drawn with readable labels without rerunning the experiments.
The stored mean |SHAP| values are checked against the tables written by the experiments."""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import shap
from common import SEED, RESULTS, TAB

OUT = os.path.join(RESULTS, "shap"); os.makedirs(OUT, exist_ok=True)


def check(name, cols, sv, table):
    ref = pd.read_csv(os.path.join(TAB, table)).set_index("feature").mean_abs_shap
    new = pd.Series(np.abs(sv).mean(0), index=cols)
    print(name, "max |difference| vs stored table:", float((new - ref.reindex(cols)).abs().max()))


# ---------------- Exp 1: DataCo, LightGBM (full) fitted on data before 2017-10
from dataco_features import build_dataco
d, X, y, GROUPS, FULL, RAW, CAT = build_dataco()
mper = d.od.dt.to_period("M")
tr = (mper < pd.Period("2017-10", "M")).values
te = ((mper >= pd.Period("2017-10", "M")) & (mper <= pd.Period("2018-01", "M"))).values
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, n_jobs=4, verbose=-1)
m = lgb.LGBMClassifier(**LGB_PARAMS).fit(X[tr][FULL], y[tr])
Xs = X[te][FULL].sample(4000, random_state=SEED)
sv = shap.TreeExplainer(m).shap_values(Xs); sv = sv[1] if isinstance(sv, list) else sv
Xc = Xs.copy()
for c in Xc.columns:
    if str(Xc[c].dtype) == "category":
        Xc[c] = Xc[c].cat.codes
np.savez_compressed(os.path.join(OUT, "exp1_dataco.npz"), sv=sv, X=Xc.values.astype(float), cols=np.array(FULL),
                    groups=np.array([next(g for g, cs in GROUPS.items() if c in cs) for c in FULL]))
check("exp1", FULL, sv, "exp1_dataco_shap_importance.csv")

# ---------------- Exp 2: GSCPI LightGBM, h = 3, full sample
from panel import build_monthly_panel
P, FEATS = build_monthly_panel(); ALL = sum(FEATS.values(), [])
idx = P.index; h = 3
trn = idx[(idx >= pd.Period("1998-06", "M")) & (idx <= idx[-1 - h])]
LGBP = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, random_state=SEED, n_jobs=1, verbose=-1)
mdl = lgb.LGBMRegressor(**LGBP).fit(P.loc[trn, ALL], P["GSCPI"].shift(-h).loc[trn].values)
sv = shap.TreeExplainer(mdl).shap_values(P.loc[trn, ALL])
np.savez_compressed(os.path.join(OUT, "exp2_gscpi_h3.npz"), sv=sv, X=P.loc[trn, ALL].values.astype(float), cols=np.array(ALL),
                    groups=np.array([next(g for g, cs in FEATS.items() if c in cs) for c in ALL]))
check("exp2", ALL, sv, "exp2_gscpi_shap_h3.csv")
