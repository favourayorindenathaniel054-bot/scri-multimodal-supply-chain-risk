"""Experiment 4. Enterprise resource optimisation under predicted disruption risk (DataCo).

(A) Risk-aware delivery promising. A conditional distribution of actual shipping days is
    learned ex ante; the promised lead time is the newsvendor-optimal quantile at critical
    ratio c_u / (c_u + c_o). Realised costs are computed against observed shipping days.
(B) Budget-constrained expediting. Each week the firm can expedite a set of orders whose
    expediting cost fits a budget. A 0-1 knapsack (solved exactly by mixed-integer programming with HiGHS via SciPy)
    selects orders to maximise expected avoided late-delivery penalty, using predicted
    risk. Realised value is computed from observed outcomes (an expedited order that would
    have been late counts as avoided), so no outcome simulation is needed.
All predictions are out-of-sample from the same rolling-origin folds as Experiment 1.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.optimize import milp, LinearConstraint, Bounds
import matplotlib.pyplot as plt
from common import *
from dataco_features import build_dataco

warnings.filterwarnings("ignore")
t0 = time.time()
d, X, y, GROUPS, FULL, RAW, CAT = build_dataco()
S = d["Days for shipping (real)"].values.astype(int)
mper = d.od.dt.to_period("M")
FOLDS = [("2017-01", "2017-03"), ("2017-04", "2017-06"), ("2017-07", "2017-09"), ("2017-10", "2018-01")]
LGBP = dict(n_estimators=500, learning_rate=0.03, num_leaves=63, min_child_samples=50, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, random_state=SEED, n_jobs=4, verbose=-1)

K = S.max() + 1
probS = np.full((len(d), K), np.nan)
p_late = {"LightGBM (raw)": np.full(len(d), np.nan), "LightGBM (full)": np.full(len(d), np.nan)}
test = np.zeros(len(d), bool)
for lo, hi in FOLDS:
    tr = (mper < pd.Period(lo, "M")).values
    te = ((mper >= pd.Period(lo, "M")) & (mper <= pd.Period(hi, "M"))).values
    test |= te
    m = lgb.LGBMClassifier(objective="multiclass", **LGBP).fit(X.loc[tr, FULL], S[tr])
    pr = np.zeros((te.sum(), K)); pr[:, m.classes_] = m.predict_proba(X.loc[te, FULL]); probS[te] = pr
    for name, cols in [("LightGBM (raw)", RAW), ("LightGBM (full)", FULL)]:
        p_late[name][te] = lgb.LGBMClassifier(**LGBP).fit(X.loc[tr, cols], y[tr]).predict_proba(X.loc[te, cols])[:, 1]
    print("fold", lo, round(time.time() - t0), "s", flush=True)
prop_path = os.path.join(RESULTS, "exp1_oof_proposed.npy")
if os.path.exists(prop_path):
    p_late["MM-RiskNet (proposed)"] = np.load(prop_path)

# ------------------------------------------------------------------ (A) delivery promising
def cond_quantile(P, tau):
    cdf = np.cumsum(P, axis=1)
    return np.argmax(cdf >= tau - 1e-12, axis=1)

rowsA, rowsA_diff = [], []
St = S[test]
modes = d.loc[test, "Shipping Mode"].values
trainA = ~test & (mper < pd.Period("2017-01", "M")).values
for ratio in [1, 3, 9]:
    tau = ratio / (ratio + 1)
    cu, co = ratio, 1.0
    q = {}
    q["Scheduled days (status quo)"] = d.loc[test, "Days for shipment (scheduled)"].values
    q["Global empirical quantile"] = np.full(test.sum(), int(np.ceil(np.quantile(S[trainA], tau, method="inverted_cdf"))))
    mq = pd.Series(S[trainA]).groupby(d.loc[trainA, "Shipping Mode"].values).quantile(tau, interpolation="higher")
    q["Mode-specific empirical quantile"] = pd.Series(modes).map(mq).values.astype(int)
    q["Conditional quantile, LightGBM (proposed)"] = cond_quantile(probS[test], tau)
    costs = {}
    for k, qq in q.items():
        c = cu * np.clip(St - qq, 0, None) + co * np.clip(qq - St, 0, None)
        costs[k] = c
        rowsA.append(dict(cost_ratio_cu_co=ratio, critical_fractile=tau, policy=k, mean_cost=c.mean(),
                          on_time_rate=np.mean(St <= qq), mean_promised_days=qq.mean(), mean_days_late_if_late=np.mean((St - qq)[St > qq]) if (St > qq).any() else 0))
    ref = costs["Conditional quantile, LightGBM (proposed)"]
    for k, c in costs.items():
        if "proposed" in k:
            continue
        dd, lo, hi, pv = paired_bootstrap_diff(lambda a, b: np.mean(b), np.zeros(len(c)), ref, c, n_boot=1000)
        rowsA_diff.append(dict(cost_ratio_cu_co=ratio, critical_fractile=tau, comparison=f"proposed minus {k}",
                               mean_cost_difference=dd, ci95_lo=lo, ci95_hi=hi, p_bootstrap=pv))
A = pd.DataFrame(rowsA)
savetab(A, "exp4a_delivery_promising")
savetab(pd.DataFrame(rowsA_diff), "exp4a_delivery_promising_paired_tests")

# ------------------------------------------------------------------ (B) budgeted expediting
D = d.loc[test, ["od", "Order Id", "Order Item Total", "Order Item Quantity", "Shipping Mode"]].copy()
D["y"] = y[test]
D["week"] = D.od.dt.to_period("W-SUN")
# order-level aggregation: an order is late if any item is late (items share a shipment)
for k, v in p_late.items():
    D[k] = v[test]
O = D.groupby("Order Id").agg(week=("week", "first"), value=("Order Item Total", "sum"), qty=("Order Item Quantity", "sum"),
                              mode=("Shipping Mode", "first"), y=("y", "max"),
                              **{k: (k, "max") for k in p_late}).reset_index()
mode_rate = pd.Series(y[~test]).groupby(d.loc[~test, "Shipping Mode"].values).mean()
O["Mode rule"] = O["mode"].map(mode_rate)
# penalty: 20% of order value per late order (goodwill/chargeback); expediting cost: $8 per order + $1.5 per unit
O["penalty"] = 0.20 * O.value
O["cost"] = 8.0 + 1.5 * O.qty
rng = np.random.default_rng(SEED)
O["Random"] = rng.random(len(O))

def knapsack(values, costs, budget):
    """Exact 0-1 knapsack via mixed-integer programming (HiGHS branch-and-bound in SciPy)."""
    n = len(values)
    if n == 0:
        return np.zeros(0, bool)
    res = milp(c=-np.asarray(values, float), integrality=np.ones(n),
               bounds=Bounds(0, 1), constraints=LinearConstraint(np.asarray(costs, float)[None, :], -np.inf, budget),
               options={"time_limit": 20, "mip_rel_gap": 1e-6})
    if res.x is None:
        return np.zeros(n, bool)
    return res.x > 0.5

POLICIES = ["Random", "Highest value", "Mode rule", "LightGBM (raw)", "LightGBM (full)", "MM-RiskNet (proposed)", "Oracle (perfect foresight)"]
rowsB = []
weeks = sorted(O.week.unique())
for frac in [0.05, 0.10, 0.20, 0.30]:
    tot = {p: 0.0 for p in POLICIES}
    for w in weeks:
        sub = O[O.week == w]
        budget = frac * sub.cost.sum()
        for pol in POLICIES:
            if pol == "Random":
                v = sub.Random.values * sub.penalty.values.mean()
            elif pol == "Highest value":
                v = sub.penalty.values
            elif pol == "Oracle (perfect foresight)":
                v = sub.y.values * sub.penalty.values
            else:
                if pol not in sub:
                    continue
                v = sub[pol].values * sub.penalty.values
            x = knapsack(v, sub.cost.values, budget)
            tot[pol] += float((x * sub.y.values * sub.penalty.values).sum())
    base_pen = float((O.y * O.penalty).sum())
    for pol in POLICIES:
        if pol not in O.columns and pol not in ("Highest value", "Oracle (perfect foresight)"):
            continue
        rowsB.append(dict(budget_share=frac, policy=pol, avoided_penalty=tot[pol], share_of_total_late_penalty=tot[pol] / base_pen,
                          value_of_information=(tot[pol] - tot["Random"]) / (tot["Oracle (perfect foresight)"] - tot["Random"])))
    print("budget", frac, round(time.time() - t0), "s", flush=True)
B = pd.DataFrame(rowsB)
savetab(B, "exp4b_expediting_knapsack")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
for i, pol in enumerate([p for p in POLICIES if p in set(B.policy)]):
    s = B[B.policy == pol]
    axes[0].plot(100 * s.budget_share, 100 * s.share_of_total_late_penalty, marker="o", ms=4, color=PAL[i],
                 lw=2.2 if "proposed" in pol else 1.3, label=pol)
axes[0].set(xlabel="Weekly expediting budget (% of cost to expedite all orders)", ylabel="Late-delivery penalty avoided (%)",
            title="(a) Budgeted expediting, weekly 0-1 knapsack")
axes[0].legend(fontsize=6.5)
r9 = A[A.cost_ratio_cu_co == 3]
axes[1].barh(r9.policy, r9.mean_cost, color=[PAL[3], GREY, PAL[2], PAL[0]][: len(r9)], height=0.55)
for yy, (cst, ot) in enumerate(zip(r9.mean_cost, r9.on_time_rate)):
    axes[1].text(cst, yy, f"  {cst:.2f}  (on-time {100 * ot:.0f}%)", va="center", fontsize=7, color=INK)
axes[1].set(xlabel="Mean cost per order line (c_u = 3, c_o = 1)", title="(b) Delivery promising, newsvendor quantile")
axes[1].set_xlim(0, r9.mean_cost.max() * 1.6)
fig.tight_layout()
savefig(fig, "fig15_resource_optimization")
print(A.round(4).to_string()); print(B.round(4).to_string())
print("total", round(time.time() - t0), "s")
