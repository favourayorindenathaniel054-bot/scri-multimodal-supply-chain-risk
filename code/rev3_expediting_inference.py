"""Revision R3. Uncertainty and significance for the weekly expediting comparisons (Experiment 4B).

The weekly knapsack allocations are re-solved exactly as in Experiment 4, but the avoided
penalty is stored per week and policy. Uncertainty is quantified by a week-level bootstrap
(weeks resampled with replacement, 2,000 draws), which respects the dependence created by
the shared weekly budget. For each budget we report 95% intervals for the share of penalty
avoided and for the value of information (VOI), and paired tests of MM-RiskNet against the
mode rule, LightGBM (raw), LightGBM (all modalities) and value-only targeting, with Holm
adjustment within each budget.
"""
import os, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "exp4_resource_optimization.py")).read()
exec(src[: src.index("rowsB = []")])
weeks = sorted(O.week.unique())
O.to_pickle(os.path.join(RESULTS, "rev3_orders.pkl"))

rows, tests = [], []
N_BOOT = 2000
for frac in [0.05, 0.10, 0.20, 0.30]:
    W = []
    for w in weeks:
        sub = O[O.week == w]; budget = frac * sub.cost.sum()
        rec = dict(week=w, base=float((sub.y * sub.penalty).sum()))
        for pol in POLICIES:
            if pol == "Random":
                v = sub.Random.values * sub.penalty.values.mean()
            elif pol == "Highest value":
                v = sub.penalty.values
            elif pol == "Oracle (perfect foresight)":
                v = sub.y.values * sub.penalty.values
            else:
                v = sub[pol].values * sub.penalty.values
            x = knapsack(v, sub.cost.values, budget)
            rec[pol] = float((x * sub.y.values * sub.penalty.values).sum())
        W.append(rec)
    W = pd.DataFrame(W)
    savetab(W.assign(budget_share=frac), f"rev3_expediting_weekly_{int(frac*100):02d}")
    rng = np.random.default_rng(SEED)
    B = rng.integers(0, len(W), (N_BOOT, len(W)))
    tot = lambda col, ix=None: (W[col].values if ix is None else W[col].values[ix]).sum(axis=-1)
    share = lambda col, ix=None: tot(col, ix) / tot("base", ix)
    voi = lambda col, ix=None: (tot(col, ix) - tot("Random", ix)) / (tot("Oracle (perfect foresight)", ix) - tot("Random", ix))
    for pol in POLICIES:
        sb, vb = share(pol, B), voi(pol, B)
        rows.append(dict(budget_share=frac, policy=pol, share=share(pol), share_lo=np.percentile(sb, 2.5), share_hi=np.percentile(sb, 97.5),
                         VOI=voi(pol), VOI_lo=np.percentile(vb, 2.5), VOI_hi=np.percentile(vb, 97.5)))
    ref = "MM-RiskNet (proposed)"
    tb = []
    for comp in ["Mode rule", "LightGBM (raw)", "LightGBM (full)", "Highest value"]:
        dpt = 100 * (share(ref) - share(comp)); db = 100 * (share(ref, B) - share(comp, B))
        p = max(2 * min((db <= 0).mean(), (db >= 0).mean()), 1 / N_BOOT)
        wins = float(np.mean(W[ref] > W[comp])); ties = float(np.mean(W[ref] == W[comp]))
        tb.append(dict(budget_share=frac, comparison=f"MM-RiskNet minus {comp}", diff_pp=dpt,
                       ci_lo=np.percentile(db, 2.5), ci_hi=np.percentile(db, 97.5), p_boot=p,
                       weeks_better=wins, weeks_tied=ties, n_weeks=len(W)))
    tb = pd.DataFrame(tb); tb["p_holm"] = holm(tb.p_boot.values); tests.append(tb)
    print("budget", frac, flush=True)
R = pd.DataFrame(rows); T = pd.concat(tests)
savetab(R, "rev3_expediting_ci"); savetab(T, "rev3_expediting_tests")
pd.set_option("display.width", 250); print(R.round(4).to_string()); print(T.round(4).to_string())
