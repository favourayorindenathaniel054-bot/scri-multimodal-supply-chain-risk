"""Revision 2, analysis 6. Sensitivity of the Layer 4 results to the stylized cost parameters.

(B) Expediting. The baseline assumes an expediting cost of $8 + $1.5 per unit and a late
    penalty of 20% of order value. Because the weekly budget is a share of the cost of
    expediting every order, a common rescaling of all costs, or of all penalties, leaves
    the knapsack solution unchanged (the objective and constraint are scaled by a
    constant). What can change the ranking of policies is the *shape* of the cost and
    penalty functions, so we vary those: fixed-cost-heavy, unit-cost-heavy, fixed-only and
    unit-only expediting costs; flat and concave (square-root) penalties. Budgets of 5, 10,
    20, 30 and 50 percent. Week-level bootstrap (2,000 draws) for the margin over the mode
    rule and over LightGBM with all modalities.
(A) Delivery promising. Extended grid of cost ratios c_u:c_o in {1, 2, 3, 5, 9, 19}; the
    conditional-quantile policy (multiclass LightGBM) is compared with the mode-specific
    quantile table by paired bootstrap of the order-line cost difference.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from common import *

warnings.filterwarnings("ignore")
t0 = time.time()
O = pd.read_pickle(os.path.join(RESULTS, "rev3_orders.pkl"))
weeks = sorted(O.week.unique())
POL = ["Random", "Highest value", "Mode rule", "LightGBM (raw)", "LightGBM (full)", "MM-RiskNet (proposed)", "Oracle (perfect foresight)"]

def knapsack(values, costs, budget):
    n = len(values)
    res = milp(c=-np.asarray(values, float), integrality=np.ones(n), bounds=Bounds(0, 1),
               constraints=LinearConstraint(np.asarray(costs, float)[None, :], -np.inf, budget),
               options={"time_limit": 20, "mip_rel_gap": 1e-6})
    return np.zeros(n, bool) if res.x is None else res.x > 0.5

COSTS = {"baseline: 8 + 1.5u": (8, 1.5), "fixed-heavy: 16 + 1.5u": (16, 1.5), "fixed-light: 4 + 1.5u": (4, 1.5),
         "unit-heavy: 8 + 3u": (8, 3.0), "unit-light: 8 + 0.75u": (8, 0.75), "fixed only: 8": (8, 0.0),
         "unit only: 1.5u": (0, 1.5)}
PENS = {"20% of value (baseline)": lambda v: 0.2 * v, "flat $20 per order": lambda v: np.full(len(v), 20.0),
        "concave: 2*sqrt(value)": lambda v: 2.0 * np.sqrt(v)}
SETTINGS = [(c, "20% of value (baseline)") for c in COSTS] + [("baseline: 8 + 1.5u", p) for p in list(PENS)[1:]]
BUDGETS = [0.05, 0.10, 0.20, 0.30, 0.50]
rng = np.random.default_rng(SEED)
rows, weekly = [], []
for cname, pname in SETTINGS:
    a, b = COSTS[cname]
    cost = a + b * O.qty.values
    pen = PENS[pname](O.value.values)
    for frac in BUDGETS:
        W = {p: np.zeros(len(weeks)) for p in POL}
        for i, w in enumerate(weeks):
            m = (O.week == w).values
            cs, ps, yy = cost[m], pen[m], O.y.values[m]
            budget = frac * cs.sum()
            for pol in POL:
                if pol == "Random":
                    v = O.Random.values[m] * ps.mean()
                elif pol == "Highest value":
                    v = ps
                elif pol == "Oracle (perfect foresight)":
                    v = yy * ps
                else:
                    v = O[pol].values[m] * ps
                x = knapsack(v, cs, budget)
                W[pol][i] = float((x * yy * ps).sum())
        tot = {p: W[p].sum() for p in POL}
        base_pen = float((O.y.values * pen).sum())
        # week bootstrap
        B = rng.integers(0, len(weeks), size=(2000, len(weeks)))
        def boot_diff(p1, p2):
            d = (W[p1][B].sum(1) - W[p2][B].sum(1)) / np.array([(O.y.values * pen)[np.isin(O.week.values, np.array(weeks)[bb])].sum() for bb in B[:0]] or [base_pen])
            return d
        # resampled penalty pools per draw (vectorised through weekly pools)
        pool_w = np.array([(O.y.values[(O.week == w).values] * pen[(O.week == w).values]).sum() for w in weeks])
        pool = pool_w[B].sum(1)
        r = dict(cost_shape=cname, penalty=pname, budget_share=frac)
        for p in POL:
            r[f"share_{p}"] = tot[p] / base_pen
        voi = lambda p, idx=None: ((W[p] - W["Random"]).sum() / (W["Oracle (perfect foresight)"] - W["Random"]).sum())
        r["VOI_MM"] = voi("MM-RiskNet (proposed)"); r["VOI_mode"] = voi("Mode rule"); r["VOI_LGBMfull"] = voi("LightGBM (full)")
        for ref, tag in [("Mode rule", "mode"), ("LightGBM (full)", "lgbmfull")]:
            dd = 100 * (W["MM-RiskNet (proposed)"][B].sum(1) - W[ref][B].sum(1)) / pool
            r[f"MM_minus_{tag}_pp"] = 100 * (tot["MM-RiskNet (proposed)"] - tot[ref]) / base_pen
            r[f"MM_minus_{tag}_lo"], r[f"MM_minus_{tag}_hi"] = np.percentile(dd, [2.5, 97.5])
            r[f"MM_minus_{tag}_p"] = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()) + 1 / 2000)
        rows.append(r)
    print(cname, "|", pname, round(time.time() - t0), "s", flush=True)
R = pd.DataFrame(rows)
R["MM_minus_mode_pHolm"] = holm(R.MM_minus_mode_p.values)
R["MM_minus_lgbmfull_pHolm"] = holm(R.MM_minus_lgbmfull_p.values)
savetab(R, "rev6_expediting_sensitivity")
print(R[["cost_shape", "penalty", "budget_share", "VOI_MM", "VOI_mode", "VOI_LGBMfull", "MM_minus_mode_pp", "MM_minus_mode_lo",
         "MM_minus_mode_hi", "MM_minus_mode_pHolm", "MM_minus_lgbmfull_pp", "MM_minus_lgbmfull_pHolm"]].round(3).to_string())
print("done", round(time.time() - t0), "s")
