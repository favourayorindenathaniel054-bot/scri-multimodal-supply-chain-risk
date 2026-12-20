"""Revision 2, analysis 5. Placebo, pre-trend and censoring checks for the chokepoint
interrupted-time-series (ITS) estimates of Layer 3.

(a) In-time placebos: the ITS of exp3 is re-estimated at fictitious event dates 365 and
    180 days before each real event (same specification, +/-120-day window).
(b) Pre-trend check: within the 120 pre-event days only, a fictitious break is placed at
    day -60. A significant 'effect' there signals that the pre-period trend is not stable.
(c) Seasonally differenced ITS: the outcome is log transits minus log transits on the same
    day 364 days earlier (same weekday), which removes annual seasonality.
(d) Size of the test: the ITS is estimated at every 14th day from 2019-07 to 2025-12 for each
    event chokepoint, excluding dates within 180 days of any documented event. The share of
    placebo dates with p < 0.05 estimates the false-positive rate of the HAC test.
(e) Right-censoring: follow-up available for each event, and whether recovery is censored.
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from common import *
from panel import load_chokepoints_daily

warnings.filterwarnings("ignore")
exec(open("exp3_resilience.py").read().split("c = load_chokepoints_daily()")[0].split("t0 = time.time()")[1])
c = load_chokepoints_daily()
piv = c.pivot_table(index="date", columns="portname", values="n_total").sort_index()
END = piv.dropna(how="all").index.max()

def its_fit(y, ev, pre_days=120, post_days=120, lo=None):
    ev = pd.Timestamp(ev)
    lo = ev - pd.Timedelta(days=pre_days) if lo is None else lo
    s = y[(y.index >= lo) & (y.index <= ev + pd.Timedelta(days=post_days))].dropna()
    if len(s) < 60 or (s.index >= ev).sum() < 20 or (s.index < ev).sum() < 20:
        return dict(level_change_pct=np.nan, level_p=np.nan)
    t = (s.index - ev).days.values.astype(float)
    post = (t >= 0).astype(float)
    X = pd.DataFrame({"t": t, "post": post, "t_post": t * post}, index=s.index)
    X = X.join(pd.get_dummies(s.index.dayofweek, prefix="dow", drop_first=True).set_index(s.index).astype(float))
    m = sm.OLS(s.values, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    return dict(level_change_pct=100 * (np.exp(m.params["post"]) - 1), level_p=m.pvalues["post"])

ly = np.log1p(piv)
ly_sd = ly - ly.shift(364)           # seasonally differenced (same weekday, previous year)
rows = []
for name, ev, cps in EVENTS:
    evt = pd.Timestamp(ev)
    for cp in cps:
        r = dict(event=name, date=ev, chokepoint=cp)
        r.update({f"actual_{k}": v for k, v in its_fit(ly[cp], evt).items()})
        r.update({f"placebo365_{k}": v for k, v in its_fit(ly[cp], evt - pd.Timedelta(days=365)).items()})
        r.update({f"placebo180_{k}": v for k, v in its_fit(ly[cp], evt - pd.Timedelta(days=180)).items()})
        # pre-trend: break at day -60 using pre-event data only
        pre = ly[cp][(ly.index < evt)]
        r.update({f"pretrend_{k}": v for k, v in its_fit(pre, evt - pd.Timedelta(days=60), pre_days=60, post_days=59).items()})
        r.update({f"seasdiff_{k}": v for k, v in its_fit(ly_sd[cp], evt).items()})
        fu = (min(END, evt + pd.Timedelta(days=365)) - evt).days
        r["followup_days"] = fu
        r["censored_before_365d"] = fu < 365
        rows.append(r)
T = pd.DataFrame(rows)
savetab(T, "rev5_its_placebo_checks")
cols = ["event", "chokepoint", "actual_level_change_pct", "actual_level_p", "placebo365_level_change_pct",
        "placebo365_level_p", "placebo180_level_p", "pretrend_level_p", "seasdiff_level_change_pct", "seasdiff_level_p",
        "followup_days"]
print(T[cols].round(3).to_string())

# size of the test on event-free dates
EVD = [pd.Timestamp(e) for _, e, _ in EVENTS]
cand = pd.date_range("2019-07-01", "2025-12-31", freq="7D")
cand = [d for d in cand if min(abs((d - e).days) for e in EVD) > 180]
size, PL = [], {}
for cp in sorted({cp for _, _, cps in EVENTS for cp in cps}):
    fits = [its_fit(ly[cp], d) for d in cand]
    ps = np.array([f["level_p"] for f in fits if np.isfinite(f["level_p"])])
    PL[cp] = np.array([f["level_change_pct"] for f in fits if np.isfinite(f["level_p"])])
    size.append(dict(chokepoint=cp, n_placebo_dates=len(ps), share_p_lt_05=(ps < 0.05).mean(),
                     share_p_lt_01=(ps < 0.01).mean()))
size = pd.DataFrame(size)
allp = size.n_placebo_dates.sum()
size.loc[len(size)] = dict(chokepoint="All", n_placebo_dates=allp,
                           share_p_lt_05=(size.share_p_lt_05 * size.n_placebo_dates).sum() / allp,
                           share_p_lt_01=(size.share_p_lt_01 * size.n_placebo_dates).sum() / allp)
savetab(size, "rev5_its_placebo_size")
# placebo-calibrated (permutation-style) p-value: share of event-free dates whose |log level change| is at least as large
lg = lambda x: np.abs(np.log1p(np.asarray(x) / 100))
T["placebo_calibrated_p"] = [(1 + (lg(PL[r.chokepoint]) >= lg(r.actual_level_change_pct)).sum()) / (1 + len(PL[r.chokepoint]))
                             for r in T.itertuples()]
savetab(T, "rev5_its_placebo_checks")
print(T[["event", "chokepoint", "actual_level_change_pct", "actual_level_p", "placebo_calibrated_p"]].round(3).to_string())
print(size.round(3).to_string())
print("data end", END.date())
