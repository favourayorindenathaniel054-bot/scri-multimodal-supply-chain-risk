"""Experiment 3. Disruption resilience and recovery analysis.

(a) Event studies on IMF PortWatch chokepoint transits around documented shocks, with
    resilience-triangle metrics and interrupted-time-series (segmented) regressions.
(b) Port-level COVID-19 resilience for the top-60 ports and its association with the
    World Bank Logistics Performance Index.
(c) Regime structure of systemic pressure: two-state Markov-switching model for GSCPI,
    episode recovery half-lives.
(d) Propagation to enterprise resources: local projections of US manufacturing output,
    prices and inventories on GSCPI shocks, and of GSCPI on geopolitical-risk shocks.
"""
import os, time, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
from common import *
from panel import load_gscpi, load_chokepoints_daily, load_uncertainty_monthly

warnings.filterwarnings("ignore")
t0 = time.time()

EVENTS = [
    ("COVID-19 pandemic declaration", "2020-03-11", ["Malacca Strait", "Suez Canal", "Panama Canal", "Gibraltar Strait", "Taiwan Strait", "Korea Strait", "Dover Strait"]),
    ("Ever Given blocks Suez Canal", "2021-03-23", ["Suez Canal", "Bab el-Mandeb Strait"]),
    ("Russian invasion of Ukraine", "2022-02-24", ["Kerch Strait", "Bosporus Strait"]),
    ("Panama Canal drought transit cap", "2023-07-30", ["Panama Canal"]),
    ("Red Sea crisis: carriers suspend transits", "2023-12-15", ["Bab el-Mandeb Strait", "Suez Canal", "Cape of Good Hope"]),
    ("Twelve-day Israel-Iran war", "2025-06-13", ["Strait of Hormuz"]),
    ("US-Israel war on Iran, Hormuz crisis", "2026-02-28", ["Strait of Hormuz", "Bab el-Mandeb Strait", "Suez Canal"]),
]
c = load_chokepoints_daily()
piv = c.pivot_table(index="date", columns="portname", values="n_total").sort_index()
ma7 = piv.rolling(7, min_periods=5).mean()

def resilience_metrics(series, ev, pre_days=56, horizon=365, rec_level=0.95, sustain=14, trough_window=180):
    s = series.dropna()
    ev = pd.Timestamp(ev)
    pre = s[(s.index < ev) & (s.index >= ev - pd.Timedelta(days=pre_days))]
    q0 = pre.median()
    post = s[(s.index >= ev) & (s.index <= ev + pd.Timedelta(days=horizon))]
    Q = post / q0
    Qw = Q[Q.index <= ev + pd.Timedelta(days=trough_window)]
    trough_day = Qw.idxmin()
    depth = 1 - Qw.min()
    peak_up = Q.max() - 1
    rec = None
    after = Q[Q.index >= trough_day]
    ok = (after >= rec_level).astype(int)
    run = ok.groupby((ok != ok.shift()).cumsum()).transform("size") * ok
    hit = run[run >= sustain]
    if len(hit):
        rec = hit.index[0]
    end = rec if rec is not None else Q.index[-1]
    deficit = (1 - Q[Q.index <= end]).clip(lower=0)
    loss = deficit.sum()  # performance-loss area (days x fraction)
    R = 1 - (1 - Qw).clip(lower=0).mean()  # Bruneau-type resilience index over the trough window
    censored_days = (Q.index[-1] - ev).days
    return dict(baseline_daily_transits=q0, depth_pct=100 * depth, surge_pct=100 * peak_up,
                days_to_trough=(trough_day - ev).days, recovered=rec is not None,
                days_to_recovery=(rec - ev).days if rec is not None else np.nan,
                resilience_loss_area=loss, resilience_index=R,
                mean_ratio_90d=Q[Q.index <= ev + pd.Timedelta(days=90)].mean(), followup_days=censored_days)

def its(series, ev, pre_days=120, post_days=120):
    """Segmented regression with day-of-week dummies and Newey-West (14 lags) errors."""
    ev = pd.Timestamp(ev)
    s = series[(series.index >= ev - pd.Timedelta(days=pre_days)) & (series.index <= ev + pd.Timedelta(days=post_days))].dropna()
    t = (s.index - ev).days.values.astype(float)
    post = (t >= 0).astype(float)
    Xd = pd.DataFrame({"t": t, "post": post, "t_post": t * post}, index=s.index)
    Xd = Xd.join(pd.get_dummies(s.index.dayofweek, prefix="dow", drop_first=True).set_index(s.index).astype(float))
    m = sm.OLS(np.log1p(s.values), sm.add_constant(Xd)).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    return dict(level_change_pct=100 * (np.exp(m.params["post"]) - 1), level_p=m.pvalues["post"],
                slope_change_pct_per_30d=100 * (np.exp(30 * m.params["t_post"]) - 1), slope_p=m.pvalues["t_post"],
                welch_t=stats.ttest_ind(s[t >= 0][:90], s[(t < 0)][-90:], equal_var=False).statistic,
                welch_p=stats.ttest_ind(s[t >= 0][:90], s[(t < 0)][-90:], equal_var=False).pvalue)

rows = []
for name, ev, cps in EVENTS:
    for cp in cps:
        r = dict(event=name, date=ev, chokepoint=cp)
        r.update(resilience_metrics(ma7[cp], ev)); r.update(its(piv[cp], ev))
        rows.append(r)
ev_tab = pd.DataFrame(rows)
savetab(ev_tab, "exp3_chokepoint_event_resilience")

# colour follows the chokepoint, not its position in a panel
CP_COL = {"Suez Canal": PAL[0], "Bab el-Mandeb Strait": PAL[1], "Panama Canal": PAL[2], "Strait of Hormuz": PAL[3],
          "Malacca Strait": PAL[4], "Kerch Strait": PAL[5], "Bosporus Strait": PAL[6], "Cape of Good Hope": PAL[7]}
SHOW = {"COVID-19 pandemic declaration": ["Suez Canal", "Panama Canal", "Malacca Strait"]}
fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
for ax, (name, ev, cps) in zip(axes.ravel(), EVENTS):
    evt = pd.Timestamp(ev)
    for cp in SHOW.get(name, cps)[:3]:
        s = ma7[cp][(ma7.index >= evt - pd.Timedelta(days=90)) & (ma7.index <= evt + pd.Timedelta(days=300))]
        q0 = ma7[cp][(ma7.index < evt) & (ma7.index >= evt - pd.Timedelta(days=56))].median()
        ax.plot((s.index - evt).days, s / q0, color=CP_COL.get(cp, GREY), lw=1.3, label=cp)
    ax.axvline(0, color=INK2, lw=0.8); ax.axhline(1, color=GREY, lw=0.6, ls="--")
    ax.set_title(f"{name}\n({ev})", fontsize=8.5); ax.set_xlabel("Days from event", fontsize=8)
    ax.set_xlim(-90, 300)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False, handlelength=1.4)
axes[0, 0].set_ylabel("Transits / pre-event median"); axes[1, 0].set_ylabel("Transits / pre-event median")
for ax in axes.ravel()[len(EVENTS):]:
    ax.axis("off")
fig.tight_layout(h_pad=2.2)
savefig(fig, "fig11_event_studies_chokepoints")

# ---------------- (b) port-level COVID resilience and logistics performance
p = pd.read_csv(os.path.join(DATA, "portwatch/Daily_Ports_Data_top60.csv"), parse_dates=["date"])
pp = p.pivot_table(index="date", columns="portname", values="portcalls").sort_index().rolling(7, min_periods=5).mean()
iso = p.groupby("portname").ISO3.first()
lpi = pd.read_csv(os.path.join(DATA, "worldbank/LP.LPI.OVRL.XQ.csv"))
lcol = [c for c in lpi.columns if "iso" in c.lower() or "code" in c.lower()]
print("LPI columns", lpi.columns.tolist()[:10])
prow = []
for port in pp.columns:
    m = resilience_metrics(pp[port], "2020-03-11", horizon=540)
    m.update(port=port, ISO3=iso[port])
    prow.append(m)
port_tab = pd.DataFrame(prow)
lpi_c = lpi.dropna(subset=["value"]).sort_values("year").groupby("iso3").value.last()
port_tab["LPI_latest"] = port_tab.ISO3.map(lpi_c)
savetab(port_tab, "exp3_port_covid_resilience")
assoc = []
for metric in ["depth_pct", "days_to_recovery", "resilience_index", "resilience_loss_area"]:
    sub = port_tab.dropna(subset=["LPI_latest", metric])
    rho, pv = stats.spearmanr(sub.LPI_latest, sub[metric])
    assoc.append(dict(metric=metric, n_ports=len(sub), spearman_rho=rho, p_value=pv))
assoc = pd.DataFrame(assoc); savetab(assoc, "exp3_port_resilience_vs_LPI"); print(assoc)
fig, ax = plt.subplots(figsize=(4.8, 3.8))
sub = port_tab.dropna(subset=["LPI_latest"])
ax.scatter(sub.LPI_latest, sub.resilience_index, s=22, color=PAL[0], edgecolor="white", lw=0.6)
for _, r in sub.nlargest(4, "baseline_daily_transits").iterrows():
    ax.annotate(r.port, (r.LPI_latest, r.resilience_index), fontsize=6.5, color=INK2, xytext=(3, 3), textcoords="offset points")
ax.set(xlabel="Country Logistics Performance Index (latest)", ylabel="Port resilience index, 540 days after 11 Mar 2020",
       title=f"Port resilience vs logistics performance (Spearman $\\rho$ = {assoc.iloc[2].spearman_rho:.2f}, n = {len(sub)})")
ax.title.set_fontsize(8.5)
savefig(fig, "fig14_port_resilience_lpi")
print(port_tab.describe().round(2).to_string())

# ---------------- (c) Markov-switching regimes for GSCPI
g = load_gscpi()
gs = g.copy(); gs.index = gs.index.to_timestamp()
ms = sm.tsa.MarkovRegression(gs, k_regimes=2, trend="c", switching_variance=True).fit(search_reps=20)
hi = int(np.argmax(ms.params[[f"const[{i}]" for i in range(2)]].values))
probs = ms.smoothed_marginal_probabilities[hi]
P_ = ms.regime_transition
p_stay_hi = ms.params[f"p[{hi}->{hi}]"] if f"p[{hi}->{hi}]" in ms.params else 1 - ms.params[f"p[{hi}->{1 - hi}]"] if f"p[{hi}->{1-hi}]" in ms.params else np.nan
dur = ms.expected_durations
ms_tab = pd.DataFrame({"regime": ["low pressure", "high pressure"],
                       "mean": [ms.params[f"const[{1 - hi}]"], ms.params[f"const[{hi}]"]],
                       "variance": [ms.params[f"sigma2[{1 - hi}]"], ms.params[f"sigma2[{hi}]"]],
                       "expected_duration_months": [dur[1 - hi], dur[hi]],
                       "share_of_months": [(probs < 0.5).mean(), (probs >= 0.5).mean()]})
ms_tab["loglik"] = ms.llf; ms_tab["aic"] = ms.aic
savetab(ms_tab, "exp3_gscpi_markov_switching")

# episodes above 1 SD and recovery half-life (AR(1) decay fitted on the post-peak path)
ep = []
above = (g > 1.0)
grp = (above != above.shift()).cumsum()
for _, blk in g[above].groupby(grp[above]):
    if len(blk) < 2:
        continue
    pk = blk.idxmax()
    path = g[pk:][: 36]
    end_i = np.argmax(path.values < 0.0) if (path.values < 0.0).any() else None
    seg = path[: end_i + 1] if end_i else path
    if len(seg) >= 4:
        rho = sm.OLS(seg.values[1:], seg.values[:-1]).fit().params[0]
        hl = np.log(0.5) / np.log(rho) if 0 < rho < 1 else np.nan
    else:
        hl = np.nan
    ep.append(dict(start=str(blk.index[0]), end=str(blk.index[-1]), months_above_1sd=len(blk), peak_month=str(pk),
                   peak_value=blk.max(), months_peak_to_below_zero=int(end_i) if end_i else np.nan, half_life_months=hl))
savetab(pd.DataFrame(ep), "exp3_gscpi_episodes")

fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(gs.index, gs.values, color=INK, lw=1.2)
axes[0].fill_between(gs.index, gs.min(), gs.max(), where=probs.values >= 0.5, color=PAL[7], alpha=0.12, lw=0, label="High-pressure regime (P > 0.5)")
axes[0].axhline(0, color=GREY, lw=0.6); axes[0].set_ylabel("GSCPI (SD)"); axes[0].legend(fontsize=7, loc="upper left")
axes[0].set_title("(a) Global Supply Chain Pressure Index and Markov-switching regimes")
axes[1].plot(gs.index, probs.values, color=PAL[7], lw=1.2); axes[1].set_ylabel("P(high regime)")
axes[1].set_title("(b) Smoothed high-pressure regime probability"); axes[1].set_ylim(0, 1)
savefig(fig, "fig12_gscpi_regimes")

# ---------------- (d) local projections
fred = pd.read_csv(os.path.join(DATA, "fred/merged_monthly.csv"), parse_dates=["date"])
fred["m"] = fred.date.dt.to_period("M"); fred = fred.set_index("m")
unc = load_uncertainty_monthly()
L = pd.DataFrame({"gscpi": g, "ipman": 100 * np.log(fred.IPMAN), "ppi": 100 * np.log(fred.PPIACO),
                  "cpi": 100 * np.log(fred.CPIAUCSL), "isratio": fred.ISRATIO, "manemp": 100 * np.log(fred.MANEMP),
                  "gpr": np.log(unc.GPR)}).loc["1998-01":"2026-10"]

def local_projection(resp, shock, H=24, p=3, controls=("gscpi", "ipman", "ppi")):
    out = []
    for h in range(H + 1):
        yh = L[resp].shift(-h) - L[resp].shift(1)
        X = pd.DataFrame({"shock": L[shock]})
        for c in set(controls) | {resp}:
            for k in range(1, p + 1):
                X[f"{c}_l{k}"] = L[c].shift(k)
        D = pd.concat([yh.rename("y"), X], axis=1).dropna()
        m = sm.OLS(D.y, sm.add_constant(D.drop(columns="y"))).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1})
        sd = L[shock].std() if shock != "gscpi" else 1.0
        out.append(dict(response=resp, shock=shock, h=h, beta=m.params["shock"] * sd, se=m.bse["shock"] * sd,
                        lo90=(m.params["shock"] - 1.645 * m.bse["shock"]) * sd, hi90=(m.params["shock"] + 1.645 * m.bse["shock"]) * sd,
                        p=m.pvalues["shock"], n=int(m.nobs)))
    return out
lp = []
for r in ["ipman", "ppi", "cpi", "isratio", "manemp"]:
    lp += local_projection(r, "gscpi")
lp += local_projection("gscpi", "gpr", controls=("gscpi", "gpr", "ipman"))
lp = pd.DataFrame(lp)
savetab(lp, "exp3_local_projections")
labels = {"ppi": "(a) Producer prices, % (PPI)", "cpi": "(b) Consumer prices, % (CPI)", "ipman": "(c) Manufacturing output, %",
          "manemp": "(d) Manufacturing employment, %", "isratio": "(e) Inventory-to-sales ratio, level"}
fig, axes = plt.subplots(2, 3, figsize=(10, 5.4))
for ax, (k, lab) in zip(axes.ravel(), list(labels.items()) + [("gscpi_gpr", "(f) GSCPI (SD) after a 1 SD geopolitical-risk shock")]):
    s = lp[(lp.response == k) & (lp.shock == "gscpi")] if k != "gscpi_gpr" else lp[lp.shock == "gpr"]
    ax.fill_between(s.h, s.lo90, s.hi90, color=PAL[0], alpha=0.18, lw=0)
    ax.plot(s.h, s.beta, color=PAL[0], lw=1.6); ax.axhline(0, color=INK2, lw=0.7)
    ax.set_title(lab, fontsize=8.5); ax.set_xlabel("Months after shock", fontsize=8)
fig.suptitle("Local projections: responses to a one-standard-deviation GSCPI shock, panels (a)-(e); 90% HAC bands", fontsize=10)
fig.tight_layout()
savefig(fig, "fig13_local_projections")

print(ev_tab[["event", "chokepoint", "depth_pct", "surge_pct", "days_to_trough", "days_to_recovery", "resilience_index", "level_change_pct", "level_p"]].round(3).to_string())
print(ms_tab.round(3).to_string()); print(pd.DataFrame(ep).round(2).to_string())
print(lp[lp.h.isin([0, 6, 12, 18, 24])].round(3).to_string())
print("total", round(time.time() - t0), "s")
