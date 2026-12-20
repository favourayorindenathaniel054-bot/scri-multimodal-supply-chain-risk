"""Publication figures drawn from the stored result tables and SHAP matrices (no model refits).
Run after the experiment scripts and shap_export.py. Writes to results/figures/."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import shap
from common import PAL, INK, INK2, GREY, TAB, RESULTS, savefig
from labels import pretty

T = lambda f: pd.read_csv(os.path.join(TAB, f))
SH = os.path.join(RESULTS, "shap")

# ---------------------------------------------------------------- DataCo diagnostics: ablation + heterogeneity
abl = T("exp1_dataco_ablation_summary.csv")
gname = {"service class (mode + derived)": "Service class (mode + derived)", "temporal": "Temporal context",
         "order": "Order attributes", "history": "Historical risk", "macro": "Macro context", "load": "Operational load"}
abl["lab"] = abl.removed.map(gname)
abl = abl.sort_values("dAUC_vs_full_mean", ascending=False)
bym = T("exp1_dataco_by_shipping_mode.csv").sort_values("AUC")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
a1.barh(abl.lab, abl.dAUC_vs_full_mean, xerr=abl.dAUC_vs_full_std, color=PAL[0], height=0.55,
        error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
for yv, (v, s) in enumerate(zip(abl.dAUC_vs_full_mean, abl.dAUC_vs_full_std)):
    a1.text(v - s - 0.004, yv, f"{v:+.3f}", va="center", ha="right", fontsize=7.5, color=INK)
a1.axvline(0, color=INK2, lw=0.8); a1.set_xlim(-0.29, 0.01)
a1.set(xlabel="Change in AUC when the group is removed (mean ± SD, 4 folds)", title="(a) Feature-group ablation, LightGBM (all modalities)")
a2.barh(bym["mode"], bym.AUC, color=PAL[1], height=0.55)
for yv, r in enumerate(bym.itertuples()):
    a2.text(r.AUC + 0.01, yv, f"AUC {r.AUC:.2f}   n = {r.n:,}   late {100 * r.late_rate:.0f}%", va="center", fontsize=7.5, color=INK)
a2.axvline(0.5, color=GREY, lw=0.8, ls="--"); a2.set_xlim(0.4, 1.32); a2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
a2.set(xlabel="AUC of MM-RiskNet within shipping mode (pooled test set)", title="(b) Discrimination within service classes")
fig.tight_layout(); savefig(fig, "fig04_dataco_ablation_heterogeneity")

# ---------------------------------------------------------------- explainability across the four tasks (share of mean |SHAP|)
def share(df, key):
    s = df.groupby(key).mean_abs_shap.sum(); return (100 * s / s.sum()).sort_values()

e1 = T("exp1_dataco_shap_group_importance.csv").set_index("group").mean_abs_shap; e1 = (100 * e1 / e1.sum()).sort_values()
e1.index = e1.index.map(lambda g: {"order": "Order attributes", "history": "Historical risk", "load": "Operational load",
                                   "temporal": "Temporal context", "macro": "Macro context"}[g])
e2 = T("exp2_gscpi_shap_modality_h3.csv").set_index("modality").mean_abs_shap; e2 = (100 * e2 / e2.sum()).sort_values()
e2.index = e2.index.map(lambda g: {"autoregressive": "Autoregressive (GSCPI)", "freight": "Freight", "commodity": "Commodity prices",
                                   "macro": "Macro", "disaster": "Disasters", "uncertainty": "Uncertainty, geopolitics"}.get(g, g))
e3 = T("exp2b_chokepoint_shap_modality.csv").set_index("modality").mean_abs_shap; e3 = (100 * e3 / e3.sum()).sort_values()
e3.index = e3.index.map(lambda g: {"port": "Port and AIS", "news": "News media", "market": "Markets", "geopolitical": "Geopolitical risk",
                                   "calendar": "Calendar, identity", "disaster": "Disasters"}[g])
s5 = T("exp5_scms_shap.csv")
s5["g"] = np.where(s5.feature.str.startswith("hist_"), "Historical risk", np.where(s5.feature.str.startswith("macro_"), "Macro context", "Shipment attributes"))
e4 = share(s5, "g")
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, (ser, ttl, c) in zip(axes, [(e1, "(a) DataCo late delivery", PAL[0]), (e2, "(b) GSCPI forecast, h = 3", PAL[1]),
                                     (e3, "(c) Chokepoint early warning", PAL[3]), (e4, "(d) USAID SCMS late delivery", PAL[2])]):
    ax.barh(ser.index, ser.values, color=c, height=0.58)
    for yv, v in enumerate(ser.values):
        ax.text(v + 1, yv, f"{v:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(0, max(ser.values) * 1.28); ax.set_title(ttl, fontsize=9.5)
    ax.set_xlabel("Share of total mean |SHAP| (%)", fontsize=8); ax.tick_params(axis="y", labelsize=8)
fig.tight_layout(); savefig(fig, "fig05_explainability_by_modality")

# ---------------------------------------------------------------- GSCPI relative RMSE by sub-period
acc = T("exp2_gscpi_accuracy.csv")
models = ["AR(p)", "Factor (AR+PCA)", "Ridge (all)", "Elastic net (all)", "Random forest (all)", "LightGBM (all)",
          "Expert:macro", "Equal-weight experts", "MEF (proposed)"]
mlab = {"Expert:macro": "Macro expert", "Equal-weight experts": "Equal-weight combination", "Factor (AR+PCA)": "Factor (AR + PCs)"}
periods = [("full", "(a) Full period, 2008-2026"), ("2008-2019", "(b) 2008-2019"),
           ("2020-2022 (COVID)", "(c) 2020-2022"), ("2023-2026", "(d) 2023-2026")]
norm = TwoSlopeNorm(vmin=0.7, vcenter=1.0, vmax=1.5)
fig, axes = plt.subplots(1, 4, figsize=(13, 4.4), sharey=True)
for ax, (per, ttl) in zip(axes, periods):
    rm = acc[acc.period == per].pivot(index="model", columns="h", values="RMSE")
    m = (rm / rm.loc["Random walk"]).reindex(models)  # recomputed from RMSEs so labels match Table 5
    im = ax.imshow(m.values, cmap="RdBu_r", norm=norm, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v - 1) > 0.28 else INK,
                    fontweight="bold" if v < 1 else "normal")
    ax.set_xticks(range(4), [f"h={h}" for h in m.columns]); ax.set_yticks(range(len(models)), [mlab.get(x, x) for x in models])
    ax.set_title(ttl, fontsize=9.5); ax.grid(False)
cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01); cb.set_label("RMSE relative to random walk (bold: < 1)", fontsize=8)
savefig(fig, "fig07_gscpi_relative_rmse_periods")

# ---------------------------------------------------------------- resilience map of shocks
ev = T("exp3_chokepoint_event_resilience.csv")
kind = {"COVID-19 pandemic declaration": "Pandemic", "Ever Given blocks Suez Canal": "Accident",
        "Russian invasion of Ukraine": "War and sanctions", "Panama Canal drought transit cap": "Climate",
        "Red Sea crisis: carriers suspend transits": "Geopolitical closure", "Twelve-day Israel-Iran war": "War and sanctions",
        "US-Israel war on Iran, Hormuz crisis": "Geopolitical closure"}
kcol = {"Pandemic": PAL[4], "Accident": PAL[0], "War and sanctions": PAL[6], "Climate": PAL[2], "Geopolitical closure": PAL[7]}
ev["kind"] = ev.event.map(kind)
ev = ev[~((ev.event == "Twelve-day Israel-Iran war"))]  # trough attributable to seasonality, not the event
ev = ev[ev.depth_pct > 1]  # Cape of Good Hope surged rather than dropped
port = T("exp3_port_covid_resilience.csv").dropna(subset=["LPI_latest"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
for k, c in kcol.items():
    s = ev[ev.kind == k]
    a1.scatter(s.depth_pct, s.resilience_index, s=np.where(s.recovered, 46, 70), color=c, edgecolor="white", lw=1.6,
               marker="o", label=k, zorder=3)
    s2 = s[~s.recovered]
    a1.scatter(s2.depth_pct, s2.resilience_index, s=120, facecolor="none", edgecolor=c, lw=1.2, zorder=2)
short = {"Suez Canal": "Suez", "Bab el-Mandeb Strait": "Bab el-Mandeb", "Strait of Hormuz": "Hormuz", "Panama Canal": "Panama",
         "Kerch Strait": "Kerch", "Bosporus Strait": "Bosporus"}
evshort = {"Ever Given blocks Suez Canal": "Ever Given", "Russian invasion of Ukraine": "2022", "Panama Canal drought transit cap": "drought",
           "Red Sea crisis: carriers suspend transits": "Red Sea", "US-Israel war on Iran, Hormuz crisis": "2026"}
OFF = {("Bab el-Mandeb Strait", "Ever Given blocks Suez Canal"): (-6, 7, "right"),
       ("Bab el-Mandeb Strait", "US-Israel war on Iran, Hormuz crisis"): (4, -14, "left"),
       ("Bosporus Strait", "Russian invasion of Ukraine"): (-7, -3, "right"),
       ("Panama Canal", "Panama Canal drought transit cap"): (8, -12, "left"),
       ("Suez Canal", "US-Israel war on Iran, Hormuz crisis"): (6, 3, "left")}
for r in ev[ev.kind != "Pandemic"].itertuples():
    dx, dy, ha = OFF.get((r.chokepoint, r.event), (7, -3 if r.resilience_index > 0.5 else 5, "left"))
    a1.annotate(f"{short.get(r.chokepoint, r.chokepoint)} ({evshort[r.event]})", (r.depth_pct, r.resilience_index),
                fontsize=7, color=INK2, xytext=(dx, dy), textcoords="offset points", ha=ha)
a1.set(xlabel="Depth of disruption (% fall in transits within 180 days)", ylabel="Resilience index $\\mathcal{R}$ (180 days)",
       title="(a) Chokepoint shocks, 2020-2026", xlim=(0, 108), ylim=(0, 1.05))
a1.legend(fontsize=7.5, loc="lower left", frameon=False, title="Shock type (ringed: not recovered)", title_fontsize=7.5)
a2.scatter(port.LPI_latest, port.resilience_index, s=24, color=PAL[0], edgecolor="white", lw=0.6)
for r in port.nlargest(4, "baseline_daily_transits").itertuples():
    a2.annotate(r.port, (r.LPI_latest, r.resilience_index), fontsize=7, color=INK2, xytext=(3, 3), textcoords="offset points")
lp = T("exp3_port_resilience_vs_LPI.csv").set_index("metric").loc["resilience_index"]
a2.set(xlabel="Country Logistics Performance Index", ylabel="Port resilience index (540 days after 11 Mar 2020)",
       title=f"(b) Ports after COVID-19 ($\\rho$ = {lp.spearman_rho:.2f}, p = {lp.p_value:.2f}, n = {int(lp.n_ports)})")
fig.tight_layout(); savefig(fig, "fig10_resilience_map")

# ---------------------------------------------------------------- resource optimisation
kn = T("exp4b_expediting_knapsack.csv")
dp = T("exp4a_delivery_promising.csv")
pol = [("Random", GREY, "-"), ("Highest value", PAL[3], "-"), ("Mode rule", PAL[2], "-"), ("LightGBM (raw)", PAL[4], "-"),
       ("MM-RiskNet (proposed)", PAL[0], "-"), ("Oracle (perfect foresight)", INK, "--")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
for p_, c, ls in pol:
    s = kn[kn.policy == p_]
    a1.plot(100 * s.budget_share, 100 * s.share_of_total_late_penalty, color=c, ls=ls, marker="o", ms=4,
            lw=2.2 if "MM" in p_ else 1.3, label=p_.replace(" (perfect foresight)", ""))
a1.set(xlabel="Weekly expediting budget (% of cost to expedite all orders)", ylabel="Late-delivery penalty avoided (%)",
       title="(a) Budgeted expediting (weekly 0-1 knapsack)", xticks=[5, 10, 20, 30])
a1.legend(fontsize=7.5, frameon=False)
plab = {"Scheduled days (status quo)": "Status quo (scheduled days)", "Global empirical quantile": "Global quantile",
        "Mode-specific empirical quantile": "Mode-specific quantile", "Conditional quantile, LightGBM (proposed)": "Conditional quantile (proposed)"}
pc = [GREY, PAL[3], PAL[2], PAL[0]]
ratios = [1, 3, 9]; w = 0.2
for k, (p_, lab) in enumerate(plab.items()):
    vals = [dp[(dp.cost_ratio_cu_co == r) & (dp.policy == p_)].mean_cost.iloc[0] for r in ratios]
    xs = np.arange(3) + (k - 1.5) * w
    a2.bar(xs, vals, width=w * 0.92, color=pc[k], label=lab)
    for x_, v in zip(xs, vals):
        a2.text(x_, v + 0.12, f"{v:.3f}", ha="center", fontsize=6.3, color=INK, rotation=90)
a2.set_xticks(range(3), [f"$c_u{{:}}c_o$ = {r}:1" for r in ratios])
a2.set(ylabel="Expected cost per order line", title="(b) Delivery promising (newsvendor)", ylim=(0, 10.2))
a2.legend(fontsize=7.5, frameon=False, loc="upper left")
fig.tight_layout(); savefig(fig, "fig13_resource_optimization")

# ---------------------------------------------------------------- readable SHAP beeswarms (supplementary)
for f, out, ttl in [("exp1_dataco.npz", "figS1_dataco_shap", "DataCo LightGBM (all modalities), test fold Oct 2017 - Jan 2018"),
                    ("exp2_gscpi_h3.npz", "figS2_gscpi_shap", "GSCPI LightGBM, h = 3 months, full sample"),
                    ("exp2b_chokepoint.npz", "figS3_chokepoint_shap", "Chokepoint early-warning model, 2025 test fold"),
                    ("exp5_scms.npz", "figS4_scms_shap", "USAID SCMS LightGBM, 2015 test year")]:
    path = os.path.join(SH, f)
    if not os.path.exists(path):
        print("missing", path); continue
    z = np.load(path, allow_pickle=True)
    names = [pretty(c) for c in z["cols"]]
    plt.figure()
    shap.summary_plot(z["sv"], z["X"], feature_names=names, max_display=15, show=False, plot_size=(7.5, 5.2))
    plt.title(ttl, fontsize=10)
    fig = plt.gcf(); savefig(fig, out); plt.close("all")
print("done")
