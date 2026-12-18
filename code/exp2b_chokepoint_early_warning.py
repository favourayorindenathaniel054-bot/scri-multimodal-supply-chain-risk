"""Experiment 2b. Multimodal early warning of maritime chokepoint disruptions (weekly panel).

Unit: chokepoint x ISO week, 2019-2025 (GDELT news coverage ends in 2025). Chokepoints with
fewer than 10 transits per day on average are excluded because their weekly counts are
too sparse to define a disruption reliably.

Target: a disruption onset in the next four weeks, i.e. in any of weeks w+1..w+4 the
weekly transit count falls below 75% of the chokepoint's trailing 26-week median
measured at week w, while week w itself is not disrupted.
"""
import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_recall_curve
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt
from common import *
from panel import load_chokepoints_daily, load_gdelt_daily, load_daily_exog, load_emdat_monthly

warnings.filterwarnings("ignore")
t0 = time.time()
THR, HZN, BASEW = 0.75, 4, 26

c = load_chokepoints_daily()
keep = c.groupby("portname").n_total.mean()
keep = keep[keep >= 10].index
c = c[c.portname.isin(keep)]
c["week"] = c.date.dt.to_period("W-SUN")
W = c.groupby(["portname", "week"])[["n_total", "n_container", "n_tanker", "n_dry_bulk", "capacity"]].sum().reset_index()
ndays = c.groupby(["portname", "week"]).size().values
W = W[ndays == 7].copy()  # complete weeks only
W = W[(W.week >= pd.Period("2019-01-07", "W-SUN")) & (W.week <= pd.Period("2025-12-28", "W-SUN"))]
W = W.sort_values(["portname", "week"]).reset_index(drop=True)

g = W.groupby("portname")
W["base"] = g.n_total.transform(lambda s: s.shift(1).rolling(BASEW, min_periods=13).median())
W["ratio"] = W.n_total / W.base
W["disrupted"] = (W.ratio < THR).astype(int)
fut = []
for k in range(1, HZN + 1):
    fut.append(g.n_total.shift(-k) / W["base"])
fmin = pd.concat(fut, axis=1).min(axis=1, skipna=False)
W["y"] = ((fmin < THR) & (W.disrupted == 0)).astype(float)
W.loc[fmin.isna(), "y"] = np.nan

# ---------------- port / AIS modality
F = {"port": [], "news": [], "geopolitical": [], "market": [], "disaster": [], "calendar": []}
for L in range(4):
    W[f"port_ratio_l{L}"] = g.ratio.shift(L); F["port"].append(f"port_ratio_l{L}")
W["port_logn_d1"] = g.n_total.transform(lambda s: np.log1p(s).diff())
W["port_logn_d4"] = g.n_total.transform(lambda s: np.log1p(s).diff(4))
W["port_vol8"] = g.ratio.transform(lambda s: s.rolling(8).std())
W["port_tanker_share"] = W.n_tanker / W.n_total
W["port_container_share"] = W.n_container / W.n_total
W["port_tanker_share_d4"] = g.port_tanker_share.diff(4) if False else W.groupby("portname").port_tanker_share.diff(4)
W["port_capacity_ratio"] = W.capacity / g.capacity.transform(lambda s: s.shift(1).rolling(BASEW, min_periods=13).median())
net = W.groupby("week").ratio.mean().rename("port_network_ratio")
W = W.merge(net, on="week", how="left")
W["port_network_ratio_d4"] = W.groupby("portname").port_network_ratio.diff(4)
W["port_network_share_disrupted"] = W.week.map(W.groupby("week").disrupted.mean())
W["port_past_disruptions_52w"] = W.groupby("portname").disrupted.transform(lambda s: s.rolling(52, min_periods=1).sum())
F["port"] += ["port_logn_d1", "port_logn_d4", "port_vol8", "port_tanker_share", "port_container_share",
              "port_tanker_share_d4", "port_capacity_ratio", "port_network_ratio", "port_network_ratio_d4",
              "port_network_share_disrupted", "port_past_disruptions_52w"]

# ---------------- weekly exogenous signals
def to_week(df, how="mean"):
    df = df.copy(); df["week"] = df.index.to_period("W-SUN")
    return df.groupby("week").agg(how)

news = to_week(load_gdelt_daily())
for col in list(news.columns):
    news[col + "_d4"] = news[col].diff(4)
news.columns = [c if c.startswith("news_") else c for c in news.columns]
F["news"] = list(news.columns)
ex = to_week(load_daily_exog())
geo = ex[[c for c in ex.columns if c.startswith("geo_")]]
geo = np.log(geo)
for col in list(geo.columns):
    geo[col + "_d4"] = geo[col].diff(4)
F["geopolitical"] = list(geo.columns)
mkt = ex[[c for c in ex.columns if c.startswith("mkt_")]]
mk2 = pd.DataFrame(index=mkt.index)
for col in mkt.columns:
    mk2[col + "_lr1"] = np.log(mkt[col]).diff(1)
    mk2[col + "_lr4"] = np.log(mkt[col]).diff(4)
mk2["mkt_vix_level"] = mkt.mkt_vix
F["market"] = list(mk2.columns)
W = W.merge(news, left_on="week", right_index=True, how="left").merge(geo, left_on="week", right_index=True, how="left") \
     .merge(mk2, left_on="week", right_index=True, how="left")

# ---------------- disaster modality: EM-DAT events in the chokepoint's host country and globally
cdb = pd.read_csv(os.path.join(DATA, "portwatch/PortWatch_chokepoints_database.csv"))
iso_map = cdb.set_index("portname").ISO3.to_dict()
e, _ = load_emdat_monthly()
e = e.dropna(subset=["Start Day"])
e["date"] = pd.to_datetime(dict(year=e["Start Year"].astype(int), month=e["Start Month"].astype(int),
                                day=e["Start Day"].astype(int)), errors="coerce")
e = e.dropna(subset=["date"]); e["week"] = e.date.dt.to_period("W-SUN")
hz = e[e["Disaster Type"].isin(["Storm", "Flood", "Earthquake", "Extreme temperature", "Drought", "Water", "Explosion (Industrial)"])]
glob = hz.groupby("week").size().rename("dis_global_events")
glob_storm = hz[hz["Disaster Type"].eq("Storm")].groupby("week").size().rename("dis_global_storms")
W = W.merge(glob, left_on="week", right_index=True, how="left").merge(glob_storm, left_on="week", right_index=True, how="left")
W[["dis_global_events", "dis_global_storms"]] = W[["dis_global_events", "dis_global_storms"]].fillna(0)
# littoral states of each chokepoint (PortWatch leaves ISO3 empty for straits)
LITTORAL = {"Suez Canal": ["EGY"], "Panama Canal": ["PAN"], "Bosporus Strait": ["TUR"], "Bab el-Mandeb Strait": ["YEM", "DJI", "ERI"],
            "Malacca Strait": ["MYS", "IDN", "SGP"], "Strait of Hormuz": ["IRN", "OMN", "ARE"], "Cape of Good Hope": ["ZAF"],
            "Gibraltar Strait": ["ESP", "MAR", "GIB"], "Dover Strait": ["GBR", "FRA"], "Oresund Strait": ["DNK", "SWE"],
            "Taiwan Strait": ["TWN", "CHN"], "Korea Strait": ["KOR", "JPN"], "Tsugaru Strait": ["JPN"], "Luzon Strait": ["PHL", "TWN"],
            "Lombok Strait": ["IDN"], "Makassar Strait": ["IDN"], "Bohai Strait": ["CHN"], "Sunda Strait": ["IDN"],
            "Yucatan Channel": ["MEX", "CUB"], "Windward Passage": ["CUB", "HTI"], "Mindoro Strait": ["PHL"], "Kerch Strait": ["RUS", "UKR"],
            "Ombai Strait": ["TLS", "IDN"], "Balabac Strait": ["PHL", "MYS"], "Mona Passage": ["DOM", "PRI"], "Torres Strait": ["AUS", "PNG"]}
loc = hz.groupby(["ISO", "week"]).size()
W["dis_local_events"] = [sum(loc.get((iso, wk), 0) for iso in LITTORAL.get(cp, [])) for cp, wk in zip(W.portname, W.week)]
W["dis_local_events_4w"] = W.groupby("portname").dis_local_events.transform(lambda s: s.rolling(4, min_periods=1).sum())
W["dis_global_events_4w"] = W.groupby("portname").dis_global_events.transform(lambda s: s.rolling(4, min_periods=1).sum())
F["disaster"] = ["dis_global_events", "dis_global_storms", "dis_local_events", "dis_local_events_4w", "dis_global_events_4w"]

W["cal_weekofyear"] = W.week.dt.week if hasattr(W.week.dt, "week") else W.week.apply(lambda p: p.start_time.isocalendar().week)
W["cal_choke"] = W.portname.astype("category").cat.codes
F["calendar"] = ["cal_weekofyear", "cal_choke"]
ALL = sum(F.values(), [])

D = W.dropna(subset=["y", "port_ratio_l3"]).reset_index(drop=True)
D["year"] = D.week.apply(lambda p: p.start_time.year)
print("panel", D.shape, "chokepoints", D.portname.nunique(), "positives", int(D.y.sum()), f"rate {D.y.mean():.3f}", flush=True)
savetab(D.groupby("portname").agg(weeks=("y", "size"), onsets=("y", "sum"), mean_weekly_transits=("n_total", "mean")).reset_index(),
        "exp2b_panel_by_chokepoint")

LGBP = dict(n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=2.0, random_state=SEED, n_jobs=1, verbose=-1)

def lgbm(cols, tr, te):
    # purge the last HZN weeks of training to avoid label overlap with the test year
    trw = D.loc[tr, "week"]; cut = trw.max() - HZN
    trp = tr & (D.week <= cut)
    m = lgb.LGBMClassifier(**LGBP).fit(D.loc[trp, cols], D.loc[trp, "y"])
    return m.predict_proba(D.loc[te, cols])[:, 1], m

def logit(cols, tr, te):
    trw = D.loc[tr, "week"]; cut = trw.max() - HZN
    trp = tr & (D.week <= cut)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))
    m.fit(D.loc[trp, cols], D.loc[trp, "y"])
    return m.predict_proba(D.loc[te, cols])[:, 1]

MODELS = {
    "Persistence (1 - ratio)": None,
    "Seasonal climatology": None,
    "Logistic (port only)": ("logit", F["port"] + F["calendar"]),
    "Logistic (all modalities)": ("logit", [c for c in ALL if c != "cal_choke"]),
    "LightGBM (port only)": ("lgb", F["port"] + F["calendar"]),
    "MM-EWS LightGBM (all modalities, proposed)": ("lgb", ALL),
}
YEARS = [2022, 2023, 2024, 2025]
oof = {m: np.full(len(D), np.nan) for m in MODELS}
rows, abl = [], []
last = None
for yr in YEARS:
    tr = (D.year < yr).values; te = (D.year == yr).values
    for m, spec in MODELS.items():
        if m.startswith("Persistence"):
            p = np.clip(1 - D.loc[te, "port_ratio_l0"].values, 0, 1)
        elif m.startswith("Seasonal"):
            rate = D[tr].groupby(["portname", D[tr].week.apply(lambda q: q.start_time.month)]).y.mean()
            key = list(zip(D.loc[te, "portname"], D.loc[te, "week"].apply(lambda q: q.start_time.month)))
            p = np.array([rate.get(k, D.loc[tr, "y"].mean()) for k in key])
        elif spec[0] == "logit":
            p = logit(spec[1], tr, te)
        else:
            p, mdl = lgbm(spec[1], tr, te)
            if "proposed" in m:
                last = mdl
        oof[m][te] = p
        yt = D.loc[te, "y"].values
        rows.append(dict(year=yr, model=m, n=int(te.sum()), positives=int(yt.sum()), AUC=roc_auc_score(yt, p),
                         PR_AUC=average_precision_score(yt, p), Brier=brier_score_loss(yt, np.clip(p, 0, 1))))
    for mod in [k for k in F if k not in ("calendar",)]:
        cols = [c for c in ALL if c not in F[mod]]
        p, _ = lgbm(cols, tr, te)
        yt = D.loc[te, "y"].values
        abl.append(dict(year=yr, removed=mod, AUC=roc_auc_score(yt, p), PR_AUC=average_precision_score(yt, p)))
    for mod in ["news", "geopolitical", "market", "disaster"]:
        cols = F["port"] + F["calendar"] + F[mod]
        p, _ = lgbm(cols, tr, te)
        yt = D.loc[te, "y"].values
        abl.append(dict(year=yr, removed=f"port + {mod} only", AUC=roc_auc_score(yt, p), PR_AUC=average_precision_score(yt, p)))
    print(yr, round(time.time() - t0), "s", flush=True)

res = pd.DataFrame(rows)
savetab(res, "exp2b_chokepoint_fold_metrics")
s = res.groupby("model")[["AUC", "PR_AUC", "Brier"]].agg(["mean", "std"]); s.columns = [f"{a}_{b}" for a, b in s.columns]
savetab(s.reset_index(), "exp2b_chokepoint_summary")
abl = pd.DataFrame(abl)
full = res[res.model.str.contains("proposed")].set_index("year")
abl["dAUC"] = abl.apply(lambda r: r.AUC - full.loc[r.year, "AUC"], axis=1)
abl["dPR_AUC"] = abl.apply(lambda r: r.PR_AUC - full.loc[r.year, "PR_AUC"], axis=1)
savetab(abl, "exp2b_chokepoint_ablation_folds")
abs_ = abl.groupby("removed")[["AUC", "PR_AUC", "dAUC", "dPR_AUC"]].mean()
savetab(abs_.reset_index(), "exp2b_chokepoint_ablation_summary")

# pooled tests: week-clustered bootstrap vs each baseline
te_all = D.year.isin(YEARS).values
yt = D.loc[te_all, "y"].values
wk = D.loc[te_all, "week"].astype(str).values
uw = np.unique(wk); wix = {w: np.where(wk == w)[0] for w in uw}
ref = oof["MM-EWS LightGBM (all modalities, proposed)"][te_all]
rng = np.random.default_rng(SEED)
boots = [np.concatenate([wix[w] for w in rng.choice(uw, len(uw))]) for _ in range(500)]
pooled = []
for m in MODELS:
    p = oof[m][te_all]
    a = [roc_auc_score(yt[b], p[b]) for b in boots]
    pr = [average_precision_score(yt[b], p[b]) for b in boots]
    r = dict(model=m, AUC=roc_auc_score(yt, p), AUC_lo=np.percentile(a, 2.5), AUC_hi=np.percentile(a, 97.5),
             PR_AUC=average_precision_score(yt, p), PR_lo=np.percentile(pr, 2.5), PR_hi=np.percentile(pr, 97.5))
    if "proposed" not in m:
        dd = np.array([roc_auc_score(yt[b], ref[b]) - roc_auc_score(yt[b], p[b]) for b in boots])
        r.update(dAUC=roc_auc_score(yt, ref) - roc_auc_score(yt, p), dAUC_lo=np.percentile(dd, 2.5),
                 dAUC_hi=np.percentile(dd, 97.5), p_boot=min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())))
        # McNemar at the F1-optimal threshold of each model on pooled test (descriptive)
        def thr_opt(pp):
            pr_, rc_, th_ = precision_recall_curve(yt, pp); f = 2 * pr_ * rc_ / (pr_ + rc_ + 1e-9)
            return th_[np.nanargmax(f[:-1])]
        chi2, pv, b, cc = mcnemar(yt, (ref >= thr_opt(ref)).astype(int), (p >= thr_opt(p)).astype(int))
        r.update(McNemar_chi2=chi2, McNemar_p=pv)
    pooled.append(r)
pooled = pd.DataFrame(pooled)
mk = pooled.p_boot.notna()
pooled.loc[mk, "p_boot_holm"] = holm(pooled.loc[mk, "p_boot"].values)
savetab(pooled, "exp2b_chokepoint_pooled_tests")

# SHAP on the 2025 model
Xs = D.loc[D.year == 2025, ALL].sample(min(3000, int((D.year == 2025).sum())), random_state=SEED)
sv = shap.TreeExplainer(last).shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else sv
os.makedirs(os.path.join(RESULTS, "shap"), exist_ok=True)
np.savez_compressed(os.path.join(RESULTS, "shap", "exp2b_chokepoint.npz"), sv=sv, X=Xs.astype(float).values, cols=np.array(ALL),
                    groups=np.array([next(g for g, cs in F.items() if c in cs) for c in ALL]))
imp = pd.DataFrame({"feature": ALL, "mean_abs_shap": np.abs(sv).mean(0)})
imp["modality"] = imp.feature.map({c: m for m, cs in F.items() for c in cs})
imp = imp.sort_values("mean_abs_shap", ascending=False)
savetab(imp, "exp2b_chokepoint_shap")
savetab(imp.groupby("modality").mean_abs_shap.sum().sort_values(ascending=False).reset_index(), "exp2b_chokepoint_shap_modality")
plt.figure(); shap.summary_plot(sv, Xs, max_display=15, show=False, plot_size=(6.5, 5))
plt.title("SHAP values, chokepoint early-warning model (2025 fold)", fontsize=10)
plt.savefig(os.path.join(FIG, "fig10_chokepoint_shap.png"), dpi=300, bbox_inches="tight", facecolor="white"); plt.close("all")

# case study timeline: Bab el-Mandeb and Suez 2023-2024
D["p_proposed"] = oof["MM-EWS LightGBM (all modalities, proposed)"]
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
for ax, cp in zip(axes, ["Bab el-Mandeb Strait", "Suez Canal"]):
    s = D[(D.portname == cp) & D.year.isin([2023, 2024])].sort_values("week")
    x = s.week.apply(lambda q: q.start_time)
    ax.plot(x, s.ratio, color=INK, lw=1.4, label="Transits / trailing 26-week median")
    ax.axhline(THR, color=GREY, ls="--", lw=0.8)
    ax2 = ax.twinx() if False else None
    ax.plot(x, s.p_proposed, color=PAL[0], lw=1.4, label="Predicted onset probability (next 4 weeks)")
    for xi in x[s.y == 1]:
        ax.axvspan(xi, xi + pd.Timedelta(days=7), color=PAL[7], alpha=0.15, lw=0)
    ax.set(title=cp, ylim=(0, 1.4), ylabel="Ratio / probability")
axes[0].legend(fontsize=7, loc="lower left")
fig.text(0.01, 0.005, "Shaded weeks: a disruption onset occurs within the following four weeks.", fontsize=7, color=INK2)
savefig(fig, "fig9_chokepoint_case_redsea")

print(s.round(3).to_string() if False else res.groupby("model")[["AUC", "PR_AUC"]].mean().round(3).to_string())
print(pooled.round(3).to_string()); print(abs_.round(3).to_string())
print("total", round(time.time() - t0), "s")
