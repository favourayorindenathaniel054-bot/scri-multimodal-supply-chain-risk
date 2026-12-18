"""Builders for the monthly multimodal panel and the weekly maritime panel."""
import os
import numpy as np
import pandas as pd
from common import DATA


def _m(s):
    return pd.to_datetime(s).dt.to_period("M")


def load_gscpi():
    g = pd.read_excel(os.path.join(DATA, "gscpi/gscpi_data.xlsx"), engine="xlrd").dropna()
    g["m"] = pd.to_datetime(g["Date"], format="%d-%b-%Y").dt.to_period("M")
    return g.set_index("m")["GSCPI"].astype(float)


def load_emdat_monthly():
    e = pd.read_excel(os.path.join(DATA, "emdat/public_emdat_2026-12-14.xlsx"))
    e = e.dropna(subset=["Start Year", "Start Month"])
    e["m"] = pd.PeriodIndex.from_fields(year=e["Start Year"].astype(int), month=e["Start Month"].astype(int), freq="M")
    nat = e["Disaster Group"].eq("Natural")
    out = pd.DataFrame({
        "dis_n_all": e.groupby("m").size(),
        "dis_n_natural": e[nat].groupby("m").size(),
        "dis_n_tech": e[~nat].groupby("m").size(),
        "dis_n_storm_flood": e[e["Disaster Type"].isin(["Storm", "Flood"])].groupby("m").size(),
        "dis_n_industrial": e[e["Disaster Subgroup"].eq("Industrial accident")].groupby("m").size(),
        "dis_log_affected": np.log1p(e.groupby("m")["Total Affected"].sum()),
        "dis_log_deaths": np.log1p(e.groupby("m")["Total Deaths"].sum()),
        "dis_log_damage": np.log1p(e.groupby("m")["Total Damage, Adjusted ('000 US$)"].sum()),
        "dis_n_asia": e[e.Region.eq("Asia")].groupby("m").size(),
    }).fillna(0)
    return e, out


def load_pinksheet():
    w = pd.read_excel(os.path.join(DATA, "worldbank/CMO-Historical-Data-Monthly.xlsx"),
                      sheet_name="Monthly Indices", header=None)
    cols = {1: "ps_total", 2: "ps_energy", 3: "ps_nonenergy", 4: "ps_agri", 6: "ps_food",
            10: "ps_rawmat", 13: "ps_fertilizer", 14: "ps_metals", 16: "ps_precious"}
    w = w.iloc[9:, [0] + list(cols)].rename(columns={0: "date", **cols})
    w = w[w.date.astype(str).str.match(r"^\d{4}M\d{2}$")]
    w["m"] = pd.PeriodIndex([pd.Period(s.replace("M", "-"), "M") for s in w.date])
    return w.drop(columns="date").set_index("m").astype(float)


def load_uncertainty_monthly():
    epu = pd.read_excel(os.path.join(DATA, "uncertainty/Global_Policy_Uncertainty_Data.xlsx")).dropna(subset=["Month"])
    epu["m"] = pd.PeriodIndex.from_fields(year=epu.Year.astype(int), month=epu.Month.astype(int), freq="M")
    epu = epu.set_index("m")[["GEPU_current"]]
    gpr = pd.read_excel(os.path.join(DATA, "uncertainty/data_gpr_export.xls"))
    gpr["m"] = _m(gpr.month)
    gpr = gpr.set_index("m")[["GPR", "GPRT", "GPRA"]]
    us = pd.read_csv(os.path.join(DATA, "uncertainty/All_Daily_Policy_Data.csv"))
    us["m"] = pd.PeriodIndex.from_fields(year=us.year, month=us.month, freq="M")
    us = us.groupby("m")[["daily_policy_index"]].mean().rename(columns={"daily_policy_index": "USEPU_daily"})
    return epu.join(gpr, how="outer").join(us, how="outer")


MACRO = ["INDPRO", "IPMAN", "ISRATIO", "BUSINV", "AMTMNO", "RSAFS", "MANEMP", "CPIAUCSL", "PPIACO",
         "FEDFUNDS", "T10Y2Y", "UMCSENT", "DTWEXBGS"]
FREIGHT = ["TSIFRGHT", "FRGSHPUSM649NCIS", "FRGEXPUSM649NCIS", "PCU483111483111", "PCU4841214841212", "WPU3012"]
COMMOD_FRED = ["DCOILWTICO", "DCOILBRENTEU", "DHHNGSP", "PCOPPUSDM", "PALUMUSDM", "PWHEAMTUSDM"]
LEVEL_SERIES = {"FEDFUNDS", "T10Y2Y", "UMCSENT", "ISRATIO"}  # use level + 12m difference


def build_monthly_panel():
    """Returns (panel DataFrame indexed by month, dict modality -> feature list).

    Release-timing convention (pseudo real time): official macro releases (MACRO and
    FREIGHT blocks) enter with a one-month lag; market prices, uncertainty indices and
    disaster counts are observed within the month.
    """
    g = load_gscpi()
    fred = pd.read_csv(os.path.join(DATA, "fred/merged_monthly.csv"), parse_dates=["date"])
    fred["m"] = fred.date.dt.to_period("M")
    fred = fred.set_index("m").drop(columns="date")
    ps = load_pinksheet()
    unc = load_uncertainty_monthly()
    _, dis = load_emdat_monthly()

    idx = pd.period_range("1997-01", g.index.max(), freq="M")
    P = pd.DataFrame(index=idx)
    P["GSCPI"] = g
    feats = {k: [] for k in ["autoregressive", "macro", "freight", "commodity", "uncertainty", "disaster"]}

    # autoregressive block
    for L in range(0, 4):
        P[f"ar_gscpi_l{L}"] = P.GSCPI.shift(L)
        feats["autoregressive"].append(f"ar_gscpi_l{L}")
    P["ar_gscpi_d1"] = P.GSCPI.diff(1); P["ar_gscpi_d3"] = P.GSCPI.diff(3)
    P["ar_gscpi_ma6"] = P.GSCPI.rolling(6).mean(); P["ar_gscpi_sd6"] = P.GSCPI.rolling(6).std()
    feats["autoregressive"] += ["ar_gscpi_d1", "ar_gscpi_d3", "ar_gscpi_ma6", "ar_gscpi_sd6"]

    def add(block, name, s, lag):
        s = s.reindex(idx).astype(float)
        if name in LEVEL_SERIES:
            P[f"{block}_{name}_lvl"] = s.shift(lag); P[f"{block}_{name}_d12"] = s.diff(12).shift(lag)
            feats[block] += [f"{block}_{name}_lvl", f"{block}_{name}_d12"]
        else:
            ls = np.log(s.where(s > 0))
            P[f"{block}_{name}_g1"] = ls.diff(1).shift(lag); P[f"{block}_{name}_g12"] = ls.diff(12).shift(lag)
            feats[block] += [f"{block}_{name}_g1", f"{block}_{name}_g12"]

    for c in MACRO:
        add("macro", c, fred[c], 0 if c in ("T10Y2Y", "DTWEXBGS", "FEDFUNDS") else 1)
    for c in FREIGHT:
        add("freight", c, fred[c], 1)
    for c in COMMOD_FRED:
        add("commodity", c, fred[c], 0)
    for c in ps.columns:
        add("commodity", c, ps[c], 0)
    for c in unc.columns:
        s = unc[c].reindex(idx)
        P[f"uncertainty_{c}_log"] = np.log(s); P[f"uncertainty_{c}_d3"] = np.log(s).diff(3)
        feats["uncertainty"] += [f"uncertainty_{c}_log", f"uncertainty_{c}_d3"]
    vix = fred["VIXCLS"].reindex(idx)
    P["uncertainty_VIX_log"] = np.log(vix); P["uncertainty_VIX_d3"] = np.log(vix).diff(3)
    feats["uncertainty"] += ["uncertainty_VIX_log", "uncertainty_VIX_d3"]
    dis = dis.reindex(idx)
    dis[dis.index < pd.Period("2000-01", "M")] = np.nan
    for c in dis.columns:
        P[f"disaster_{c}"] = dis[c]
        P[f"disaster_{c}_ma3"] = dis[c].rolling(3).mean()
        feats["disaster"] += [f"disaster_{c}", f"disaster_{c}_ma3"]
    return P, feats


# ------------------------------------------------------------------ weekly maritime panel
CHOKE_COLS = ["n_total", "n_container", "n_tanker", "n_dry_bulk", "capacity"]


def load_chokepoints_daily():
    c = pd.read_csv(os.path.join(DATA, "portwatch/Daily_Chokepoints_Data.csv"), parse_dates=["date"])
    return c


def load_gdelt_daily():
    base = os.path.join(DATA, "gdelt")
    out = {}
    for topic in sorted(os.listdir(base)):
        f = os.path.join(base, topic, "timelinetone.csv")
        if os.path.exists(f):
            t = pd.read_csv(f, parse_dates=["Date"])
            s = t.set_index("Date")["Value"].astype(float)
            out[f"news_tone_{topic}"] = s.replace(0.0, np.nan)  # zero tone = no articles
        f = os.path.join(base, topic, "timelinevolraw.csv")
        if os.path.exists(f):
            t = pd.read_csv(f, parse_dates=["Date"]).pivot(index="Date", columns="Series", values="Value")
            out[f"news_vol_{topic}"] = 1e6 * t["Article Count"] / t["Total Monitored Articles"]
    return pd.DataFrame(out)


def load_daily_exog():
    def fred_d(code):
        s = pd.read_csv(os.path.join(DATA, f"fred/{code}.csv"), parse_dates=["observation_date"])
        return s.set_index("observation_date")[code].astype(float)
    ex = pd.DataFrame({"mkt_brent": fred_d("DCOILBRENTEU"), "mkt_wti": fred_d("DCOILWTICO"),
                       "mkt_vix": fred_d("VIXCLS"), "mkt_usd": fred_d("DTWEXBGS"), "mkt_gas": fred_d("DHHNGSP")})
    gd = pd.read_excel(os.path.join(DATA, "uncertainty/data_gpr_daily_recent.xls"))
    gd["date"] = pd.to_datetime(gd["date"])
    ex = ex.join(gd.set_index("date")[["GPRD", "GPRD_ACT", "GPRD_THREAT"]].rename(columns=lambda c: "geo_" + c), how="outer")
    us = pd.read_csv(os.path.join(DATA, "uncertainty/All_Daily_Policy_Data.csv"))
    us["date"] = pd.to_datetime(dict(year=us.year, month=us.month, day=us.day))
    ex = ex.join(us.set_index("date")["daily_policy_index"].rename("geo_USEPU"), how="outer")
    return ex
