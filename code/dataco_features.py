"""DataCo ex-ante feature builder (same construction as Experiment 1), reused by Experiments 4 and 5."""
import os
import numpy as np
import pandas as pd
from common import DATA

def build_dataco():
    # ------------------------------------------------------------------ load
    d = pd.read_csv(os.path.join(DATA, "dataco/DataCoSupplyChainDataset.csv"), encoding="latin-1")
    d["od"] = pd.to_datetime(d["order date (DateOrders)"], format="%m/%d/%Y %H:%M")
    d = d.sort_values(["od", "Order Id", "Order Item Id"]).reset_index(drop=True)
    y = d["Late_delivery_risk"].values

    # ------------------------------------------------------------------ feature groups
    CAT = ["Type", "Shipping Mode", "Customer Segment", "Market", "Order Region", "Order Country",
           "Category Name", "Department Name", "Customer Country", "Customer State"]
    NUM_ORDER = ["Days for shipment (scheduled)", "Order Item Product Price", "Order Item Quantity",
                 "Order Item Discount Rate", "Order Item Total", "Latitude", "Longitude"]

    X = pd.DataFrame(index=d.index)
    for c in CAT:
        X[c] = d[c].astype("category")
    for c in NUM_ORDER:
        X[c] = d[c].astype(float)
    X["items_in_order"] = d.groupby("Order Id")["Order Item Id"].transform("count")
    X["order_value"] = d.groupby("Order Id")["Order Item Total"].transform("sum")
    X["same_country"] = (d["Order Country"].str.lower() == d["Customer Country"].str.lower()).astype(int)
    G_ORDER = CAT + NUM_ORDER + ["items_in_order", "order_value", "same_country"]

    # temporal context
    X["hour"] = d.od.dt.hour
    X["dow"] = d.od.dt.dayofweek
    X["dom"] = d.od.dt.day
    X["month"] = d.od.dt.month
    X["weekend"] = (X.dow >= 5).astype(int)
    G_TIME = ["hour", "dow", "dom", "month", "weekend"]

    # operational load: orders placed in trailing windows (overall, by region, by mode)
    ts = d.set_index("od")
    def trailing_count(key, window):
        one = pd.Series(1.0, index=d.od)
        if key is None:
            r = one.rolling(window).sum().values
        else:
            r = np.empty(len(d))
            for k, idx in d.groupby(key).indices.items():
                s = pd.Series(1.0, index=d.od.values[idx]).rolling(window).sum().values
                r[idx] = s
        return r
    for w in ["1D", "7D"]:
        X[f"load_all_{w}"] = trailing_count(None, w)
        X[f"load_region_{w}"] = trailing_count("Order Region", w)
        X[f"load_mode_{w}"] = trailing_count("Shipping Mode", w)
        X[f"load_regmode_{w}"] = trailing_count(["Order Region", "Shipping Mode"], w)
    G_LOAD = [c for c in X.columns if c.startswith("load_")]

    # historical risk encodings with a 7-day outcome-observation lag
    def lagged_rate(keys, lag_days=7, prior=20):
        gm = y.mean()
        day = d.od.dt.floor("D")
        tmp = pd.DataFrame({"day": day, "y": y})
        for k in keys:
            tmp[k] = d[k].values
        agg = tmp.groupby(keys + ["day"]).y.agg(["sum", "count"]).reset_index().sort_values("day")
        agg[["cs", "cn"]] = agg.groupby(keys)[["sum", "count"]].cumsum()
        agg["avail"] = agg["day"] + pd.Timedelta(days=lag_days)
        out = np.full(len(d), np.nan)
        tmp["ix"] = np.arange(len(d))
        for kv, sub in tmp.groupby(keys):
            kv = kv if isinstance(kv, tuple) else (kv,)
            a = agg
            for k, v in zip(keys, kv):
                a = a[a[k] == v]
            if len(a) == 0:
                continue
            m = pd.merge_asof(sub.sort_values("day")[["day", "ix"]], a[["avail", "cs", "cn"]].sort_values("avail"),
                              left_on="day", right_on="avail", direction="backward",
                              allow_exact_matches=False)
            cs, cn = m.cs.fillna(0).values, m.cn.fillna(0).values
            out[m.ix.values] = (cs + prior * gm) / (cn + prior)
        return out
    ENC_KEYS = {"hist_mode": ["Shipping Mode"], "hist_region_mode": ["Order Region", "Shipping Mode"],
                "hist_country_mode": ["Order Country", "Shipping Mode"], "hist_city": ["Order City"],
                "hist_category": ["Category Name"], "hist_customer": ["Order Customer Id"],
                "hist_product_mode": ["Product Card Id", "Shipping Mode"]}
    for name, keys in ENC_KEYS.items():
        X[name] = lagged_rate(keys)
    G_HIST = list(ENC_KEYS)

    # macro context modality (monthly, published with a one-month lag)
    g = pd.read_excel(os.path.join(DATA, "gscpi/gscpi_data.xlsx"), engine="xlrd").dropna()
    g["m"] = pd.to_datetime(g["Date"], format="%d-%b-%Y").dt.to_period("M")
    fred = pd.read_csv(os.path.join(DATA, "fred/merged_monthly.csv"), parse_dates=["date"])
    fred["m"] = fred.date.dt.to_period("M")
    epu = pd.read_excel(os.path.join(DATA, "uncertainty/Global_Policy_Uncertainty_Data.xlsx")).dropna(subset=["Month"])
    epu["m"] = pd.PeriodIndex.from_fields(year=epu.Year.astype(int), month=epu.Month.astype(int), freq="M")
    gpr = pd.read_excel(os.path.join(DATA, "uncertainty/data_gpr_export.xls"))
    gpr["m"] = pd.to_datetime(gpr.month).dt.to_period("M")
    macro = (g[["m", "GSCPI"]].merge(fred[["m", "VIXCLS", "DCOILWTICO", "TSIFRGHT", "FRGSHPUSM649NCIS", "ISRATIO"]], on="m", how="outer")
             .merge(epu[["m", "GEPU_current"]], on="m", how="outer").merge(gpr[["m", "GPR"]], on="m", how="outer")
             .sort_values("m"))
    macro_l = macro.set_index("m").shift(1)  # one-month publication lag
    macro_l.columns = ["macro_" + c for c in macro_l.columns]
    mm = d.od.dt.to_period("M")
    for c in macro_l.columns:
        X[c] = mm.map(macro_l[c]).astype(float).values
    G_MACRO = list(macro_l.columns)

    GROUPS = {"order": G_ORDER, "temporal": G_TIME, "load": G_LOAD, "history": G_HIST, "macro": G_MACRO}
    FULL = sum(GROUPS.values(), [])
    RAW = G_ORDER + G_TIME

    return d, X, y, GROUPS, FULL, RAW, CAT
