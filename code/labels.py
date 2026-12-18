"""Human-readable labels for model features, used in publication figures."""
import re

CODES = {
    # FRED / macro
    "FRGEXPUSM649NCIS": "Cass freight expenditures", "FRGSHPUSM649NCIS": "Cass freight shipments",
    "RSAFS": "US retail sales", "CPIAUCSL": "US CPI", "IPMAN": "US manufacturing output",
    "INDPRO": "US industrial production", "WPU3012": "Air freight PPI", "DTWEXBGS": "Trade-weighted US dollar",
    "ISRATIO": "Inventory-to-sales ratio", "VIXCLS": "VIX", "GSCPI": "GSCPI", "PPIACO": "US PPI",
    "MANEMP": "US manufacturing employment", "DCOILBRENTEU": "Brent oil price", "UMCSENT": "Consumer sentiment",
    "PCOPPUSDM": "Copper price", "PALUMUSDM": "Aluminium price", "PWHEAMTUSDM": "Wheat price",
    # uncertainty
    "GPRA": "Geopolitical risk (acts)", "GPRT": "Geopolitical risk (threats)", "GPR": "Geopolitical risk",
    "GPRD_ACT": "Daily geopolitical risk (acts)", "GPRD": "Daily geopolitical risk", "GPRD_THREAT": "Daily geopolitical risk (threats)",
    "USEPU": "US policy uncertainty", "GEPU_current": "Global policy uncertainty", "GEPU": "Global policy uncertainty",
    # Pink Sheet indices
    "ps_metals": "Metals price index", "ps_precious": "Precious metals index", "ps_rawmat": "Raw materials index",
    "ps_nonenergy": "Non-energy index", "ps_fertilizer": "Fertiliser index", "ps_food": "Food price index",
    "ps_agri": "Agriculture index", "ps_energy": "Energy price index",
    # disaster
    "dis_log_deaths": "Disaster deaths, log", "dis_events": "Disaster events", "dis_log_affected": "People affected (log)",
}

SUFFIX = [
    (r"_g12$", " (12-m growth)"), (r"_g1$", " (1-m growth)"), (r"_g3$", " (3-m growth)"),
    (r"_ma3$", " (3-m avg)"), (r"_ma6$", " (6-m avg)"), (r"_d12$", " (12-m change)"),
    (r"_d4$", " (4-wk change)"), (r"_d1$", " (1-period change)"), (r"_lr4$", " (4-wk return)"),
    (r"_lr1$", " (1-wk return)"), (r"_log$", ", log"), (r"_level$", " (level)"),
]

DIRECT = {
    # DataCo
    "Shipping Mode": "Shipping mode", "Type": "Payment type", "hist_mode": "Past late rate: shipping mode",
    "hour": "Hour of order", "Days for shipment (scheduled)": "Scheduled shipping days",
    "load_all_1D": "Orders in past day (all)", "load_all_7D": "Orders in past week (all)",
    "load_mode_1D": "Orders in past day (same mode)", "load_mode_7D": "Orders in past week (same mode)",
    "load_region_1D": "Orders in past day (same region)", "load_region_7D": "Orders in past week (same region)",
    "load_regmode_1D": "Orders in past day (region x mode)", "load_regmode_7D": "Orders in past week (region x mode)",
    "Order Country": "Destination country", "Order Region": "Destination region", "Customer State": "Customer state",
    "hist_region_mode": "Past late rate: region x mode", "hist_country_mode": "Past late rate: country x mode",
    "hist_city": "Past late rate: city", "hist_product_mode": "Past late rate: product x mode",
    "hist_customer": "Past late rate: customer", "order_value": "Order value", "items_in_order": "Items in order",
    "dom": "Day of month", "dow": "Day of week", "month": "Month", "Longitude": "Store longitude", "Latitude": "Store latitude",
    "macro_GSCPI": "GSCPI (lagged)", "macro_VIXCLS": "VIX (lagged)",
    # GSCPI autoregressive
    "ar_gscpi_l0": "GSCPI (current)", "ar_gscpi_l1": "GSCPI (lag 1)", "ar_gscpi_l2": "GSCPI (lag 2)",
    "ar_gscpi_ma6": "GSCPI (6-m avg)", "ar_gscpi_ma3": "GSCPI (3-m avg)", "ar_gscpi_d1": "GSCPI (1-m change)",
    # chokepoints
    "port_container_share": "Container share of transits", "port_past_disruptions_52w": "Disruptions in past 52 wk",
    "port_vol8": "Transit volatility (8 wk)", "port_ratio_l0": "Transit ratio (current)", "port_ratio_l1": "Transit ratio (lag 1)",
    "port_ratio_l2": "Transit ratio (lag 2)", "port_ratio_l3": "Transit ratio (lag 3)", "cal_weekofyear": "Week of year",
    "cal_choke": "Chokepoint identity", "port_network_ratio": "Network-wide transit ratio",
    "port_network_ratio_d4": "Network transit ratio (4-wk change)", "port_tanker_share": "Tanker share of transits",
    "port_tanker_share_d4": "Tanker share (4-wk change)", "port_logn_d1": "Transits (log, 1-wk change)",
    "port_capacity_ratio": "Capacity ratio", "dis_global_events_4w": "Global disasters (4 wk)",
    "news_tone_labor_strike_port": "News tone: port strikes", "news_tone_factory_shutdown": "News tone: factory shutdowns",
    "news_tone_semiconductor_shortage": "News tone: chip shortage", "news_vol_supply_chain_disruption": "News volume: supply disruption",
    "mkt_vix_level": "VIX (level)", "mkt_gas_lr4": "Natural gas (4-wk return)", "mkt_usd_lr4": "US dollar (4-wk return)",
    "mkt_vix_lr1": "VIX (1-wk return)",
    # SCMS
    "hist_vendor": "Past late rate: vendor", "vendor": "Vendor", "hist_fulfill_mode": "Past late rate: route x mode",
    "lines_same_asn": "Lines in same consignment", "country": "Destination country", "macro_brent": "Brent oil price",
    "vendor inco term": "Vendor Incoterm", "macro_airfreight_ppi": "Air freight PPI", "hist_site": "Past late rate: site",
    "manufacturing site": "Manufacturing site", "log_value": "Line value (log)", "hist_country": "Past late rate: country",
    "log_weight": "Weight (log)", "fulfill via": "Fulfilment route", "macro_gscpi": "GSCPI", "macro_gepu": "Global policy uncertainty",
    "log_qty": "Quantity (log)", "hist_country_mode": "Past late rate: country x mode", "log_unit_price": "Unit price (log)",
    "sched_dow": "Scheduled day of week", "log_pack_price": "Pack price (log)", "macro_gpr": "Geopolitical risk",
    "sched_month": "Scheduled month", "brand": "Brand", "dosage form": "Dosage form", "shipment mode": "Shipment mode",
}

PREFIX = {"freight_": "", "commodity_": "", "macro_": "", "uncertainty_": "", "disaster_": "", "geo_": "",
          "mkt_": "", "news_": "", "dis_": "", "port_": ""}


def pretty(name: str) -> str:
    """Return a readable label for a feature name; falls back to a tidied version of the name."""
    if name in DIRECT:
        return DIRECT[name]
    base, suf = name, ""
    for pat, lab in SUFFIX:
        if re.search(pat, base):
            base, suf = re.sub(pat, "", base), lab
            break
    for p in PREFIX:
        if base.startswith(p) and base[len(p):] in CODES:
            base = base[len(p):]
            break
    if base in CODES:
        return CODES[base] + suf
    if base in DIRECT:
        return DIRECT[base] + suf
    return (base.replace("_", " ").strip().capitalize()) + suf
