"""Revision 2: write Supplementary Tables S2-S5 (markdown) from the rev4-rev8 result tables."""
import os, sys
import pandas as pd
TAB = os.path.join(os.environ.get("SCRI_RESULTS", "/mnt/project-files/results"), "tables")
rd = lambda f: pd.read_csv(os.path.join(TAB, f))
out = []
fp = lambda p: "< 0.001" if p < 0.001 else f"{p:.3f}"

# S2 GSCPI missingness
sh = rd("rev4_gscpi_shap_modality_share.csv").set_index("modality")
cols = ["original", "complete-case window", "masked (late series removed)"]
abl, acc, cc = rd("rev4_gscpi_masked_ablation.csv"), rd("rev4_gscpi_masked_accuracy.csv"), rd("rev4_gscpi_completecase_origins.csv")
o = rd("exp2_gscpi_modality_ablation.csv")
ag = rd("rev4_gscpi_shap_rank_agreement.csv").set_index("design")
oa = rd("exp2_gscpi_accuracy.csv"); oa = oa[oa.period == "full"]
rel = lambda m, h: oa[(oa.model == m) & (oa.h == h)].RMSE.iloc[0] / oa[(oa.model == "Random walk") & (oa.h == h)].RMSE.iloc[0]
names = {"autoregressive": "Autoregressive", "macro": "Macro", "freight": "Freight", "commodity": "Commodity",
         "uncertainty": "Uncertainty", "disaster": "Disaster"}
t = ("**Table S2. GSCPI layer under missingness-controlled designs (exploratory)**\n\n"
     "*Panel A. Share of total mean |SHAP| by modality, LightGBM, h = 3 (percent)*\n\n"
     "| Modality | Original (1998-2026, 339 months) | Complete-case window (2017-2026, 115 months) | Masked design (2001-2026, 307 months) |\n|---|---|---|---|\n")
for m in names:
    t += f"| {names[m]} | " + " | ".join(f"{100 * sh.loc[m, c]:.1f}" for c in cols) + " |\n"
t += (f"| Spearman ρ with original feature ranking | 1.00 | {ag.loc['complete-case window', 'spearman_rho']:.2f} | "
      f"{ag.loc['masked (late series removed)', 'spearman_rho']:.2f} |\n\n")
t += ("*Panel B. MEF accuracy and modality ablation (percentage change in RMSE when a block is removed; positive = the block helps)*\n\n"
      "| Quantity | Design | h = 1 | h = 3 | h = 6 | h = 12 |\n|---|---|---|---|---|---|\n")
t += "| MEF RMSE relative to random walk | Original | " + " | ".join(f"{rel('MEF (proposed)', h):.3f}" for h in [1, 3, 6, 12]) + " |\n"
t += "| MEF RMSE relative to random walk | Masked | " + " | ".join(f"{acc[acc.h == h].rel_MEF_RW.iloc[0]:.3f}" for h in [1, 3, 6, 12]) + " |\n"
t += "| DM $p$, MEF vs random walk | Masked | " + " | ".join(f"{acc[acc.h == h].p_vs_RW.iloc[0]:.3f}" for h in [1, 3, 6, 12]) + " |\n"
for lab, key in [("all exogenous modalities (AR only)", "all exogenous modalities"), ("macro", "macro"), ("freight", "freight"),
                 ("commodity", "commodity"), ("uncertainty", "uncertainty"), ("disaster", "disaster")]:
    t += f"| Remove {lab} | Original | " + " | ".join(f"{o[(o.h == h) & (o.removed == key)]['pct_change'].iloc[0]:+.1f}" for h in [1, 3, 6, 12]) + " |\n"
    t += f"| Remove {lab} | Masked | " + " | ".join(f"{abl[(abl.h == h) & (abl.removed == key)]['pct_change'].iloc[0]:+.1f}" for h in [1, 3, 6, 12]) + " |\n"
    k = "pct_ARonly" if key.startswith("all") else f"pct_drop_{key}"
    t += f"| Remove {lab} | Original, origins from Feb 2017 | " + " | ".join(f"{cc[cc.h == h][k].iloc[0]:+.1f}" for h in [1, 3, 6, 12]) + " |\n"
pm = abl[abl.removed != "all exogenous modalities"].p_value.min()
t += ("\n*Notes:* The complete-case window uses only months in which all 106 predictors are observed. The masked design drops the eight "
      "predictors first observed after 2005 (Cass freight shipments and expenditures, the PPI for truck freight and the broad dollar index, "
      "each as one- and twelve-month growth) and starts estimation in February 2001; it is evaluated over the same 215 to 226 origins as the "
      "original. The rows labelled 'origins from Feb 2017' re-score the original forecasts on the 106 to 117 origins at which every predictor "
      f"is observed. No single-modality removal is significant in the masked design (DM $p$ ≥ {pm:.2f}).\n")
out.append(t)

# S3 ITS
T, sz = rd("rev5_its_placebo_checks.csv"), rd("rev5_its_placebo_size.csv")
short = {"COVID-19 pandemic declaration": "COVID-19", "Ever Given blocks Suez Canal": "Ever Given", "Russian invasion of Ukraine": "Russian invasion",
         "Panama Canal drought transit cap": "Panama cap", "Red Sea crisis: carriers suspend transits": "Red Sea",
         "Twelve-day Israel-Iran war": "Twelve-day war", "US-Israel war on Iran, Hormuz crisis": "War on Iran 2026"}
t = ("**Table S3. Robustness of the interrupted-time-series estimates (exploratory)**\n\n"
     "| Shock | Chokepoint | Level change, % [HAC $p$] | Placebo-calibrated $p$ | Placebo date −365 d, % [$p$] | Pre-trend break at −60 d, $p$ | Seasonally differenced, % [$p$] | Follow-up (days) |\n|---|---|---|---|---|---|---|---|\n")
for r in T.itertuples():
    cp = r.chokepoint.replace(" Strait", "").replace(" Canal", "")
    t += (f"| {short[r.event]} | {cp} | {r.actual_level_change_pct:+.1f} [{fp(r.actual_level_p)}] | {r.placebo_calibrated_p:.3f} | "
          f"{r.placebo365_level_change_pct:+.1f} [{fp(r.placebo365_level_p)}] | {fp(r.pretrend_level_p)} | "
          f"{r.seasdiff_level_change_pct:+.1f} [{fp(r.seasdiff_level_p)}] | {r.followup_days} |\n")
a = sz[sz.chokepoint == "All"].iloc[0]
t += (f"\n*Notes:* Size of the HAC test on event-free dates: across {int(a.n_placebo_dates)} placebo dates on the twelve chokepoints, "
      f"{100 * a.share_p_lt_05:.1f} percent of level changes have $p$ < 0.05 and {100 * a.share_p_lt_01:.1f} percent have $p$ < 0.01. "
      "The placebo-calibrated $p$ compares the observed absolute log level change with those at 62 event-free dates for the same chokepoint "
      "(smallest attainable value 0.016). Placebo dates one year before an event can overlap other shocks (the 2026 Hormuz placebo falls within "
      "the window of the twelve-day war). Follow-up is the number of days from the event to the end of the data (13 December 2026), capped at 365.\n")
out.append(t)

# S4 expediting
R = rd("rev6_expediting_sensitivity.csv")
cn = {"baseline: 8 + 1.5u": "8 + 1.5$u_i$ (baseline)", "fixed-heavy: 16 + 1.5u": "16 + 1.5$u_i$", "fixed-light: 4 + 1.5u": "4 + 1.5$u_i$",
      "unit-heavy: 8 + 3u": "8 + 3$u_i$", "unit-light: 8 + 0.75u": "8 + 0.75$u_i$", "fixed only: 8": "8 (fixed only)", "unit only: 1.5u": "1.5$u_i$ (unit only)"}
pn = {"20% of value (baseline)": "0.2$v_i$ (baseline)", "flat $20 per order": "\\$20 flat", "concave: 2*sqrt(value)": "2$\\sqrt{v_i}$"}
t = ("**Table S4. Sensitivity of budgeted expediting to the cost and penalty structure (exploratory)**\n\n"
     "| Expediting cost $k_i$ | Penalty $\\pi_i$ | Budget (%) | VOI, MM-RiskNet | VOI, mode rule | VOI, LightGBM (all) | MM-RiskNet minus mode rule, pp [95% CI] | MM-RiskNet minus LightGBM (all), pp [$p_{\\text{Holm}}$] |\n|---|---|---|---|---|---|---|---|\n")
for r in R.itertuples():
    t += (f"| {cn[r.cost_shape]} | {pn[r.penalty]} | {int(round(100 * r.budget_share))} | {r.VOI_MM:.3f} | {r.VOI_mode:.3f} | {r.VOI_LGBMfull:.3f} | "
          f"{r.MM_minus_mode_pp:+.2f} [{r.MM_minus_mode_lo:.2f}, {r.MM_minus_mode_hi:.2f}] | {r.MM_minus_lgbmfull_pp:+.2f} [{min(1, r.MM_minus_lgbmfull_pHolm):.3f}] |\n")
t += ("\n*Notes:* 58 test weeks, exact 0-1 knapsack in each week; intervals from a week-level bootstrap (2,000 draws). Holm adjustment across all "
      "45 settings within each comparison; with 2,000 draws the smallest attainable adjusted $p$ is 0.022, and every MM-RiskNet minus mode-rule "
      "difference attains it. The cost functions 4 + 1.5$u_i$ and 8 + 3$u_i$, and 16 + 1.5$u_i$ and 8 + 0.75$u_i$, are proportional and therefore "
      "give identical selections, because the budget is a share of total expediting cost; rescaling the penalty likewise leaves the selection unchanged.\n")
out.append(t)

# S5 promising
C, D = rd("rev8_promising_costs.csv"), rd("rev8_promising_tests.csv")
pc = C.pivot(index="ratio", columns="policy", values="mean_cost")
t = ("**Table S5. Delivery promising across cost ratios: conditional model versus lookup tables (exploratory)**\n\n"
     "| Cost ratio $c_u{:}c_o$ | Status quo | Global quantile | Mode table | Mode × market table | Conditional quantile (LightGBM) | Conditional minus mode table, % [95% CI, cost units] | $p_{\\text{Holm}}$ | Same promise as mode table (% of lines) |\n|---|---|---|---|---|---|---|---|---|\n")
for ratio in [1, 2, 3, 5, 9, 19]:
    d = D[(D.ratio == ratio) & (D.comparison == "conditional minus Mode-specific quantile table")].iloc[0]
    t += (f"| {ratio}:1 | {pc.loc[ratio, 'Scheduled days (status quo)']:.3f} | {pc.loc[ratio, 'Global quantile']:.3f} | "
          f"{pc.loc[ratio, 'Mode-specific quantile table']:.3f} | {pc.loc[ratio, 'Mode x market quantile table']:.3f} | "
          f"{pc.loc[ratio, 'Conditional quantile, LightGBM']:.3f} | {d['pct']:+.1f} [{d.lo:.4f}, {d.hi:.4f}] | {d.p_holm:.3f} | {100 * d.share_lines_same_promise:.1f} |\n")
t += ("\n*Notes:* Mean cost per order line on the 55,319 test lines; one cost unit is the cost of one day of over-promising. Intervals and $p$-values "
      "from a paired bootstrap over order lines (1,000 draws; smallest attainable Holm-adjusted $p$ 0.006). The mode × market table issues exactly "
      "the same promises as the mode table at every ratio.\n")
out.append(t)
sys.stdout.write("\n".join(out))
