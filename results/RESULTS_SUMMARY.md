# Results summary, Step 2: experiments for "From Disruption Detection to Adaptive Resilience"

Prepared 16 December 2026. This note records what was run, what was found, and where each number
lives, so that the manuscript sections (Step 3) can be written directly from it. Every number below is
read from a CSV in `results/tables/`; figure files are in `results/figures/` (300 dpi PNG). Code is in
`code/` and reruns end to end with `SCRI_DATA=<data folder> SCRI_RESULTS=<output folder> python3 <script>`.

The framework has four layers, and the experiments map onto them:

| Layer | Question | Experiment | Data |
|---|---|---|---|
| L1 Firm-level disruption detection | Will this order or shipment arrive late? | Exp 1, Exp 5 | DataCo (180,519 order lines); USAID SCMS (10,324 shipments) |
| L2 Multimodal systemic risk forecasting | Where is global supply-chain pressure heading? Is a chokepoint about to be disrupted? | Exp 2, Exp 2b | GSCPI, 26 FRED series, Pink Sheet, EPU, GPR, EM-DAT, PortWatch, GDELT |
| L3 Resilience and recovery | How deep and how long are shocks, and how do they propagate? | Exp 3 | PortWatch, GSCPI, FRED, WDI LPI |
| L4 Enterprise resource optimisation | How should predicted risk change commitments and scarce resources? | Exp 4 | DataCo |

## Cross-cutting methodological safeguards (for the Methods section)

1. **No look-ahead.** All evaluation is rolling-origin with an expanding window: quarterly folds for DataCo
   (2017Q1 to 2018Q1), monthly origins from January 2008 for GSCPI, annual folds 2022 to 2025 for
   chokepoints and 2012 to 2015 for SCMS. The chokepoint training set is purged of the last four weeks
   before each test year so that labels do not overlap.
2. **Leakage control on DataCo.** The widely used DataCo benchmark leaks the label: `Late_delivery_risk`
   is defined as actual shipping days exceeding scheduled days, and `Days for shipping (real)`,
   `Delivery Status`, `Order Status` and the shipping date are all recorded after dispatch. We drop them,
   along with profit fields. Many published studies on this dataset report accuracies above 0.97 because
   they keep these columns; our ceiling of about 0.71 accuracy (AUC 0.77) is the honest ex-ante figure and
   should be stated as such. Freight cost and insurance are excluded from SCMS for the same reason.
3. **Lagged historical encodings.** Target-rate encodings (by mode, region, country, city, customer,
   product, vendor) only use outcomes that would already have been observed: seven days for DataCo,
   sixty days for SCMS, with Bayesian shrinkage to the global mean.
4. **Pseudo-real-time macro data.** Official macro and freight releases enter with a one-month lag;
   market prices, uncertainty indices and disaster counts enter within the month. We do not have vintage
   (real-time) data, which is a stated limitation.
5. **Inference.** Diebold-Mariano tests with the Harvey-Leybourne-Newbold correction (forecasting);
   McNemar tests (classifiers at a fixed threshold); paired bootstrap of AUC differences (1,000 or 500
   resamples; week-clustered for the chokepoint panel; 12-month moving blocks for regime AUCs);
   Holm-Bonferroni correction within each family of comparisons; HAC (Newey-West) errors for the
   interrupted time series and local projections.
6. **Explainability.** TreeSHAP on the gradient-boosting component of each proposed model, aggregated
   to modality level.

Seed: 20261216. Software: Python 3.13, scikit-learn 1.10, LightGBM 4.7, XGBoost 3.4, SHAP 0.54,
statsmodels 0.15, SciPy 1.18 (HiGHS MILP).

---

## Exp 1. Late-delivery disruption detection on DataCo (L1)

**Design.** 48 ex-ante features in five groups: order attributes (20), temporal context (5),
operational load, i.e. trailing 1-day and 7-day order counts overall, by region, by mode and by
region-mode (8), lagged historical risk encodings (7), and macro context (GSCPI, VIX, WTI, freight
TSI, Cass shipments, inventory-to-sales ratio, global EPU, GPR; one-month lag) (8). Nine models.
The proposed **MM-RiskNet** is a two-level stack: LightGBM and XGBoost on all features plus a logistic
model, combined by a logistic meta-learner fitted on the last 20% of the training window, then
isotonic calibration. Test set: 55,319 order lines across four folds.

**Main results** (`exp1_dataco_summary_mean_sd.csv`, mean ± SD over folds):

| Model | AUC | PR-AUC | F1 | Accuracy | MCC | Brier | ECE |
|---|---|---|---|---|---|---|---|
| Majority class | n/a | n/a | 0.706 | 0.546 | 0.000 | 0.248 | 0.006 |
| Shipping-mode rule | 0.726 ± 0.009 | 0.744 | 0.654 | 0.691 | 0.433 | 0.198 | 0.010 |
| Logistic regression | 0.740 ± 0.014 | 0.812 | 0.670 | 0.702 | 0.450 | 0.197 | 0.029 |
| MLP (128-64) | 0.716 ± 0.013 | 0.792 | 0.670 | 0.644 | 0.284 | 0.261 | 0.199 |
| Random forest | 0.764 ± 0.012 | 0.830 | 0.694 | 0.713 | 0.459 | 0.186 | 0.031 |
| XGBoost | 0.758 ± 0.014 | 0.823 | 0.700 | 0.689 | 0.381 | 0.199 | 0.073 |
| LightGBM (raw features) | 0.762 ± 0.015 | 0.828 | 0.695 | 0.709 | 0.443 | 0.188 | 0.038 |
| LightGBM (all modalities) | **0.766 ± 0.015** | **0.831** | 0.698 | 0.706 | 0.432 | 0.187 | 0.038 |
| **MM-RiskNet (proposed)** | 0.765 ± 0.014 | 0.809 | 0.689 | **0.714** | **0.467** | **0.185** | **0.015** |

**Significance** (`exp1_dataco_pooled_tests.csv`, pooled test set, Holm-adjusted):
- MM-RiskNet beats the mode rule (ΔAUC +0.038, 95% CI 0.035 to 0.041), logistic (+0.026), MLP (+0.051),
  XGBoost (+0.007) and LightGBM raw (+0.003, p_Holm = 0.048). McNemar p < 0.001 for all of these.
- **It does not beat the random forest** (ΔAUC +0.001, CI −0.002 to +0.004, p = 0.41; McNemar p = 0.23).
- LightGBM on all modalities has a marginally higher AUC than MM-RiskNet (Δ −0.0013, CI −0.0024 to
  −0.0003). The stack's advantage is calibration (ECE 0.015 versus 0.038) and the best MCC, Brier score
  and accuracy, which matters for the downstream optimisation in Exp 4.

**Ablation** (`exp1_dataco_ablation_summary.csv`, ΔAUC versus LightGBM all modalities, mean over folds):
service class (mode, scheduled days and every derived feature) −0.233; temporal −0.034; order
attributes −0.006; historical encodings −0.005; macro −0.002; operational load −0.001.

**SHAP** (`exp1_dataco_shap_importance.csv`): shipping mode (0.92 mean |SHAP|), payment type (0.36),
lagged mode risk (0.33), order hour (0.24), scheduled days (0.18), trailing 1-day load (0.17).
By group: order 1.72, history 0.54, load 0.31, temporal 0.27, macro 0.06.

**Heterogeneity** (`exp1_dataco_by_shipping_mode.csv`): within-mode AUC is 0.99 for same-day,
0.88 for first class, but only **0.54 for second class and 0.52 for standard class** (60% of orders).

**Interpretation for the paper.** Ex-ante late-delivery risk on DataCo is dominated by the service
class promised to the customer; once mode is fixed, lateness in the two large classes is close to
unpredictable from what is known at order time. Macro context adds almost nothing at the firm level
over 2015 to 2018, a calm period for global pressure. The strong effect of payment type and order hour
probably reflects how this semi-synthetic dataset was generated and should be flagged rather than
interpreted causally.

Figures: `fig1_dataco_roc_pr.png`, `fig2_dataco_calibration.png`, `fig3_dataco_ablation.png`,
`fig4_dataco_shap_beeswarm.png`.

---

## Exp 2. Multimodal forecasting of systemic supply-chain pressure (GSCPI) (L2)

**Design.** Monthly panel 1997 to November 2026 with 106 features in six modalities: autoregressive
(8), macro (26), freight (12), commodity (30, FRED plus Pink Sheet), uncertainty (12, global EPU,
GPR and its threats and acts components, US daily EPU, VIX) and disasters (18, EM-DAT counts, deaths,
affected, damage). Direct forecasts at h = 1, 3, 6 and 12 months from 226, 224, 221 and 215 origins
(2008 onward). Fifteen forecasters. The proposed **Multimodal Expert Fusion (MEF)** trains one ridge
"expert" per modality (each with the autoregressive block) plus a LightGBM on everything, and combines
them with real-time weights proportional to discounted inverse MSE (λ = 0.9, 36-month window), using
only forecasts whose targets were already observed.

**Accuracy** (`exp2_gscpi_accuracy.csv`, RMSE, full evaluation period):

| Model | h = 1 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|
| Random walk | **0.410** | **0.748** | 0.992 | 1.248 |
| AR(p), BIC | 0.418 | 0.760 | 1.036 | 1.472 |
| Factor model (AR + 6 PCs) | 0.443 | 0.833 | 1.058 | 1.311 |
| Ridge (all) | 0.503 | 0.802 | 1.150 | 1.494 |
| Elastic net (all) | 0.451 | 0.828 | 1.044 | 1.177 |
| Random forest (all) | 0.567 | 0.883 | 1.087 | 1.297 |
| LightGBM (all) | 0.523 | 0.841 | 1.049 | 1.303 |
| Macro expert | 0.480 | 0.796 | 1.052 | **1.092** |
| Equal-weight experts | 0.446 | 0.779 | 1.001 | 1.303 |
| **MEF (proposed)** | 0.442 | 0.778 | **0.991** | 1.272 |

**Significance** (`exp2_gscpi_dm_tests.csv`, `exp2_gscpi_dm_vs_benchmarks.csv`):
- **MEF does not significantly beat the random walk at any horizon** (DM p = 0.07, 0.64, 0.99, 0.65).
  At h = 1 the random walk is better.
- At h = 1 MEF is significantly *worse* than AR(p) (DM = +2.89, Holm p = 0.04) but significantly better
  than ridge (Holm p = 0.03), random forest (0.006), LightGBM (0.02), equal weighting (0.04), and the macro
  and commodity experts. Against AR(p), MEF is slightly worse at h = 3 (0.778 vs 0.760) and better at
  h = 6 (0.991 vs 1.036) and h = 12 (1.272 vs 1.472), but none of these differences is significant. Ridge, random forest and LightGBM on all features are
  significantly worse than the random walk at h = 1 (Holm p ≤ 0.027): naive early fusion overfits.
- At h ≥ 3 no difference survives Holm correction.

**Where fusion helps** (`exp2_gscpi_accuracy.csv`, RMSE relative to random walk, by sub-period):
MEF beats the random walk in the calm 2008 to 2019 period at h = 3, 6 and 12 (0.93, 0.85, 0.94) and
in 2023 to 2026 at h = 3 and 6 (0.91, 0.86), but loses during the 2020 to 2022 COVID shock
(1.11 to 1.17). Note that AR(p) does about as well in 2008 to 2019 (0.92, 0.89, 0.89), so the calm-period
gain over the random walk is largely a mean-reversion effect, not a multimodal one. The macro expert alone reaches 0.80 to 0.92 at h = 12 in the two later periods.

**Value of the exogenous modalities** (`exp2_gscpi_modality_ablation.csv`): removing every exogenous
expert, which leaves only the autoregressive ridge expert, raises MEF's RMSE by 3.6% at h = 3, 6.0% at h = 6 and 9.0% at h = 12. Removing a
single modality changes RMSE by less than 1% except macro (+1.2%, +3.5%, +5.6% at h = 3, 6, 12); none
of the single-modality changes is significant by DM test.

**Robustness** (`exp2_mef_sensitivity.csv`): over λ ∈ {0.8, 0.9, 0.95, 1.0} and windows of 24, 36 and
60 months the relative RMSE moves by at most 0.01. A post hoc variant that adds the random walk to the
expert pool reaches parity with the random walk (relative RMSE 1.045, 1.011, 0.983, 0.994); it is
reported as a sensitivity analysis only, because it was specified after seeing the results.

**High-pressure regime detection** (`exp2_gscpi_regime_auc.csv`, GSCPI > 1 SD): AUC at h = 3 is
0.953 for MEF, 0.957 for AR(p) and 0.943 for the random walk; at h = 6, 0.904, 0.916 and 0.893;
at h = 12, 0.836, 0.855 and 0.790.

**SHAP, LightGBM h = 3** (`exp2_gscpi_shap_modality_h3.csv`): commodity 0.32, freight 0.30,
autoregressive 0.30, macro 0.24, disaster 0.20, uncertainty 0.10. Top features: current GSCPI,
12-month growth in Cass freight expenditures, three-month average disaster deaths, six-month GSCPI mean.
Caveat: the Cass series in FRED begin in 2016, so part of their importance may come from the missing-
value pattern itself.

**Interpretation for the paper.** The GSCPI is highly persistent, and the random walk is a hard
benchmark, as in the macro-forecasting literature. Multimodal fusion earns its keep in two ways: it
consistently beats the same fusion scheme restricted to autoregressive information (by 4 to 9% at medium
and long horizons), and it improves on AR(p) by 4% and 14% at h = 6 and 12, although these gains are not
significant. It does not anticipate structural breaks
such as COVID-19. MEF's weights stay close to equal (`fig6_mef_weights_h3.png`), which matches the
"forecast-combination puzzle".

Figures: `fig5_gscpi_forecasts.png`, `fig6_mef_weights_h3.png`, `fig7_gscpi_shap_beeswarm.png`,
`fig8_gscpi_relative_rmse.png`.

---

## Exp 2b. Multimodal early warning of chokepoint disruptions (L2)

**Design.** Weekly panel of 25 chokepoints (those averaging at least 10 transits a day), 2019 to 2025:
8,600 chokepoint-weeks with 444 disruption onsets (5.2%). An onset is defined as a week in which any of
the next four weeks falls below 75% of the trailing 26-week median transit count while the current
week is not disrupted. Modalities: port/AIS (15 features), news from GDELT tone and volume (12),
geopolitical and policy (8, daily GPR acts and threats, US EPU), market (11, Brent, WTI, gas, VIX, USD),
disasters (5, EM-DAT events in the littoral states and globally), and calendar (2). The proposed
**MM-EWS** is LightGBM on all modalities.

**Results** (`exp2b_chokepoint_summary.csv`, `exp2b_chokepoint_pooled_tests.csv`):

| Model | AUC (fold mean) | PR-AUC (fold mean) | Pooled AUC [95% CI] |
|---|---|---|---|
| Persistence (1 − current ratio) | 0.671 | 0.112 | 0.662 [0.624, 0.701] |
| Seasonal climatology | 0.701 | 0.178 | 0.700 [0.674, 0.728] |
| Logistic (port only) | 0.713 | 0.166 | 0.682 |
| Logistic (all modalities) | 0.685 | 0.148 | 0.655 |
| LightGBM (port only) | **0.815** | 0.378 | **0.818** [0.789, 0.847] |
| **MM-EWS (all modalities)** | 0.811 | **0.407** | 0.807 [0.775, 0.840] |

- MM-EWS beats persistence, climatology and both logistic models (ΔAUC +0.11 to +0.15, week-clustered
  bootstrap Holm p < 0.001; McNemar p < 0.001).
- **It does not beat port-only LightGBM on AUC** (ΔAUC −0.010, CI −0.025 to +0.005, p = 0.21). Adding
  the exogenous modalities raises fold-mean PR-AUC from 0.378 to 0.407 (+0.03), which is a gain on the
  rare-event metric but not a significant one.
- Ablation (`exp2b_chokepoint_ablation_summary.csv`): dropping port features cuts AUC to 0.749 and
  PR-AUC to 0.203; dropping any one exogenous modality costs at most 0.008 AUC and 0.018 PR-AUC.
- SHAP by modality: port 2.73, news 0.76, market 0.54, geopolitical 0.50, calendar 0.49, disaster 0.22.

**Case study, Red Sea 2023-24** (`fig9_chokepoint_case_redsea.png`). The model, trained on 2019 to 2022,
**did not anticipate** the December 2023 collapse at Bab el-Mandeb or Suez: predicted onset probability
stayed near zero beforehand. It did raise probabilities (0.3 to 0.5) around the smaller April 2024
dip. Early warning of an unprecedented geopolitical closure from these signals is not demonstrated, and
the manuscript should say so plainly.

---

## Exp 3. Resilience and recovery around shocks (L3)

**(a) Chokepoint event studies** (`exp3_chokepoint_event_resilience.csv`; 7-day moving average
relative to the median of the eight weeks before the event; trough searched within 180 days;
recovery means 14 consecutive days at 95% of baseline or more; resilience index R = 1 − mean
performance deficit over 180 days; interrupted time series ±120 days with day-of-week dummies and
HAC errors).

| Event (date) | Chokepoint | Depth | Days to trough | Days to recovery | R | ITS level change |
|---|---|---|---|---|---|---|
| Ever Given (2021-03-23) | Suez | 70% | 6 | 11 | 0.96 | −23% (p = 0.25) |
| Russian invasion (2022-02-24) | Bosporus | 42% | 16 | 197 | 0.86 | −28% (p < 0.001) |
| Russian invasion | Kerch | 79% | 11 | 33 | 0.91 | −48% (p = 0.03) |
| Panama drought cap (2023-07-30) | Panama | 43% | 179 | not recovered | 0.86 | +10% (p = 0.02; decline was gradual) |
| Red Sea suspensions (2023-12-15) | Bab el-Mandeb | 63% | 115 | not recovered | 0.48 | −37% (p < 0.001) |
| Red Sea suspensions | Suez | 53% | 140 | not recovered | 0.59 | −23% (p = 0.001) |
| Red Sea suspensions | Cape of Good Hope | +176% surge | n/a | n/a | 1.00 | +32% (p = 0.001) |
| Twelve-day Israel-Iran war (2025-06-13) | Hormuz | no step change | n/a | n/a | n/a | −10% (p = 0.06) |
| US-Israel war on Iran (2026-02-28) | Hormuz | 98% | 70 | not recovered (≥ 280 days) | 0.14 | −95% (p < 0.001) |
| US-Israel war on Iran | Bab el-Mandeb, Suez | no significant change | | | | p > 0.4 |
| COVID-19 declaration (2020-03-11) | seven chokepoints | 12 to 28% | 41 to 180 | 47 to 235 | 0.87 to 1.00 | none significant (largest: Panama −12%, p = 0.27) |

Key messages: closure-type geopolitical shocks (Red Sea 2023, Hormuz 2026) produce deep and persistent
losses with no recovery within the observation window, while accident-type shocks (Ever Given) recover
within days. Traffic reroutes rather than disappears: Cape of Good Hope transits nearly tripled after
December 2023. The 2026 Hormuz closure is the most severe chokepoint disruption in the 2019 to 2026
PortWatch record. (Dates: carriers suspended Red Sea transits mid-December 2023; the US-Israel campaign
against Iran began on 28 February 2026, and Hormuz transits fell from about 100 a day to near zero
within three days.) Note for the Hormuz twelve-day war row: the depth reported in the CSV (47%) reflects
a seasonal winter dip, not the war; the ITS shows no significant step.

**(b) Port-level COVID-19 resilience** (`exp3_port_covid_resilience.csv`, `exp3_port_resilience_vs_LPI.csv`;
top 60 ports, 540-day horizon): median depth 30% (IQR 20 to 42%), median recovery 153 days (IQR 63 to
211), 97% of ports recovered, median R = 0.94. The country Logistics Performance Index does **not**
predict port resilience (Spearman ρ = −0.10 with R, p = 0.47; ρ = 0.17 with recovery days, p = 0.20;
n = 56 to 58).

**(c) Regimes in systemic pressure** (`exp3_gscpi_markov_switching.csv`, `exp3_gscpi_episodes.csv`):
a two-state Markov-switching model separates a low-pressure regime (mean −0.40 SD, variance 0.17,
expected duration 67 months, 78% of months) from a high-pressure regime (mean 1.45 SD, variance 1.31,
expected duration 21 months). Episodes above 1 SD: 2020-02 to 2020-08 (peak 3.38, AR(1) half-life 12.9
months), 2020-12 to 2023-01 (peak 4.43 in December 2021, half-life 4.6 months, 14 months from peak to
below zero), and two in 2026 (peaks 1.80 in April and 1.34 in September).

**(d) Propagation to enterprise resources** (`exp3_local_projections.csv`; local projections, 3 lags,
HAC errors, 1998 to 2026). A one-SD GSCPI shock raises producer prices by 2.1% after 6 months, 3.4% after
12 and 3.8% after 18 (p < 0.02), and consumer prices by 0.37%, 0.69% and 0.85% (p = 0.08, 0.02, < 0.001).
No significant response in manufacturing output, manufacturing employment or the inventory-to-sales
ratio at any horizon. A one-SD geopolitical-risk (GPR) shock has no significant effect on the GSCPI.

Figures: `fig11_event_studies_chokepoints.png`, `fig12_gscpi_regimes.png`, `fig13_local_projections.png`,
`fig14_port_resilience_lpi.png`.

---

## Exp 4. Enterprise resource optimisation under predicted risk (L4)

All predictions are out-of-sample from the same four folds as Exp 1.

**(a) Risk-aware delivery promising** (`exp4a_delivery_promising.csv`,
`exp4a_delivery_promising_paired_tests.csv`). The quoted lead time is the newsvendor quantile of
predicted shipping days at critical ratio c_u/(c_u + c_o); the cost is c_u per day late plus c_o per
day of over-promise.

| Cost ratio c_u:c_o | Policy | Mean cost | On-time rate | Mean promised days |
|---|---|---|---|---|
| 3:1 | Scheduled days (status quo) | 3.13 | 42.7% | 2.94 |
| 3:1 | Global quantile | 2.13 | 84.2% | 5.00 |
| 3:1 | Mode-specific quantile | 1.46 | 84.2% | 4.33 |
| 3:1 | Conditional quantile, LightGBM (proposed) | 1.46 | 86.9% | 4.43 |
| 9:1 | Status quo | 8.68 | 42.7% | 2.94 |
| 9:1 | Proposed | 1.60 | 99.7% | 5.08 |

Risk-aware promising cuts expected cost by 24% (1:1), 53% (3:1) and 82% (9:1) against the status quo and
by 30 to 36% against a single global quantile (all p < 0.001). Against the strong mode-specific
quantile the gain is tiny: −0.8% at 1:1 and −1.0% at 9:1 (both p < 0.001), and none at 3:1 (+0.2%,
p = 0.36). The status quo promises are met for only 43% of order lines.

**(b) Budget-constrained expediting** (`exp4b_expediting_knapsack.csv`). Each week, a 0-1 knapsack chooses
which orders to expedite (cost $8 plus $1.50 per unit) to maximise expected avoided penalty (20% of
order value if late), under a budget equal to 5 to 30% of the cost of expediting every order;
solved exactly by MILP (HiGHS) over 56 weeks and 4 budgets. Realised value is scored on observed outcomes.

| Budget | Random | Highest value | Mode rule | LightGBM raw | **MM-RiskNet** | Oracle |
|---|---|---|---|---|---|---|
| 5% | 3.9% | 10.0% | 13.8% | 14.1% | **14.2%** | 17.3% |
| 10% | 8.7% | 18.1% | 24.0% | 24.6% | **24.6%** | 31.0% |
| 20% | 18.8% | 32.6% | 41.0% | 41.7% | 41.8% | 53.4% |
| 30% | 28.8% | 45.6% | 53.9% | 54.6% | **55.2%** | 71.9% |

(share of total late-delivery penalty avoided). The proposed policy captures 61 to 77% of the value of
perfect information (value-of-information index = (policy − random)/(oracle − random)), against 58 to
74% for the mode rule and 39 to 46% for value-only targeting. Its edge over LightGBM is negligible
(≤ 0.6 points); over the mode rule it is 0.4 to 1.3 points of penalty share, which is 2.1 to 2.8% more
avoided penalty. These comparisons are descriptive; no significance test was run on (b).

Figure: `fig15_resource_optimization.png`.

---

## Exp 5. External validation on USAID SCMS shipments (L1)

**Design.** Target: delivered after the scheduled date (11.5% overall; 8 to 18% in the test years).
Features fixed at planning time: 12 categorical attributes (country, vendor, mode, INCO term, product
group, and so on), quantities, values, weight, planned lead time from purchase order, ASN line count,
five lagged historical encodings and five macro covariates. Annual folds, 2012 to 2015
(5,090 test shipments).

| Model | AUC (fold mean ± SD) | PR-AUC | Pooled AUC [95% CI] |
|---|---|---|---|
| Prior rate | 0.500 | 0.133 | n/a |
| Logistic | 0.699 ± 0.080 | 0.256 | 0.704 [0.686, 0.721] |
| **Random forest** | **0.745 ± 0.101** | **0.280** | **0.754** [0.739, 0.770] |
| LightGBM (raw) | 0.724 ± 0.120 | 0.275 | 0.736 |
| LightGBM (all) | 0.723 ± 0.087 | 0.261 | 0.722 |
| **MM-RiskNet (proposed)** | 0.733 ± 0.075 | 0.253 | 0.682 [0.664, 0.700] |

**The proposed stack does not transfer well.** It has the lowest year-to-year variance, but its pooled
AUC is significantly below every non-trivial baseline (ΔAUC −0.072 against random forest, p < 0.001).
The isotonic calibration step, fitted on a small and non-stationary validation slice, produces
year-specific probability scales that do not pool. The historical-encoding and macro groups help in some
years and hurt in others (mean ΔAUC +0.003 and +0.007). The most important features are vendor
history, vendor identity, fulfilment route by mode, consignment size and country.

Figure: `fig16_scms_shap.png`.

---

## Honest bottom line for the Discussion

1. **Supported:** the layered framework works end to end. Multimodal fusion beats the same fusion
   scheme restricted to autoregressive information by 4 to 9% at 3 to 12 months. Risk-aware decisions cut promising costs by
   53 to 82% against the status quo and capture about two-thirds to three-quarters of the value of
   perfect information in expediting. Closure-type shocks are deeper and more persistent than
   accident-type shocks. Supply-chain pressure passes through to producer and consumer prices but not
   to output.
2. **Not supported:** (i) beating a random walk for GSCPI; (ii) exogenous modalities significantly
   improving chokepoint early warning over AIS signals alone; (iii) anticipating the Red Sea closure;
   (iv) the stacked detector beating a well-tuned random forest or gradient-boosting model on
   discrimination, especially out of domain on SCMS. In-domain, the stack's contribution is calibration.
3. **Limitations to state:** DataCo is semi-synthetic, and much of it is unpredictable ex ante; GDELT
   coverage is partial (6 of 18 planned timelines); no vintage macro data; Cass freight series start in
   2016; PortWatch begins in 2019, so the chokepoint panel has few independent shock episodes; EM-DAT
   2026 entries are provisional; the expediting cost model is assumed, not observed; the Exp 2 random-walk
   pool variant is post hoc.

## File index

- Code: `common.py` (paths, plotting, DM, McNemar, bootstrap, Holm, ECE), `panel.py` (monthly and
  weekly panel builders), `dataco_features.py`, `exp1_dataco_detection.py`, `exp2_gscpi_forecasting.py`,
  `exp2_sensitivity.py`, `exp2b_chokepoint_early_warning.py`, `exp3_resilience.py`,
  `exp4_resource_optimization.py`, `exp5_scms_external_validation.py`.
- Run order: exp1 (writes `exp1_oof_proposed.npy`, which exp4 uses), exp2, exp2_sensitivity, exp2b, exp3,
  exp4, exp5. Running time on 4 CPU cores: about 45 min for exp1, 13 min for exp2, 5 min for exp4,
  under 2 min for each of the others.
- Logs: `results/logs/`.
- EM-DAT licence: only aggregated counts derived from EM-DAT are stored in the results; the raw export
  is not redistributed.
