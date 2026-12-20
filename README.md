# Code: predictive supply-chain risk intelligence experiments

Replication code and results for the article *From Disruption Detection to Adaptive Resilience* (submitted to *Supply Chain Analytics*). Code is in `code/`, result tables and figures in `results/`, and the record of every source dataset in `data/` (no raw data; see [DATA.md](DATA.md)).

Python 3.13. Install with `pip install -r code/requirements.txt`.

Set two environment variables, then run the scripts in order from `code/`:

```
export SCRI_DATA=/path/to/data        # folder rebuilt as described in DATA.md
export SCRI_RESULTS=/path/to/results  # output folder (tables/, figures/ are created)
python3 exp1_dataco_detection.py          # ~45 min on 4 cores; writes exp1_oof_proposed.npy used by exp4
python3 exp2_gscpi_forecasting.py         # ~13 min
python3 exp2_sensitivity.py               # seconds; reads exp2 forecasts
python3 exp2b_chokepoint_early_warning.py # ~1 min
python3 exp3_resilience.py                # seconds
python3 exp4_resource_optimization.py     # ~5 min
python3 exp5_scms_external_validation.py  # ~2 min; also writes results/shap/exp5_scms.npz
python3 shap_export.py                    # ~3 min; SHAP matrices for Exp 1 and Exp 2 (checked against the stored tables)
python3 fig_framework.py                  # Figure 1 (framework schematic)
python3 make_pub_figures.py               # composite publication figures and readable SHAP plots
```

| File | Purpose |
|---|---|
| common.py | Paths, plotting style (validated palette), Diebold-Mariano (HLN), McNemar, bootstrap CIs, paired bootstrap, Holm, ECE |
| panel.py | Monthly multimodal panel (GSCPI, FRED, Pink Sheet, EPU, GPR, EM-DAT) and daily/weekly loaders (PortWatch, GDELT, markets) |
| dataco_features.py | Ex-ante DataCo feature builder shared by Exp 4 |
| exp1_* ... exp5_* | One script per experiment; see RESULTS_SUMMARY.md |
| labels.py | Readable names for model features, used in figures |
| shap_export.py | Re-creates the Exp 1 and Exp 2 SHAP matrices without rerunning the experiments |
| fig_framework.py, make_pub_figures.py | Publication figures (manuscript Figures 1, 4, 5, 7, 10, 13 and S1-S4) |

Random seed 20261216 throughout. All evaluation is rolling-origin; see the summary for leakage controls.

## Revision 1 analyses (response to review, 18 Dec 2026)
- `rev1_scms_recalibration.py`: refits MM-RiskNet on SCMS under isotonic, Platt, temperature and no second-stage calibration, plus a no-refit variant. Reports fold, within-year and pooled AUC, with a year-stratified bootstrap against the random forest. Output: `rev1_*.csv`.
- `rev2_stacking_audit.py`: audits how MM-RiskNet is deployed on DataCo. Compares the original (refit), no-refit and cross-fitted meta-learner and calibrator. Output: `rev2_*.csv`.
- `rev3_expediting_inference.py`: re-solves the weekly knapsacks and stores the avoided penalty for each week. A week-level bootstrap (2,000 draws) gives CIs and Holm-adjusted tests. Output: `rev3_*.csv`.
- Run the scripts one at a time. Running them in parallel on 4 cores slows LightGBM down badly.

## Revision 2 analyses (second review, 20 Dec 2026)
Each script reads the data or earlier outputs and writes `rev4_*` to `rev8_*` tables; run them one at a time after the main experiments and Revision 1.
- `rev4_gscpi_missingness.py` (~3 min): GSCPI layer under a complete-case window (all predictors observed, from 2017-02) and a masked design (late-starting predictors removed, estimation from 2001-02). SHAP shares, rank agreement, full MEF re-evaluation and modality ablation. Supplementary Table S2.
- `rev5_its_placebo.py` (~5 min): ITS placebo dates, size of the HAC test on event-free dates, placebo-calibrated p-values, pre-trend breaks, seasonally differenced ITS and follow-up/censoring. Table 7 and Supplementary Table S3.
- `rev6_optimization_sensitivity.py` (~20 min): expediting under nine cost and penalty structures and five budgets, with a week-level bootstrap. Needs `results/rev3_orders.pkl` from `rev3_expediting_inference.py`. Supplementary Table S4.
- `rev7_scms_primary_metric.py` (~2 min): SCMS within-year AUC and pooled AUC after real-time and oracle recentring for every model. Table 10.
- `rev8_promising_sensitivity.py` (~5 min): delivery promising over cost ratios 1 to 19, conditional quantile versus mode and mode x market lookup tables. Supplementary Table S5.
- `rev_make_supp_tables.py`: writes Supplementary Tables S2-S5 (markdown) from the tables above.
- `make_pub_figures.py` now computes Figure 7 ratios from unrounded RMSEs and prints three decimals.

