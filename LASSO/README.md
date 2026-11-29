# LASSO reproducibility

This folder contains the MuSPAD LASSO model, its time-only baseline, and the extended rolling-origin analysis with current incidence as a predictor. The scripts support reproduction of the LASSO results in main-text Table 1 and supplementary Tables S6 and S8–S13.

## Scripts and their relationship

| Script | Purpose |
| --- | --- |
| `LASSO_model_levelcount_log_scale_all_cities_varsubsetbasic_without_cities_var_imp.R` | Original MuSPAD fitting procedure; saves observed/predicted incidence |
| `LASSO_model_only_time_log_all_cities.R` | Original time-only fitting procedure; saves observed/predicted incidence |
| `lasso_fullmetrics_2026-10-02.R` | Table 1 and S6 metrics and bootstrap CIs |
| `lasso_pointcalibration_2026-10-02.R` | Table S13 calibration intercept/slope, CIs and joint test |
| `lasso_rolling_origins_revision.R` | Extended rolling-origin fitting, metrics and bootstrap CIs |
| `lasso_export_predictions_RData.R` | Exports rolling-origin predictions to RData for comparison figures |

The full-metrics and calibration scripts derive results from the predictions saved by the original fitting scripts. They also accept the original saved predictions without refitting. The full-metrics and rolling-origin scripts calculate bootstrap intervals directly, so separate bootstrap scripts and saved bootstrap draws are unnecessary.

## Inputs needed to reproduce the original results

Only the original saved predictions are required:

- `LASSO_7day_MuSPAD.RData`, containing `graph_LASSO_7day_M`.
- `LASSO_7day_baseline.RData`, containing `graph_LASSO_7day_BL`.

These must include training and test observations, dates, and predictions
(columns `time`, `Incidence`, `set`, `real_vs_pred`). The scripts expect 251
training and 27 test observations per model.

The two prediction files are shared repository inputs at
`Compare_models/Graphics/Predicted_values/fullData/`. The modeling dataset is needed only for optional refitting of these original models. Result CSVs and bootstrap draws can be regenerated.

## Reproduce the tables from the original predictions

From the repository root, using R 4.3 or later:

```sh
export LASSO_PRED_DIR="$PWD/Compare_models/Graphics/Predicted_values/fullData"
Rscript LASSO/lasso_fullmetrics_2026-10-02.R
Rscript LASSO/lasso_pointcalibration_2026-10-02.R
```

Both scripts use base R. They run independently and write their CSV results
(and the calibration plot) into `LASSO/repro_results/`; this directory is created
when needed. No pre-existing output CSVs or bootstrap files are required.
For inputs elsewhere, set `LASSO_PRED_DIR`; optionally set `LASSO_OUT_DIR` for
a different output directory.

The metrics script computes RMSE, sMAPE (0-2 scale), MAE, MASE, R2 and MAPE.
MASE uses the training-series one-step persistence MAE. Test-metric 95% CIs use
10,000 moving-block bootstrap replicates, block length seven observations,
seed 42; IID intervals are included for comparison. Blocks follow observation
order, which includes gaps in calendar dates. These CIs quantify test-observation
resampling uncertainty, conditional on the saved model predictions.

Calibration fits observed incidence against predicted incidence
by OLS, with t-based coefficient CIs and a joint test of intercept=0, slope=1.
The scripts compare current predictions with published reference values and
warn about differences rather than forcing the reported numbers.

## Optional: refit the models

Install `tidyverse`, `glmnet`, `missForest` and `Metrics`. Supply the original
modeling RData file containing `df_ts_inc` via `LASSO_DATA_FILE`, or place it in
`Datasets/` with a name matching `binary_classnumber_var_subset_missing_zero`.
The two fitting scripts preserve the original chronological training/test split,
log-incidence target, lambda selection and back-transformed predictions.

For example, from the repository root in PowerShell:

```powershell
$env:LASSO_DATA_FILE = 'C:/path/to/original_modeling_data.RData'
$env:LASSO_PRED_DIR = 'C:/path/to/new_predictions'
$env:LASSO_SEED = '42'
Rscript LASSO/LASSO_model_levelcount_log_scale_all_cities_varsubsetbasic_without_cities_var_imp.R
Rscript LASSO/LASSO_model_only_time_log_all_cities.R
Rscript LASSO/lasso_fullmetrics_2026-10-02.R
Rscript LASSO/lasso_pointcalibration_2026-10-02.R
```

Use a separate prediction directory to preserve the original saved run.
The original fits were unseeded; `LASSO_SEED` is optional for repeatable new
fits.

## Extended rolling-origin analysis

`lasso_rolling_origins_revision.R` evaluates the four manuscript configurations
(`MuSPAD`, `time_only`, `MuSPAD_incidence_no_time`, `incidence_today`) at five
forecasting origins (65%, 67.5%, 75%, 80% and 100%). It requires `glmnet`,
`missForest` and `tidyverse`.

Configure the following input paths (some inputs must be supplied separately):

| Variable | Input or purpose |
| --- | --- |
| `LASSO_DATA_FILE` | Prepared modeling RData containing `df_ts_inc` |
| `LASSO_CITY_CSV` | `Time_series_data_all_cities_levelcount_varsubset_basic_binary_classnumber_2024-12-06.csv` |
| `LASSO_RKI_CSV` | `COVID-19-Faelle_7-Tage-Inzidenz_Landkreise.csv` |
| `LASSO_LSTM_SPLITS` | `LSTM_original_origin_dates.csv` |
| `LASSO_ROLL_OUT` | Output directory |

From the repository root, after configuring the input paths:

```sh
export LASSO_ROLL_OUT="$PWD/LASSO/rolling_origin_results_revision"
export LASSO_MODELS="incidence_today,time_only,MuSPAD,MuSPAD_incidence_no_time"
Rscript LASSO/lasso_rolling_origins_revision.R
```

The script writes `splits.csv`, `predictions.csv`, `selected_lambdas.csv`,
`metrics_train_test_ci.csv` and `metrics_train_test_wide.csv`. Test CIs use
10,000 moving-block bootstrap replicates with a block length of seven observations
by default. Use a separate output directory for new runs.

For the original MuSPAD and time-only models at the 100% origin, the manuscript
retains results from the original saved predictions rather than the new refits.

## Export predictions

`lasso_export_predictions_RData.R` converts `predictions.csv` into four RData
prediction files per origin (65%, 67.5%, 75% and 80%) under
`Compare_models/Graphics/Predicted_values/`.

Set `LASSO_ROLL_OUT` to the same directory as for the fitting script and adapt
the shared-drive output path in the export script before running:

```sh
Rscript LASSO/lasso_export_predictions_RData.R
```

Existing matching files are backed up before replacement. The original full-data
predictions are preserved; the two additional incidence-based configurations at
the 100% origin must currently be exported separately.
