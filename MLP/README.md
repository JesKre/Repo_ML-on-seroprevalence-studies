# MLP scripts and reproduction of manuscript tables

This folder contains the original MLP analyses and the additional scripts
for the ten-seed performance results, including the rolling-origin evaluation.
The shared saved predictions are in
[`Compare_models/Graphics/Predicted_values/`](../Compare_models/Graphics/Predicted_values/).
The [DP reproduction workflow](Table_reproduction_DP/MLP_with_DP/README.md)
remains in its separate folder.

## Scripts in this folder

| Script | What it does | Relationship to the tables |
| --- | --- | --- |
| [Keras_MuSPAD_Expl_cluster_incidence.R](Keras_MuSPAD_Expl_cluster_incidence.R) | MuSPAD MLP: imputation, scaling, preliminary training/validation, final fitting and cluster-specific explanations | Fitting/explainability analysis |
| [Keras_only_time.R](Keras_only_time.R) | Time-only MLP baseline with preliminary and final fitting | Baseline model |
| [DP_Analysis/Keras_MuSPAD_compare_DP_10foldcv_Expl.R](DP_Analysis/Keras_MuSPAD_compare_DP_10foldcv_Expl.R) | Non-private RMSprop/Adam comparison over ten folds, including SHAP/LIME explanations | Comparator for the DP work; does not implement DP-SGD |
| [DP_Analysis/DP_SGD_MuSPAD_diffOpt_diffSigma_xfold_Expl.R](DP_Analysis/DP_SGD_MuSPAD_diffOpt_diffSigma_xfold_Expl.R) | Original gradient-clipping/noise implementation, optimizer comparisons and explanation analysis | Reference for the separate DP reproduction workflow |
| [repro_mlp_k2.R](repro_mlp_k2.R) | Ten-seed Keras-2 grid: three input treatments, one to four hidden layers and 30/45/60 epochs; saves test predictions and observed series | Produces test predictions for the selected MuSPAD and baseline configurations |
| [repro_mlp_k2_trainfull_rmse.R](repro_mlp_k2_trainfull_rmse.R) | Ten-seed rerun of the selected four-layer, 30-epoch models; saves full-training-block predictions | Supplies training predictions for the performance and stability summaries |
| [MLP_generate_tables.R](MLP_generate_tables.R) | Loads the two seed prediction objects and calculates metrics, seed variability, bootstrap CIs and OLS calibration | Generates the corresponding MLP results in Tables 1, S6, S7 and S13; `--from-runs` first creates the prediction objects from fresh fitting outputs |
| [mlp_rolling_origins_revision.R](mlp_rolling_origins_revision.R) | MLP fitting across five forecasting origins | Extended performance evaluation |
| [mlp_reinfer_predictions.R](mlp_reinfer_predictions.R) | Generation of training and test predictions from saved models | Supplies predictions for performance evaluation |
| [mlp_export_predictions_RData.R](mlp_export_predictions_RData.R) | Export of predictions to RData files | Supplies predictions for figures and tables |
| [mlp_rolling_origins_metrics.R](mlp_rolling_origins_metrics.R) | Calculation of performance metrics, seed variability and bootstrap CIs from saved predictions | Rolling-origin performance results in Tables 1 and S6–S12 |

## Workflow 1: regenerate the reported table rows

For the MuSPAD with time and time-only configurations at the 100% forecasting origin, the required files are in `Compare_models/Graphics/Predicted_values/fullData/`:

- `MLP_7day_MuSPAD_seeds.RData`: object `graph_MLP_7day_M_seeds`.
- `MLP_7day_baseline_seeds.RData`: object `graph_MLP_7day_BL_seeds`.

Each object contains observed and predicted incidence, date, training/test
label and seed ID for ten seeds: 251 training and 27 test observations per seed.
Another prediction directory can be supplied with `MLP_PRED_DIR`.

With base R, from the repository root:

```sh
Rscript MLP/MLP_generate_tables.R
```

The original modeling dataset and TensorFlow are not needed for this step.
No saved result CSVs or bootstrap files are required. The script writes:

| Output directly in `MLP/` | Contents | Manuscript table |
| --- | --- | --- |
| `MLP_table1.csv` | Training RMSE/sMAPE mean and SD; averaged-test-prediction metrics with bootstrap CIs | Table 1 |
| `MLP_tableS3.csv` | Corresponding MAE, MASE and R² results | Table S6 |
| `MLP_tableS4.csv` | Training mean/SD and test point estimates with between-seed metric SDs | Table S7 |
| `MLP_tableS5.csv` | Calibration intercept/slope and 95% CIs; joint test of intercept = 0 and slope = 1 | Table S13 |

The output filenames retain their original naming convention, while the table references correspond to the revised manuscript.

These outputs reproduce the corresponding MLP results for the MuSPAD with time and time-only configurations at the 100% forecasting origin. For the extended performance evaluation across all five forecasting origins and four input configurations, see the rolling-origin evaluation section below.

## Workflow 2: refit from modeling data

For a new fit, supply an RData file containing `df_ts_inc`, with incidence in
column 1, `time_day` in column 2 and the expected predictor columns. The real
modeling dataset is the input used for the manuscript analysis. The file
[`../Artificial_datasets/Artificial_data_MuSPAD_time_agnostic.RData`](../Artificial_datasets/Artificial_data_MuSPAD_time_agnostic.RData)
contains an artificial counterpart (279 rows, 123 columns) and can demonstrate
the same workflow, but its fitted results are not the manuscript's results.

Refitting requires R packages `missForest`, `glmnet`, `reticulate`, `tensorflow`
and legacy `keras`, plus a Keras-2 environment: TensorFlow 2.15.1,
Keras 2.15.1; R keras 2.16.1 was used. `MLP_PYTHON` specifies that environment's
Python executable.

From the repository root in PowerShell:

```powershell
$env:MLP_DATA_FILE = (Resolve-Path 'Artificial_datasets/Artificial_data_MuSPAD_time_agnostic.RData').Path
$env:MLP_PYTHON = 'C:/path/to/tensorflow_environment/Scripts/python.exe'
$env:MLP_PRED_DIR = (Resolve-Path 'MLP').Path

Rscript MLP/repro_mlp_k2.R
Rscript MLP/repro_mlp_k2_trainfull_rmse.R
Rscript MLP/MLP_generate_tables.R --from-runs
```

The first script generates the grid test predictions and observed series; the second generates the selected models' training predictions. The third combines them into the two seed RData objects and generates all four table CSVs.

The example directs artificial-data prediction objects into `MLP/`, preserving the shared original prediction files. For a later table regeneration from the saved manuscript predictions, point `MLP_PRED_DIR` back to `Compare_models/Graphics/Predicted_values/fullData/`.

Generated fitting CSVs and table CSVs default to `MLP/`. `MLP_RUN_DIR` can change the fitting-output location.

## Rolling-origin evaluation

The MLP performance evaluation covers five forecasting origins (65%, 67.5%, 75%, 80% and 100%) and four input configurations:

- MuSPAD with time.
- Time only.
- MuSPAD with current incidence (without time).
- Current incidence only.

The corresponding saved predictions are available in the five subdirectories of
[`Compare_models/Graphics/Predicted_values/`](../Compare_models/Graphics/Predicted_values/).

| Input configuration | 65%, 67.5%, 75% and 80% origins | 100% origin |
| --- | --- | --- |
| MuSPAD with time | `MLP_MuSPAD_time_no_inc_seeds.RData` | `MLP_7day_MuSPAD_seeds.RData` |
| Time only | `MLP_time_only_seeds.RData` | `MLP_7day_baseline_seeds.RData` |
| MuSPAD with current incidence (without time) | `MLP_MuSPAD_incidence_no_time_seeds.RData` | `MLP_MuSPAD_incidence_no_time_seeds.RData` |
| Current incidence only | `MLP_incidence_only_seeds.RData` | `MLP_incidence_only_seeds.RData` |

For the MuSPAD with time and time-only configurations at the 100% origin, the predictions from the original analysis are retained.

### Reproduction of performance metrics

The performance metrics can be reproduced directly from the saved predictions,
without access to the original modeling dataset or TensorFlow.

From the repository root:

```sh
Rscript MLP/mlp_rolling_origins_metrics.R
```

The script calculates RMSE, sMAPE, MAE, MASE and R². Training metrics are calculated separately for each of the ten seeds and summarized by their mean and standard deviation. Test metrics are calculated from seed-averaged predictions, with 95% moving-block bootstrap confidence intervals. Between-seed variability is also calculated separately.

The test evaluation windows contain 17, 18, 20, 22 and 27 observations for the five forecasting origins, respectively.

The output is saved to:

`MLP/results/metrics/MLP_rolling_origins_metrics.csv`

These results correspond to the MLP performance metrics reported in Tables 1 and S6–S12.

The prediction directory and metrics output directory can be changed using `MLP_PRED_DIR` and `MLP_METRICS_DIR`, respectively.

### Refitting and prediction export

The following scripts provide the model fitting, prediction and export workflow:

1. `mlp_rolling_origins_revision.R`: fits the MLP models across the forecasting origins using ten random seeds.
2. `mlp_reinfer_predictions.R`: generates training and test predictions from the saved models and preprocessing artifacts.
3. `mlp_export_predictions_RData.R`: exports the predictions into the RData format used for the performance evaluation and figures.

The selected MLP architecture uses four hidden layers with ten units per layer and 30 training epochs.

The fitting workflow requires the original modeling dataset and the corresponding incidence data. The Keras-2 environment described above is used for model fitting and prediction.

The input data and Python executable can be specified using the following environment variables:

| Environment variable | Description |
| --- | --- |
| `MLP_DATA_FILE` | Path to the RData file containing the modeling dataset |
| `MLP_CITY_CSV` | Path to the city-level incidence data |
| `MLP_RKI_CSV` | Path to the RKI incidence data |
| `MLP_PYTHON` | Python executable for the Keras-2 environment |
| `MLP_RUN_DIR` | Directory for fitting outputs and saved model artifacts |
| `MLP_LP_STAMP` | Identifier for the fitting outputs |

After configuring the input paths, run the following commands from the repository root:

```sh
Rscript MLP/mlp_rolling_origins_revision.R
Rscript MLP/mlp_reinfer_predictions.R
Rscript MLP/mlp_export_predictions_RData.R
```

By default, the fitting outputs are stored in `MLP/results/refit/` and the exported prediction files in `MLP/results/Predicted_values_export/`. The fitting-output directory should be empty before starting a new fit.

The export workflow preserves the existing manuscript prediction files. To evaluate the newly exported predictions, set `MLP_PRED_DIR` to the corresponding export directory.

As neural network training may exhibit numerical variability across computational environments, the saved predictions are provided to enable direct reproduction of the reported performance results.

## Differential-privacy tables

The differential-privacy results use the dedicated workflow in
[Table_reproduction_DP/MLP_with_DP/](Table_reproduction_DP/MLP_with_DP/).

Follow its [README](Table_reproduction_DP/MLP_with_DP/README.md) for inputs,
environment and commands. It adapts the original DP script's Adam validation
phase into ten seeded runs and adds a zero-noise baseline.
