# MLP scripts and reproduction of manuscript tables

This folder contains the original MLP analyses, the ten-seed performance
reproduction scripts and the revised rolling-origin evaluation. Shared saved
predictions are in
[`Compare_models/Graphics/Predicted_values/`](../Compare_models/Graphics/Predicted_values/).
The [DP reproduction workflow](Table_reproduction_DP/MLP_with_DP/README.md)
remains in its separate folder.

## Scripts in this folder

| Script | What it does |
| --- | --- |
| [Keras_MuSPAD_Expl_cluster_incidence.R](Keras_MuSPAD_Expl_cluster_incidence.R) | Original MuSPAD MLP: imputation, scaling, preliminary training/validation, final fitting and cluster-specific explanations |
| [Keras_only_time.R](Keras_only_time.R) | Original time-only MLP baseline with preliminary and final fitting |
| [DP_Analysis/Keras_MuSPAD_compare_DP_10foldcv_Expl.R](DP_Analysis/Keras_MuSPAD_compare_DP_10foldcv_Expl.R) | Non-private RMSprop/Adam comparison over ten folds, including SHAP/LIME explanations; does not implement DP-SGD |
| [DP_Analysis/DP_SGD_MuSPAD_diffOpt_diffSigma_xfold_Expl.R](DP_Analysis/DP_SGD_MuSPAD_diffOpt_diffSigma_xfold_Expl.R) | Original gradient-clipping/noise implementation, optimizer comparisons and explanation analysis |
| [repro_mlp_k2.R](repro_mlp_k2.R) | Original ten-seed Keras-2 grid: three input treatments, one to four hidden layers and 30/45/60 epochs; saves test predictions and observed series |
| [repro_mlp_k2_trainfull_rmse.R](repro_mlp_k2_trainfull_rmse.R) | Ten-seed rerun of the selected four-layer, 30-epoch models; saves full-training-block predictions |
| [MLP_generate_tables.R](MLP_generate_tables.R) | Original two-model metrics, seed variability, bootstrap intervals and OLS calibration; `--from-runs` creates prediction objects from fitting outputs |
| [mlp_rolling_origins_revision.R](mlp_rolling_origins_revision.R) | Revised rolling-origin model fitting |
| [mlp_reinfer_predictions.R](mlp_reinfer_predictions.R) | Training and test predictions from saved stage-2 checkpoints |
| [mlp_export_predictions_RData.R](mlp_export_predictions_RData.R) | Export of the 18 revised prediction objects |
| [mlp_rolling_origins_metrics.R](mlp_rolling_origins_metrics.R) | Metrics and uncertainty summaries from saved rolling-origin predictions |

## Workflow 1: revised rolling-origin performance (no refitting)

```sh
Rscript MLP/mlp_rolling_origins_metrics.R
```

This base-R script reads the published RData files in `Compare_models/Graphics/Predicted_values`, validates dates, seeds and observation counts, and writes `MLP/results/metrics/MLP_rolling_origins_metrics.csv`. It computes training means and sample SDs across ten seeds, test metrics from seed-averaged predictions, separate test seed SDs, and paired moving-block bootstrap percentile intervals (10,000 draws, block length 7, seed 42). sMAPE is on the 0–2 scale. MASE uses the mean absolute first difference of the training observations. Test windows contain 17, 18, 20, 22 and 27 observations.

For the first four origins, the MuSPAD+time and time-only files are `MLP_MuSPAD_time_no_inc_seeds.RData` and `MLP_time_only_seeds.RData`. At 100%, the original `MLP_7day_MuSPAD_seeds.RData` and `MLP_7day_baseline_seeds.RData` are used instead. The two incidence-based models use `MLP_MuSPAD_incidence_no_time_seeds.RData` and `MLP_incidence_only_seeds.RData` at all five origins. The metrics script reports training and test metrics from the same saved object; agreement of the original full-data training metrics with the manuscript requires verification.

Optional variables: `MLP_PRED_DIR` (prediction directory), `MLP_METRICS_DIR` (output directory).

## Workflow 2: refit and export (optional)

Run commands from the repository root. Set `MLP_DATA_FILE` to the original RData containing `df_ts_inc`, `MLP_CITY_CSV` to the original city aggregate CSV, `MLP_RKI_CSV` to the original RKI district incidence CSV, and `MLP_PYTHON` to the Python executable. Refitting requires R packages `missForest`, `glmnet`, `reticulate`, `tensorflow` and legacy `keras`. The original environment used TensorFlow 2.15.1, Keras 2.15.1 and R keras 2.16.1.

```sh
Rscript MLP/mlp_rolling_origins_revision.R
Rscript MLP/mlp_reinfer_predictions.R
Rscript MLP/mlp_export_predictions_RData.R
```

`MLP_RUN_DIR` defaults to `MLP/results/refit` and must be empty before fitting. `MLP_LP_STAMP` defaults to `refit`; use the same value for all three scripts. The training code preserves the six fitted configurations and their order, including intermediate configurations required by the original imputation/RNG procedure. The re-inference script produces both training and test predictions from saved stage-2 checkpoints. The exporter reads these predictions and the benchmark split information and writes only the 18 revised prediction objects to `MLP/results/Predicted_values_export` (override with `MLP_PRED_DIR`). It refuses to overwrite existing files and deliberately excludes the two original 100% configurations. To export from an existing run, point `MLP_RUN_DIR` and `MLP_LP_STAMP` at that run and skip fitting and re-inference if the required CSVs already exist.

Fresh imputation and TensorFlow numerical variation mean refitting does not guarantee exact numerical reproduction. Use the published RData for numerical reproduction of the saved predictions. Do not overwrite those files with fresh refits. Do not publish imputed feature matrices or checkpoints without appropriate data-sharing approval.

The amended comparison plotting script is supplied separately under `Compare_models/Graphics` and recognizes the revised and original MLP filename conventions.

## Original two-model analysis

The original scripts remain available for the full-data MuSPAD and time-only analysis. `MLP_generate_tables.R` reads the original seed objects `graph_MLP_7day_M_seeds` and `graph_MLP_7day_BL_seeds` (251 training and 27 test observations per seed). Point `MLP_PRED_DIR` to the `fullData` directory if necessary. From the repository root:

```sh
Rscript MLP/MLP_generate_tables.R
```

The legacy outputs are `MLP_table1.csv`, `MLP_tableS3.csv`, `MLP_tableS4.csv` and `MLP_tableS5.csv`, covering RMSE/sMAPE, MAE/MASE/R2, seed variability and OLS calibration, respectively. These filenames reflect the original workflow rather than the revised supplement numbering.

For a fresh original-analysis demonstration, the artificial counterpart in `Artificial_datasets/Artificial_data_MuSPAD_time_agnostic.RData` (279 rows, 123 columns) can be used, but its results are not the manuscript results. In PowerShell, from the repository root:

```powershell
$env:MLP_DATA_FILE = (Resolve-Path 'Artificial_datasets/Artificial_data_MuSPAD_time_agnostic.RData').Path
$env:MLP_PYTHON = 'C:/path/to/tensorflow_environment/Scripts/python.exe'
$env:MLP_PRED_DIR = (Resolve-Path 'MLP').Path
Rscript MLP/repro_mlp_k2.R
Rscript MLP/repro_mlp_k2_trainfull_rmse.R
Rscript MLP/MLP_generate_tables.R --from-runs
```

The example directs artificial-data prediction objects into `MLP/`, preserving the shared original prediction files. `MLP_RUN_DIR` can change the fitting-output location. Reset the environment variables before switching workflows.

## Differential-privacy tables

The differential-privacy results use the dedicated workflow in
[Table_reproduction_DP/MLP_with_DP/](Table_reproduction_DP/MLP_with_DP/).
Follow its [README](Table_reproduction_DP/MLP_with_DP/README.md) for inputs,
environment and commands. It adapts the original DP script's Adam validation
phase into ten seeded runs and adds a zero-noise baseline.
