# Re-inference of the saved rep24-protocol models. See README_rolling_origins.md.
# deterministic CPU matmul; MUST be set before tensorflow is imported
Sys.setenv(OMP_NUM_THREADS = "1", OMP_DYNAMIC = "FALSE")

options(warn = 1)

PYTHON <- Sys.getenv("MLP_PYTHON", unset = "")
stopifnot(nzchar(PYTHON), file.exists(PYTHON))
suppressWarnings(suppressMessages({
  library(reticulate)
  use_python(PYTHON, required = TRUE)
  library(tensorflow)
  library(keras)
}))

# --- session fix: make the R keras lazy import of "tensorflow.keras" succeed ---
# In this venv (TF 2.15.1) the R keras package's .onLoad sets TF_USE_LEGACY_KERAS=1.
# Under that flag tensorflow/__init__.py assigns a KerasLazyLoader to the tf.keras
# attribute, and the dotted module import "tensorflow.keras" fails inside CPython's
# path finder (ModuleNotFoundError) which R keras' on_error handler swallows into a
# bare "Fehler: ". Plain top-level `import keras` is unaffected. Pre-seed
# sys.modules["tensorflow.keras"] with the real top-level keras module so the lazy
# import becomes a sys.modules cache hit (same keras 2.15.0 code the canonical run
# used, i.e. keras.src.*).
py_run_string(paste(
  "import sys, importlib as _il",
  "_tfp = _il.import_module('tensorflow')",
  "_kmod = _il.import_module('keras')",
  "sys.modules['tensorflow.keras'] = _kmod",
  "print('preseed ok; keras file:', _kmod.__file__)", sep = "\n"))

# --- run parameterization (2026-11-12 candidate-pool extension) ---
# RUNID unset -> canonical: verify the 2026-11-09 run (results/).
# RUNID repXX -> verify that rep's own run: artifacts + perseed/prediction
# CSVs from results/<runid>/, reinfer outputs to results/<runid>/reinfer/.
# The 2026-11-08 drift baselines (OLD_DIR / T27_DIR) stay FIXED for every
# rep, so all candidates remain comparable on one baseline. MLP_LP_STAMP
# must equal the stamp the training used (set it identically in both).
STAMP <- Sys.getenv("MLP_LP_STAMP", "refit")
OUT_DIR <- Sys.getenv("MLP_RUN_DIR", "MLP/results/refit")
ART_DIR <- file.path(OUT_DIR, "artifacts")
RI_DIR <- file.path(OUT_DIR, "reinfer")
dir.create(RI_DIR, recursive=TRUE, showWarnings=FALSE)
DATA_FILE <- Sys.getenv("MLP_DATA_FILE")
stopifnot(file.exists(DATA_FILE), dir.exists(ART_DIR))

# ---------------------------------------------------------------------------
# anchors & constants (verbatim from the canonical run script)
# ---------------------------------------------------------------------------
ORIGINS <- c("65", "67.5", "75", "80", "100")
SPLIT_ANCHORS <- list(
  "65"   = list(origin = "2021-03-24", n_train = 170L, n_test = 17L,
                first_te = "2021-03-25", last_te = "2021-04-19"),
  "67.5" = list(origin = "2021-04-03", n_train = 179L, n_test = 18L,
                first_te = "2021-04-05", last_te = "2021-04-30"),
  "75"   = list(origin = "2021-05-04", n_train = 200L, n_test = 20L,
                first_te = "2021-05-05", last_te = "2021-06-02"),
  "80"   = list(origin = "2021-05-24", n_train = 212L, n_test = 22L,
                first_te = "2021-05-25", last_te = "2021-06-25"),
  "100"  = list(origin = "2021-07-15", n_train = 251L, n_test = 27L,
                first_te = "2021-07-16", last_te = "2021-08-23"))
EXT_N_TEST <- 27L
N_PROTO <- c("65" = 17L, "67.5" = 18L, "75" = 20L, "80" = 22L, "100" = 27L)
treatments <- c("missForest_refit", "A_inc_today", "D_inc_today_time",
                "B_inc_today_muspad", "C_inc_today_muspad_noTime",
                "onlyTime_refit")
EXPECTED_IN <- c(missForest_refit = 122L, A_inc_today = 1L,
                 D_inc_today_time = 2L, B_inc_today_muspad = 123L,
                 C_inc_today_muspad_noTime = 122L, onlyTime_refit = 1L)

# ---------------------------------------------------------------------------
# guard bookkeeping (locked idiom)
# ---------------------------------------------------------------------------
n_fail <- 0L
guard_rows <- list()
check <- function(id, ok, detail = "") {
  ok <- isTRUE(ok)
  n_fail <<- n_fail + (if (ok) 0L else 1L)
  guard_rows <<- c(guard_rows, list(data.frame(
    id = id, ok = ok, detail = detail, stringsAsFactors = FALSE)))
  cat(sprintf("[%s] %s %s\n", if (ok) "PASS" else "FAIL", id, detail))
  invisible(ok)
}

# CSV writer (verbatim from the canonical run script)
fmt_cell <- function(v) {
  if (is.na(v)) return("\"NA\"")
  if (is.numeric(v)) return(format(v, digits = 15, scientific = FALSE, trim = TRUE))
  if (is.logical(v)) return(ifelse(v, "\"TRUE\"", "\"FALSE\""))
  paste0("\"", gsub("\"", "\"\"", as.character(v)), "\"")
}
write_csv_delim <- function(df, path) {
  lines <- paste(paste0("\"", gsub("\"", "\"\"", names(df)), "\""), collapse = ";")
  for (i in seq_len(nrow(df))) {
    cells <- vapply(seq_len(ncol(df)), function(j) fmt_cell(df[[j]][i]), character(1))
    lines <- c(lines, paste(cells, collapse = ";"))
  }
  writeLines(lines, path)
}

cat("== reinfer_repro_2026-11-09 (re-inference, no training) ==\n")

# ---------------------------------------------------------------------------
# 1) independently re-derive the ground truth from data_cache
#    (same idioms as the canonical run script: df_ts_inc, day-168 removal,
#     target-date anchoring, 27-row test windows)
# ---------------------------------------------------------------------------
env <- new.env()
load(DATA_FILE, envir = env)
d0 <- env[["df_ts_inc"]]
d0[["time_day"]] <- as.numeric(d0[["time_day"]])
check("R-data0", identical(colnames(d0)[1], "Inzidenz") &&
      nrow(d0) == 280L && ncol(d0) == 123L,
      "df_ts_inc 280x123, col 1 = Inzidenz")
stopifnot(identical(colnames(d0)[1], "Inzidenz"), nrow(d0) == 280L, ncol(d0) == 123L)
p168 <- which(d0$time_day == 168)
check("R-data1", length(p168) == 1L && p168[1] == 1L, "day-168 row is the unique row 1")
y_raw <- d0[, 1][-p168]
df_ts_inc <- d0[-p168, , drop = FALSE]
df_ts_inc$time_day <- as.numeric(df_ts_inc$time_day)
check("R-data2", nrow(df_ts_inc) == 279L && ncol(df_ts_inc) == 123L &&
      !anyNA(y_raw) && all(y_raw > 0),
      "279x123 after day-168 removal; y_raw complete and positive")

# exact expected input colnames per treatment (probed from the run artifacts)
cn_all <- colnames(df_ts_inc)
check("R-data3", identical(cn_all[2], "time_day"),
      "col 2 of df_ts_inc is time_day (feature col 1)")
stopifnot(identical(cn_all[2], "time_day"))
EXP_CN <- list(
  A_inc_today             = "inc_today",
  D_inc_today_time        = c("inc_today", "time_day"),
  B_inc_today_muspad      = c("inc_today", cn_all[-1]),
  C_inc_today_muspad_noTime = c("inc_today", cn_all[-c(1L, 2L)]),
  missForest_refit        = cn_all[-1],
  onlyTime_refit          = "time_day")

to_date <- function(ix) as.Date("2020-01-01") + df_ts_inc[ix, "time_day"] + 7
target_dates <- to_date(1:nrow(df_ts_inc))
te_map <- list(); tr_map <- list()
for (olab in ORIGINS) {
  A <- SPLIT_ANCHORS[[olab]]
  tr_i <- which(target_dates <= as.Date(A$origin))
  te_i <- head(which(target_dates >= as.Date(A$first_te)), EXT_N_TEST)
  check(sprintf("R-te[%s]", olab),
        length(tr_i) == A$n_train && length(te_i) == EXT_N_TEST &&
        format(to_date(tr_i[length(tr_i)])) == A$origin &&
        format(to_date(te_i[1])) == A$first_te,
        sprintf("train ends %s (n %d), test starts %s (27 rows)",
                A$origin, A$n_train, A$first_te))
  stopifnot(length(tr_i) == A$n_train, length(te_i) == EXT_N_TEST)
  te_map[[olab]] <- as.integer(te_i); tr_map[[olab]] <- as.integer(tr_i)
}

# ---------------------------------------------------------------------------
# 2) per cell: artifact checks + re-inference of both windows
# ---------------------------------------------------------------------------
perseed_rows <- list(); cell_rows <- list(); pred_rows <- list(); train_rows <- list()
train_seed_rows <- list(); train_pred_rows <- list()
smape02 <- function(y, p) mean(ifelse(abs(y) + abs(p) == 0, 0,
                                     2 * abs(y - p) / (abs(y) + abs(p))))
metric_bundle <- function(y, p, mase_den) {
  err <- p - y
  c(rmse = sqrt(mean(err^2)), mse = mean(err^2), mae = mean(abs(err)),
    smape = smape02(y, p), mase = mean(abs(err)) / mase_den,
    r2 = 1 - sum(err^2) / sum((y - mean(y))^2))
}
n_cells <- 0L

for (olab in ORIGINS) {
  tr_i <- tr_map[[olab]]
  te_i <- te_map[[olab]]
  real27 <- as.numeric(y_raw[te_i])
  n_proto <- as.integer(N_PROTO[olab])
  real10 <- real27[seq_len(n_proto)]
  A <- SPLIT_ANCHORS[[olab]]

  for (tl in treatments) {
    n_cells <- n_cells + 1L
    cell_dir <- file.path(ART_DIR, paste0(olab, "_", tl))
    h5s <- sprintf(file.path(cell_dir, "stage2_seed_%d.h5"), 1:10)

    # ---- artifact completeness ----
    ok <- dir.exists(cell_dir) &&
          all(file.exists(h5s) & file.size(h5s) > 0) &&
          file.exists(file.path(cell_dir, "inputs.rds")) &&
          file.exists(file.path(cell_dir, "scaler.rds"))
    check(paste0("[", olab, "|", tl, "]art"), ok,
          "10 stage-2 checkpoints + inputs.rds + scaler.rds present, non-empty")
    stopifnot(ok)

    inp <- readRDS(file.path(cell_dir, "inputs.rds"))
    sc  <- readRDS(file.path(cell_dir, "scaler.rds"))

    # ---- input-frame consistency (exact expected colnames per treatment) ----
    td <- as.matrix(inp$testdat); tv <- as.matrix(inp$train_val_dat)
    ok <- isTRUE(inp$origin == olab) && isTRUE(inp$treatment == tl) &&
          inp$n_in == EXPECTED_IN[[tl]] &&
          nrow(td) == EXT_N_TEST && ncol(td) == inp$n_in &&
          nrow(tv) == A$n_train && ncol(tv) == inp$n_in &&
          identical(colnames(inp$testdat), EXP_CN[[tl]]) &&
          identical(colnames(inp$train_val_dat), colnames(inp$testdat)) &&
          !anyNA(td) && all(is.finite(td)) && !anyNA(tv) && all(is.finite(tv))
    check(paste0("[", olab, "|", tl, "]inp"), ok,
          sprintf("inputs %dx%d / %dx%d complete, exact colnames for %s",
                  A$n_train, inp$n_in, EXT_N_TEST, inp$n_in, tl))
    stopifnot(ok)

    # ---- scaler parameters bit-identical to scale(train_val_dat) ----
    # (unname both sides: as.numeric() strips names; the colnames check below
    #  pins the parameter order to the input columns)
    sc_tv <- scale(inp$train_val_dat)
    ok <- identical(unname(as.numeric(sc$center)), unname(attr(sc_tv, "scaled:center"))) &&
          identical(unname(as.numeric(sc$scale)),  unname(attr(sc_tv, "scaled:scale"))) &&
          identical(sc$colnames, colnames(inp$train_val_dat))
    check(paste0("[", olab, "|", tl, "]scl"), ok,
          "saved center/scale bit-identical to scale(train_val_dat), col order pinned")
    stopifnot(ok)
    testdat_s <- as.matrix(scale(inp$testdat,
                                 center = as.numeric(sc$center),
                                 scale  = as.numeric(sc$scale)))
    check(paste0("[", olab, "|", tl, "]sct"),
          all(is.finite(testdat_s)) && nrow(testdat_s) == EXT_N_TEST &&
          ncol(testdat_s) == inp$n_in,
          sprintf("scaled test frame 27x%d finite", inp$n_in))
    stopifnot(all(is.finite(testdat_s)))

    # Stage-2 in-sample evaluation on the full train+validation set.
    trainval_s <- as.matrix(scale(inp$train_val_dat,
                                  center = as.numeric(sc$center),
                                  scale = as.numeric(sc$scale)))
    real_trainval <- as.numeric(y_raw[tr_i])
    stopifnot(nrow(trainval_s) == length(real_trainval), all(is.finite(trainval_s)))
    # One-step naive denominator, consistent with the locked MLP test evaluation.
    # Use consecutive chronological training observations, as in LASSO.
    mase_den_train <- mean(abs(diff(real_trainval)))
    stopifnot(is.finite(mase_den_train), mase_den_train > 0)
    train_metrics_s2 <- matrix(NA_real_, nrow = 10, ncol = 6,
                               dimnames = list(NULL, c("rmse", "mse", "mae", "smape", "mase", "r2")))

    # ---- onlyTime frames are literally df_ts_inc[, 2] (re-derivable) ----
    if (tl == "onlyTime_refit") {
      ok <- identical(as.numeric(inp$testdat[[1L]]), as.numeric(df_ts_inc[te_i, 2])) &&
            identical(as.numeric(inp$train_val_dat[[1L]]), as.numeric(df_ts_inc[tr_i, 2]))
      check(paste0("[", olab, "|", tl, "]time"), ok,
            "train/test frames == df_ts_inc[, 'time_day'] for tr_i / te_i")
      stopifnot(ok)
    }

    # ---- canonical run outputs for this cell ----
    runp  <- read.csv(file.path(OUT_DIR,
      sprintf("mlp_incidence_variants_lp_predictions_%s_%s_%s.csv", olab, tl, STAMP)),
      sep = ";", check.names = FALSE)
    runsd <- read.csv(file.path(OUT_DIR,
      sprintf("mlp_incidence_variants_lp_perseed_%s_%s_%s.csv", olab, tl, STAMP)),
      sep = ";", check.names = FALSE)
    ok <- nrow(runp) == 270L && nrow(runsd) == 10L &&
          identical(as.integer(runp$seed), rep(1:10, each = 27L)) &&
          identical(as.integer(runp$i), rep(1:27L, times = 10L)) &&
          identical(as.integer(runsd$seed), 1:10L) &&
    check(paste0("[", olab, "|", tl, "]csv"), ok,
          "run predictions 270 rows (10 seeds x 27); per-seed CSVs 10 rows, seeds 1:10")
    stopifnot(ok)

    # ---- independent ground truth == run's real column == anchor dates ----
    d_real <- max(abs(runp$real - rep(real27, 10L)))
    dates_ok <- identical(runp$target_date, rep(format(to_date(te_i)), 10L)) &&
                identical(runp$origin_date,
                          rep(format(as.Date("2020-01-01") + df_ts_inc[te_i, "time_day"]), 10L))
    check(paste0("[", olab, "|", tl, "]real"), d_real <= 1e-12 && dates_ok,
          sprintf("re-derived reals match run real column (max |d| %.1e); dates match", d_real))
    stopifnot(d_real <= 1e-12 && dates_ok)

    # ---- run-internal consistency: per-seed RMSE from the prediction CSVs ----
    runp_rmse <- vapply(1:10, function(r) {
      b <- runp[runp$seed == r, , drop = FALSE]
      sqrt(mean((b$pred - b$real)^2))
    }, numeric(1))
    d_runint <- max(abs(runp_rmse - runsd$test_rmse))
    check(paste0("[", olab, "|", tl, "]csvrun"), d_runint <= 1e-6,
          sprintf("per-seed RMSE from prediction CSVs agrees with per-seed CSV (max |d| %.3e)", d_runint))

    # ---- re-inference ----
    d_pred <- numeric(10); d_self <- numeric(10)
    d_rmse27run <- numeric(10)
    rmse27v <- numeric(10); rmse10v <- numeric(10)
    mae27v <- numeric(10);  mae10v <- numeric(10)
    for (r in 1:10) {
      m <- load_model_hdf5(h5s[r], compile = FALSE)
       pred_train <- as.numeric(predict(m, trainval_s, verbose = 0))
       stopifnot(length(pred_train) == length(real_trainval), all(is.finite(pred_train)))
       train_metrics_s2[r, ] <- metric_bundle(real_trainval, pred_train, mase_den_train)
       train_seed_rows[[length(train_seed_rows) + 1L]] <- data.frame(
         origin = olab, treatment = tl, seed = r, n_train = length(real_trainval),
         as.list(train_metrics_s2[r, ]), mase_den_train = mase_den_train,
         stringsAsFactors = FALSE)
       train_pred_rows[[length(train_pred_rows) + 1L]] <- data.frame(
         origin = olab, treatment = tl, seed = r, i = seq_along(real_trainval),
         real = real_trainval, pred = pred_train, stringsAsFactors = FALSE)
      p1 <- as.numeric(predict(m, testdat_s, verbose = 0))
      p2 <- as.numeric(predict(m, testdat_s, verbose = 0))
      m <- NULL
      gc(verbose = FALSE)
      stopifnot(length(p1) == EXT_N_TEST, all(is.finite(p1)))

      blk <- runp[runp$seed == r, , drop = FALSE]
      d_pred[r]  <- max(abs(p1 - blk$pred))
      d_self[r]  <- max(abs(p1 - p2))
      rmse27v[r] <- sqrt(mean((p1 - real27)^2))
      mae27v[r]  <- mean(abs(p1 - real27))
      rmse10v[r] <- sqrt(mean((p1[seq_len(n_proto)] - real10)^2))
      mae10v[r]  <- mean(abs(p1[seq_len(n_proto)] - real10))
      d_rmse27run[r] <- rmse27v[r] - runsd$test_rmse[r]

      for (i in 1:EXT_N_TEST) {
        pred_rows[[length(pred_rows) + 1L]] <- data.frame(
          olab = olab, tl = tl, seed = r, i = i,
          real = real27[i], pred = p1[i],
          d_pred_vs_run = p1[i] - blk$pred[i], stringsAsFactors = FALSE)
      }
      perseed_rows[[length(perseed_rows) + 1L]] <- data.frame(
        olab = olab, tl = tl, seed = r,
        rmse27 = rmse27v[r], mae27 = mae27v[r],
        rmse10 = rmse10v[r], mae10 = mae10v[r],
        run_rmse27 = runsd$test_rmse[r], d_rmse27_vs_run = d_rmse27run[r],
        selfcheck_maxabsdiff = d_self[r], stringsAsFactors = FALSE)
    }

    mp <- max(d_pred); mr <- max(abs(d_rmse27run)); ms <- max(d_self)
    check(paste0("[", olab, "|", tl, "]pred"), mp <= 1e-4,
          sprintf("re-inferred 27-row preds match run prediction CSV (max |d| %.3e <= 1e-4)", mp))
    check(paste0("[", olab, "|", tl, "]rmse"), mr <= 1e-3,
          sprintf("per-seed RMSE27 match run per-seed CSV (max |d| %.3e <= 1e-3)", mr))
    check(paste0("[", olab, "|", tl, "]self"), ms <= 1e-3,
          sprintf("2nd-pass self-consistency (max |d| %.3e <= 1e-3)", ms))

    metric_summary <- list(origin = olab, treatment = tl, n_train = length(real_trainval),
                           n_seeds = 10L, mase_den_train = mase_den_train)
    for (metric in colnames(train_metrics_s2)) {
      metric_summary[[paste0("train_", metric, "_stage2_mean")]] <- mean(train_metrics_s2[, metric])
      metric_summary[[paste0("train_", metric, "_stage2_sd")]] <- sd(train_metrics_s2[, metric])
    }
    train_rows[[length(train_rows) + 1L]] <- as.data.frame(metric_summary,
                                                           stringsAsFactors = FALSE)
    cell_rows[[length(cell_rows) + 1L]] <- data.frame(
      olab = olab, tl = tl, n_proto = n_proto,
      rmse10_mean = mean(rmse10v), rmse10_sd = sd(rmse10v),
      rmse27_mean = mean(rmse27v), rmse27_sd = sd(rmse27v),
      max_abs_d_pred_vs_run = mp, max_abs_d_rmse27_vs_run = mr,
      max_abs_2ndpass = ms,
      stringsAsFactors = FALSE)
    cat(sprintf("  [%d/30] %s | %s: RMSE10 %.4f +/- %.4f, RMSE27 %.4f +/- %.4f, max |d pred| %.2e\n",
                n_cells, olab, tl, mean(rmse10v), sd(rmse10v),
                mean(rmse27v), sd(rmse27v), mp))
  }
}
check("R-cells", n_cells == 30L, "all 30 origin x treatment cells processed")

# ---------------------------------------------------------------------------
# 3) outputs
# ---------------------------------------------------------------------------
train_metrics <- do.call(rbind, train_rows)
write_csv_delim(train_metrics, file.path(RI_DIR, paste0("reinfer_train_stage2_all_metrics_", STAMP, ".csv")))
write_csv_delim(do.call(rbind, train_seed_rows), file.path(RI_DIR, paste0("reinfer_train_stage2_perseed_", STAMP, ".csv")))
write_csv_delim(do.call(rbind, train_pred_rows), file.path(RI_DIR, paste0("reinfer_train_stage2_predictions_", STAMP, ".csv")))
cells <- do.call(rbind, cell_rows)
perseed_all <- do.call(rbind, perseed_rows)
preds_all <- do.call(rbind, pred_rows)
write_csv_delim(perseed_all, file.path(RI_DIR, paste0("reinfer_perseed_", STAMP, ".csv")))
write_csv_delim(cells,       file.path(RI_DIR, paste0("reinfer_cells_", STAMP, ".csv")))
write_csv_delim(preds_all,   file.path(RI_DIR, paste0("reinfer_predictions_", STAMP, ".csv")))
gl <- do.call(rbind, guard_rows)
write_csv_delim(gl, file.path(RI_DIR, paste0("reinfer_guardlog_", STAMP, ".csv")))

# ---------------------------------------------------------------------------
# 4) console summary
# ---------------------------------------------------------------------------
cat("\n== STAGE-2 TRAINING RMSE/MSE/MAE/sMAPE/MASE/R2 (mean +/- SD across 10 seeds) ==\n")
print(train_metrics[train_metrics$origin %in% c("67.5", "100") &
                    train_metrics$treatment %in% c("missForest_refit", "onlyTime_refit",
                                                  "C_inc_today_muspad_noTime", "A_inc_today"), ])
cat(sprintf("\nmax |d pred| vs run across all cells: %.3e\n", max(cells$max_abs_d_pred_vs_run)))
cat(sprintf("max |d RMSE27| vs run across all cells: %.3e\n", max(cells$max_abs_d_rmse27_vs_run)))
cat(sprintf("max 2nd-pass |d| across all cells: %.3e\n", max(cells$max_abs_2ndpass)))

n_pass <- nrow(gl) - n_fail
cat(sprintf("\n== GUARDS: %d passed / %d failed ==\n", n_pass, n_fail))
if (n_fail > 0L) {
  cat("FAILED GUARDS:\n")
  print(gl[!gl$ok, , drop = FALSE])
  quit(status = 1)
}
cat("ALL REINFER CHECKS PASS\n")
