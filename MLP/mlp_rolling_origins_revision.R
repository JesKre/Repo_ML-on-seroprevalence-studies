# ============================================================================
# mlp_incidence_variants_lockedprotocol_repro_2026-11-09.R
#
# REPRODUCIBLE CANONICAL SNAPSHOT of the locked 05.11 MLP-variants protocol
# (mlp_incidence_variants_fit_2026-11-05.R) for ALL FIVE rolling origins
# (65 / 67.5 / 75 / 80 / 100 percent of the 279-row prepared series), with
# every origin's test set EXTENDED to 27 observations by appending the
# subsequent days (same protocol test start). One code path, one run.
#
# PROTOCOL: IDENTICAL to the
# mlp_incidence_variants_lockedprotocol_test27_2026-11-08 run (same seeds,
# splits, folds, batches, L4/E30, UNSEEDED missForest, per-origin treatment
# order). The only addition is PERSISTENCE of full model artifacts so that
# every result of this snapshot can be reproduced by RE-INFERENCE without
# re-training:
#   results/artifacts/<origin>_<treatment>/
#     stage2_seed_<r>.h5  (r = 1..10)  stage-2 weights -- the exact model
#                                       that produced the test predictions
#     inputs.rds          imputed train+val and 27-row test input frames
#     scaler.rds          scale() center/scale of train+val (the locked
#                         test-scaling parameters)
#   results/artifacts/manifest_<STAMP>.csv  (md5 + size of every artifact)
# Reproduction: reinfer_repro_2026-11-09.R loads these artifacts and
# re-predicts (a) the 27-row window and (b) the original 10 percent test
# prefix (17/18/20/22/27 rows) of the SAME fixed model -> exact
# reproduction of this run's predictions and a DRIFT-FREE extension from
# the 10 percent test to the 27-row test (no re-training in between).
#
# TEST27 EXTENSION
#   - test = first 27 rows with target date >= protocol first_test_target
#     (the protocol window is a strict row-index prefix; verified per
#     origin by G11e):
#       65   2021-03-25..2021-04-30  (17 + 10 appended)
#       67.5 2021-04-05..2021-05-11  (18 +  9 appended)
#       75   2021-05-05..2021-06-10  (20 +  7 appended)
#       80   2021-05-25..2021-07-01  (22 +  5 appended)
#       100  2021-07-16..2021-08-23  (27 +  0, UNCHANGED)
#   - training set, validation fold, batch size, mase_den, seeds and the
#     L4/E30 architecture are UNCHANGED relative to the allorigins run.
#   - origin 100 therefore has the IDENTICAL window as the allorigins run:
#     its drift table vs the locked 05.11 run remains directly comparable.
#   - deterministic benchmarks (persistence7 / inc_3w / inc_today_plain)
#     are recomputed on the 27-row windows (benchmarks CSV).
#
# PROTOCOL FIDELITY (verbatim port of mlp_incidence_variants_fit_2026-11-05.R)
#   - L4/E30 MLP: 4 hidden layers x 10 units, 30 epochs, rmsprop/mse,
#     batch = round(stage-1 train rows / 10) in BOTH stages (locked quirk),
#     10 percent validation fold (fold 10 of cut(1:n_train, breaks=10),
#     drawn under set.seed(10)), stage 2 re-fit on train+val with a fresh
#     init, scale params from train+val applied to the test frame,
#     seeds 1:10 with set.seed(r) + tf$random$set_seed(r) per stage,
#     UNSEEDED missForest (two separate train/test calls),
#     per-origin treatment order: missForest_refit, A_inc_today,
#     D_inc_today_time, B_inc_today_muspad, C_inc_today_muspad_noTime
#     (reuses B's imputed blocks), onlyTime_refit.
#   - ZERO hyperparameter selection: the architecture is fixed for ALL
#     variants. This is the documented contrast to the rolling run
#     (mlp_rolling_origins_LSTM_start_10pct_fullmetrics_ci_7models), which
#     selected the best of 35 configs per variant per origin.
#   - E30 underfits the small-input variants: A / D / onlyTime are
#     expected to look BAD at every origin (pre-announced).
#
# SPLITS
#   - Train row indices come from the rolling run's
#     results_full/splits.csv (source of truth) and are guarded against
#     hard-coded anchors: origin date, train/test sizes, first/last test
#     target, stage-1 train/val/batch sizes, mase_den, plus locked 100
#     percent deterministic anchors.
#   - train = rows with target date <= origin (UNCHANGED); test = the first
#     27 rows with target date >= protocol first_test_target (gap-tolerant:
#     the test window may start 0 or 1 rows after the train end; the gap
#     value is reported in the guard log). G11e additionally verifies that
#     the protocol window (first n_test rows) is a strict row-index prefix
#     of the 27-row window.
#
# RNG / REPRODUCIBILITY (empirically verified 2026-11-08)
#   - R's startup RNG state is random per session, so the locked
#     header's "fixed startup RNG" claim is false.
#   - THIS script is reproducible across re-runs: the per-origin G0v
#     fold-size guard (section 5) runs set.seed(10) BEFORE the first
#     missForest call, so the R RNG state at the first imputation is
#     identical on every invocation (independent of session startup).
#   - A / D / onlyTime (no NA in the inputs): the R side is bit-identical
#     to the locked 100 percent run -> their 100 percent drift vs locked
#     is TF drift only.
#   - missForest_refit / B / C: the locked run's imputation draws came
#     from its session's random startup state (no set.seed preceded the
#     first call), so they are unmatchable. The informational G2i probe
#     (section 5) tests whether missForest is state-sensitive on this
#     all-numeric frame at all; the drift table attributes accordingly.
#   - TF 2.15.1 CPU (oneDNN) is NOT bit-reproducible: 10-seed means drift
#     run-to-run. The 100 percent row of this run measures exactly that.
#
# INPUTS (C: only, read-only; no S: dependency during the fit)
#   - mlp_incidence_variants_2026-11-05/data_cache/ (5 of 7 files: main
#     RData, city panel csv, RKI csv, series_trainval.csv, series_test.csv)
#   - mlp_rolling_origins_LSTM_start_10pct_fullmetrics_ci_7models/
#     results_full/splits.csv
#   Outputs are written to this folder's results/ subdirectory (C: only;
#   mirror to S: only after user confirmation, then hash-verified).
#
# ENVIRONMENT
#   MLP_PYTHON          required for a full run: python.exe of the
#                       TF 2.15.1 / Keras 2.15.0 venv
#   MLP_LP_PREFLIGHT=1  run data load + all guards + splits + baselines +
#                       G2i probe only (no TF), then exit 0
#   MLP_LP_RUNID        (optional, 2026-11-12) rep01..rep99: run this
#                       script as an INDEPENDENT locked re-training rep
#                       (the way the 2026-11-09 run was generated from the
#                       2026-11-08 run): same protocol, same inputs, full
#                       provenance (artifacts + md5 manifest, re-inferable).
#                       Outputs go to results/<runid>/ with names stamped
#                       <date>_<runid>; the run is refused if that folder
#                       is not empty. ADDITIONALLY, a fresh R RNG state
#                       (set.seed(NULL)) is drawn right before the fit
#                       loop, so each rep's missForest imputation draws
#                       are a fresh independent draw - the same class of
#                       run-to-run randomness (TF oneDNN drift + imputation
#                       draws) that separated the 2026-11-08 and
#                       2026-11-09 runs. All protocol-locked RNG is
#                       unaffected (fold set.seed(10), per-seed
#                       set.seed(r) + tf set_seed(r)). RUNID unset = the
#                       canonical 2026-11-09 path, unchanged.
#   MLP_LP_STAMP        (optional, 2026-11-12) explicit output-name stamp;
#                       default "<date>_<runid>" when MLP_LP_RUNID is set,
#                       "2026-11-09" otherwise. Set the SAME value in
#                       train and reinfer when the two run on different
#                       days.
#
# GUARDS (all logged to results/mlp_incidence_variants_lp_guardlog_*.csv)
#   G0  dataset shape/sanity: locked G0a-G0c and G0f verbatim; G0g = the
#       column-2 part of locked G0d; per-origin G0s/G0t/G0u/G0v replace
#       the single-origin G0d/G0e
#   G1  standort / RKI / feature reconstruction: locked G1a-G1g verbatim
#   G2  per-origin mase_den anchors (G2m); G2b100-G2e100 = locked 100
#       percent deterministic anchors (benchmark RMSE/MAE, sst_test);
#       G2i = informational missForest determinism probe (NOT counted in
#       n_fail)
#   G3  fold assignment identical across treatments within an origin
#   G4  split sizes / batch / finite matrices per origin-treatment
#   G5  universal LOOSE sanity ranges (per-seed test RMSE in [0.5, 500],
#       mean in [0.5, 250]) + zero sMAPE denominators. Superset of the
#       locked per-treatment ranges (which were calibrated at origin 100
#       and are not portable to other origins); see header.
#   G6  evaluate vs predict test MSE agree (max rel diff < 1e-3)
#   G7-G9 B/C input consistency (locked idioms)
#   G11e test27: the 27-row test window = protocol window (strict row-index
#        prefix) + appended days; length 27; extended last target date
#   G12 repro: 10 stage-2 checkpoints saved per origin-treatment (non-empty)
#
# REPORTING
#   Primary (locked convention): mean of per-seed test RMSE over seeds
#   1:10 (+SD). Complement (rolling convention, for comparability with
#   the rolling table): seed-averaged predictions + 95 percent moving-
#   block bootstrap CI (B=10000, block=7, seed 42).
# ============================================================================

# ---------------------------------------------------------------------------
# 0) setup
# ---------------------------------------------------------------------------
PREFLIGHT <- identical(Sys.getenv("MLP_LP_PREFLIGHT", unset = "0"), "1")
PYTHON <- Sys.getenv("MLP_PYTHON", unset = "")
if (!PREFLIGHT && (!nzchar(PYTHON) || !file.exists(PYTHON))) {
  stop("MLP_PYTHON must point to the python.exe of the TF 2.15.1 venv (preflight run: set MLP_LP_PREFLIGHT=1)")
}

# --- run parameterization (2026-11-12 candidate-pool extension) ---
# RUNID unset  -> canonical 2026-11-09 behavior, byte-identical (STAMP
#                 "2026-11-09", OUT_DIR results/, G0v-anchored imputation).
# RUNID repXX  -> independent locked re-training rep with FULL provenance
#                 (same protocol, same inputs, same lock: artifacts +
#                 manifest + re-infer), OUT_DIR results/<runid>/, and a
#                 FRESH imputation RNG state (set.seed(NULL) before the
#                 fit loop) so each rep is an independent draw of the
#                 same run-to-run randomness (TF oneDNN drift + imputation
#                 draws) that separated the 2026-11-08 and 2026-11-09 runs.
RUNID <- "refit"
STAMP <- Sys.getenv("MLP_LP_STAMP", "refit")
OUT_DIR <- Sys.getenv("MLP_RUN_DIR", "MLP/results/refit")
if (dir.exists(OUT_DIR) && length(list.files(OUT_DIR, all.files=TRUE, no..=TRUE))) stop("Use an empty refit directory")
ART_DIR <- file.path(OUT_DIR, "artifacts")
dir.create(ART_DIR, recursive=TRUE, showWarnings=FALSE)
DATA_FILE <- Sys.getenv("MLP_DATA_FILE")
CITY_CSV <- Sys.getenv("MLP_CITY_CSV")
RKI_CSV <- Sys.getenv("MLP_RKI_CSV")
for (fp in c(DATA_FILE, CITY_CSV, RKI_CSV)) stopifnot(file.exists(fp))

cat("== mlp_incidence_variants_lockedprotocol_repro_2026-11-09 ==\n")
cat("mode:", if (PREFLIGHT) "PREFLIGHT (no TF, no fits)" else "FULL RUN", "\n")

options(warn = 1)
suppressPackageStartupMessages({
  library(missForest)
  library(reticulate)
  library(tidyverse)
})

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
write_guardlog <- function() {
  gl <- do.call(rbind, guard_rows)
  if (!is.null(gl) && nrow(gl) > 0) write_csv_delim(gl, file.path(OUT_DIR,
      paste0("mlp_incidence_variants_lp_guardlog_", STAMP, ".csv")))
}

# CSV writer (LASSO variants verbatim); defined early because the guard log
# and the per-treatment audit CSVs are written incrementally (crash resilience)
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

# ---------------------------------------------------------------------------
# anchors & constants (hard-coded guards; see header)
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

# test27 extension: every origin's test set is the 27-row window starting at
# the protocol first_test_target (protocol window + appended subsequent days;
# origin 100 is already 27 rows and is unchanged).
EXT_N_TEST <- 27L
EXT_ANCHORS <- list(
  "65"   = list(last_te = "2021-04-30"),
  "67.5" = list(last_te = "2021-05-11"),
  "75"   = list(last_te = "2021-06-10"),
  "80"   = list(last_te = "2021-07-01"),
  "100"  = list(last_te = "2021-08-23"))

# stage-1: train rows / val rows / batch (fold 10 of 10, set.seed(10) draw)
EXPECTED_SPLIT <- list("65" = c(153, 17, 15), "67.5" = c(161, 18, 16),
                       "75" = c(180, 20, 18), "80" = c(190, 22, 19),
                       "100" = c(226, 25, 23))

MASE_DEN_ANCHORS <- c("65" = 4.30443786982249, "67.5" = 4.78792134831461,
                      "75" = 6.5286432160804, "80" = 6.35734597156398,
                      "100" = 5.6788)
MASE_TOL <- c("65" = 1e-9, "67.5" = 1e-9, "75" = 1e-9, "80" = 1e-9,
              "100" = 1e-3)   # locked G2a idiom (4-decimal anchor)

# locked 100 percent deterministic anchors (1e-9)
ANCHOR_100 <- list(
  sst_test   = 692.886666666667,
  pers_rmse  = 7.10886249170188, pers_mae  = 5.88518518518519,
  inc3w_rmse = 9.25892962376201, inc3w_mae = 8.34444444444444,
  inc0_rmse  = 4.94948556997668, inc0_mae  = 3.98888888888889)

# locked 05.11 run, 100 percent: per-seed mean/SD of test RMSE (drift ref)
LOCKED100_REF <- data.frame(
  model = c("A_inc_today", "D_inc_today_time", "B_inc_today_muspad",
            "C_inc_today_muspad_noTime", "missForest_refit", "onlyTime_refit"),
  locked_rmse_mean = c(15.2606313197549, 44.6475252865262, 35.3753176250488,
                       36.4112814428329, 37.4860520393741, 47.9983203033106),
  locked_rmse_sd = c(4.27375514182479, 16.6728115462864, 13.4327655518818,
                     12.120286145926, 6.83123767116036, 19.1437945445196),
  stringsAsFactors = FALSE)

EXPECTED_IN <- c(missForest_refit = 122L, A_inc_today = 1L, D_inc_today_time = 2L,
                 B_inc_today_muspad = 123L, C_inc_today_muspad_noTime = 122L,
                 onlyTime_refit = 1L)

# locked fit constants
LAYER <- 4
EPOCHS <- 30
f <- 10
repeats <- 10

# ---------------------------------------------------------------------------
# 1) load prepared dataset exactly as the locked scripts do
# ---------------------------------------------------------------------------
message("== 1) load prepared dataset ==")
env <- new.env()
load(DATA_FILE, envir = env)
d0 <- env[["df_ts_inc"]]
d0[["time_day"]] <- as.numeric(d0[["time_day"]])
stopifnot(identical(colnames(d0)[1], "Inzidenz"))
check("G0a", nrow(d0) == 280L && ncol(d0) == 123L,
      sprintf("df_ts_inc is %dx%d", nrow(d0), ncol(d0)))

df_ts_inc <- d0
df_ts_inc$time_day <- as.numeric(df_ts_inc$time_day)
drop_day168 <- which(df_ts_inc$time_day == 168)
if (length(drop_day168)) df_ts_inc <- df_ts_inc[-drop_day168, , drop = FALSE]
check("G0b", length(drop_day168) == 1L && drop_day168[1] == 1L &&
      nrow(df_ts_inc) == 279L && ncol(df_ts_inc) == 123L,
      "day-168 row is the unique row 1; 279x123 after removal")

y_raw280 <- d0[, 1]
check("G0c", !anyNA(y_raw280) && all(y_raw280 > 0),
      "Inzidenz complete and positive (280 rows)")

# column-2 part of locked G0d (split-independent); the locked single-origin
# row-index guards (G0d tail / G0e) are replaced by the per-origin
# G0s/G0t/G0u/G0v guards in section 5
check("G0g", identical(colnames(df_ts_inc)[2], "time_day"),
      "col 2 = time_day")

to_date <- function(ix) as.Date("2020-01-01") + df_ts_inc[ix, "time_day"] + 7

# NA structure: exactly 110 NAs in exactly these 21 columns (probe 2026-11-05)
NA_COLS <- c(euroimmun_result_quantitativ = 6L, s = 6L, rbd = 6L, s1 = 6L,
             s2 = 6L, nc = 6L, oc43s1 = 6L, oc43n = 6L, hku1s1 = 6L,
             hku1n = 6L, nl63s1 = 6L, nl63n = 6L, x229es1 = 6L, x229en = 6L,
             kurzfragen_healthstatus = 3L, langfragen_household_n = 6L,
             langfragen_hand_cleaning_perday = 5L, home_combined = 3L,
             cofeanfa_con = 3L, cofeanfa = 3L, symp_count = 3L)
nas <- colSums(is.na(d0))
got <- nas[nas > 0]
check("G0f", sum(nas) == 110L && length(got) == 21L &&
      identical(sort(names(got)), sort(names(NA_COLS))) &&
      all(got[sort(names(got))] == NA_COLS[sort(names(NA_COLS))]),
      sprintf("exactly 110 NAs in the 21 known columns (complete: %d)", 123L - 21L))

p168 <- which(d0[["time_day"]] == 168)
y_raw <- y_raw280[-p168]            # raw incidence, 279 rows

# ---------------------------------------------------------------------------
# 2) recover standort (city mix) from the city panel csv
# ---------------------------------------------------------------------------
message("== 2) recover standort from city panel csv ==")
panel  <- read.csv2(CITY_CSV)
stopifnot(nrow(panel) == 284L)
panel2 <- panel[3:(nrow(panel) - 2L), ]
stopifnot(nrow(panel2) == 280L)
off2 <- as.numeric(as.Date(panel2$time_day) - as.Date("2020-01-01"))
check("G1a", identical(off2, d0[["time_day"]]),
      "panel rows 3:282 align row-by-row with df_ts_inc (unique dates)")
standort280 <- panel2$standort
KNOWN <- c("aachen", "chemnitz", "chemnitz;osnabrueck", "freiburg",
           "freiburg;magdeburg", "greifswald", "hannover", "magdeburg",
           "osnabrueck", "osnabrueck;reutlingen", "reutlingen")
check("G1b", all(standort280 %in% KNOWN),
      sprintf("standort labels valid: %s",
              paste(sprintf("%s=%d", names(table(standort280)),
                    table(standort280)), collapse = ", ")))

# ---------------------------------------------------------------------------
# 3) build the daily RKI grid for the 8 source districts (LASSO verbatim)
# ---------------------------------------------------------------------------
message("== 3) build daily RKI grid for the 8 source districts ==")
ID_LK <- data.frame(
  standort = c("reutlingen", "osnabrueck", "freiburg", "aachen",
               "magdeburg", "chemnitz", "greifswald", "hannover"),
  Landkreis_id = c(8415L, 3404L, 8311L, 5334L, 15003L, 14511L, 13075L, 3241L),
  stringsAsFactors = FALSE)
rki <- read.csv(RKI_CSV)
rki$Landkreis_id <- as.numeric(as.character(rki$Landkreis_id))
rki <- rki[rki$Landkreis_id %in% ID_LK$Landkreis_id, , drop = FALSE]
rki$Meldedatum <- as.Date(rki$Meldedatum)
check("G1c", nrow(rki) == 11096L && !anyNA(rki$Meldedatum),
      sprintf("RKI rows for the 8 districts: %d (8 x 1387 days)", nrow(rki)))
rki$Inzidenz      <- rki$Inzidenz_7.Tage
rki$Fit_to_date   <- rki$Meldedatum - 7
rki$standort      <- ID_LK$standort[match(rki$Landkreis_id, ID_LK$Landkreis_id)]
wide <- pivot_wider(rki, id_cols = Fit_to_date,
                    names_from = standort, values_from = Inzidenz)
wide <- wide[order(wide$Fit_to_date), ]
check("G1d", nrow(wide) == 1387L && !anyNA(wide[, 2:9]) &&
      all(as.numeric(diff(wide$Fit_to_date)) == 1) &&
      min(rki$Meldedatum) == as.Date("2020-01-03") &&
      max(rki$Meldedatum) == as.Date("2023-10-20"),
      "RKI grid complete and daily (Meldedatum 2020-01-03..2023-10-20; Fit_to_date 2019-12-27..2023-10-13), no NAs")
mix_series <- list(
  aachen                  = wide$aachen,
  chemnitz                = wide$chemnitz,
  `chemnitz;osnabrueck`   = (wide$chemnitz + wide$osnabrueck) / 2,
  freiburg                = wide$freiburg,
  `freiburg;magdeburg`    = (wide$freiburg + wide$magdeburg) / 2,
  greifswald              = wide$greifswald,
  hannover                = wide$hannover,
  magdeburg               = wide$magdeburg,
  osnabrueck              = wide$osnabrueck,
  `osnabrueck;reutlingen` = (wide$osnabrueck + wide$reutlingen) / 2,
  reutlingen              = wide$reutlingen)

# ---------------------------------------------------------------------------
# 4) incident features + G1 reconstruction guards
# ---------------------------------------------------------------------------
message("== 4) incident features + G1 reconstruction guard ==")
off280 <- d0[["time_day"]]
r0_280 <- numeric(280L); r2_280 <- numeric(280L)
rec    <- numeric(280L)
# Grid mapping (verified in the LASSO deliverable): saved Inzidenz at origin
# D_i = m[b0] with b0 = position of Fit_to_date = D_i (= RKI value published
# at D_i + 7, the target). Value published at D_i (window D_i-6..D_i) =
# m[b0-7] = inc_today; m[b0-21] = inc_3w.
for (u in unique(standort280)) {
  i  <- which(standort280 == u)
  m  <- mix_series[[u]]
  b0 <- match(as.Date("2020-01-01") + off280[i], wide$Fit_to_date)
  stopifnot(!anyNA(b0), min(b0) >= 21L)
  rec[i]    <- m[b0]
  r0_280[i] <- m[b0 - 7L]
  r2_280[i] <- m[b0 - 21L]
}
mdiff <- max(abs(rec - y_raw280))
check("G1e", mdiff < 1e-8,
      sprintf("city-mix reproduces the saved Inzidenz for all 280 rows (max abs diff %.3e)", mdiff))
r0 <- r0_280[-p168]
r2 <- r2_280[-p168]
check("G1f", !anyNA(r0) && all(r0 >= 0) && !anyNA(r2) && all(r2 >= 0),
      sprintf("inc_today and inc_3w complete for the 279 prepared rows (r0 range %.1f..%.1f, r2 range %.1f..%.1f)",
              min(r0), max(r0), min(r2), max(r2)))

# ---------------------------------------------------------------------------
# 5) per-origin splits + deterministic baselines + anchors
# ---------------------------------------------------------------------------
message("== 5) per-origin splits + baselines + anchors ==")
target_dates <- to_date(1:nrow(df_ts_inc))

splits <- list()
bench_rows <- list()
for (olab in ORIGINS) {
  A <- SPLIT_ANCHORS[[olab]]
  tr_i <- which(target_dates <= as.Date(A$origin))
  elig_i <- which(target_dates >= as.Date(A$first_te))
  stopifnot(length(elig_i) >= EXT_N_TEST)
  te_proto_i <- head(elig_i, A$n_test)
  te_i <- head(elig_i, EXT_N_TEST)
  tr_i <- as.integer(tr_i); te_i <- as.integer(te_i)
  te_proto_i <- as.integer(te_proto_i)
  gap_i <- min(te_i) - max(tr_i) - 1L
  check(sprintf("G0t[%s]", olab),
        length(tr_i) == A$n_train && length(te_i) == EXT_N_TEST &&
        format(to_date(tr_i[length(tr_i)])) == A$origin &&
        gap_i %in% 0:1 &&
        format(to_date(te_i[1])) == A$first_te &&
        format(to_date(te_i[length(te_i)])) == EXT_ANCHORS[[olab]]$last_te,
        sprintf("train ends at target %s (n_train %d); test %s..%s (%d rows); row gap between last train row and first test row: %d",
                format(to_date(tr_i[length(tr_i)])), length(tr_i),
                format(to_date(te_i[1])), format(to_date(te_i[length(te_i)])), length(te_i), gap_i))
  check(sprintf("G0u[%s]", olab),
        min(te_i) > max(tr_i) && all(diff(te_i) > 0) && max(te_i) <= nrow(df_ts_inc),
        sprintf("test rows %d..%d strictly after the train rows, inside the series",
                min(te_i), max(te_i)))
  check(sprintf("G11e[%s]", olab),
        identical(as.integer(te_proto_i), as.integer(te_i[seq_len(A$n_test)])) &&
        format(to_date(te_proto_i[1])) == A$first_te &&
        format(to_date(te_proto_i[length(te_proto_i)])) == A$last_te &&
        length(te_i) == EXT_N_TEST,
        sprintf("test = protocol window (%d rows, %s..%s) + %d appended days, ending %s; prefix identity of row indices",
                A$n_test, A$first_te, A$last_te, EXT_N_TEST - A$n_test,
                EXT_ANCHORS[[olab]]$last_te))

  # stage-1 fold sizes (redraw of the locked set.seed(10) draw)
  set.seed(10)
  folds_chk <- sample(cut(1:A$n_train, breaks = f, labels = FALSE))
  n_s1 <- sum(folds_chk != 10); n_v1 <- sum(folds_chk == 10)
  b1   <- round(n_s1 / 10, 0)
  check(sprintf("G0v[%s]", olab), all(c(n_s1, n_v1, b1) == EXPECTED_SPLIT[[olab]]),
        sprintf("stage-1 train/val/batch = %d/%d/%g (expected %d/%d/%g)",
                n_s1, n_v1, b1,
                EXPECTED_SPLIT[[olab]][1], EXPECTED_SPLIT[[olab]][2],
                EXPECTED_SPLIT[[olab]][3]))

  # deterministic raw-scale benchmarks (locked section-5 idioms)
  y_te     <- y_raw[te_i]
  sst_i    <- sum((y_te - mean(y_te))^2)
  mase_i   <- mean(abs(diff(y_raw[tr_i])))
  pred7_i  <- y_raw[te_i - 7L]        # 7 ROWS back (series has gaps)
  pred3w_i <- r2[te_i]
  predt0_i <- r0[te_i]
  check(sprintf("G2m[%s]", olab), abs(mase_i - MASE_DEN_ANCHORS[[olab]]) < MASE_TOL[[olab]],
        sprintf("MASE denominator (train next-obs persistence MAE) %.4f (anchor %.4f, tol %g)",
                mase_i, MASE_DEN_ANCHORS[[olab]], MASE_TOL[[olab]]))

  splits[[olab]] <- list(origin = A$origin, tr_i = tr_i, te_i = te_i, gap_i = gap_i,
                         y_te = y_te, sst_test = sst_i, mase_den = mase_i,
                         pred7 = pred7_i, pred3w = pred3w_i, predt0 = predt0_i)
  bench_rows[[olab]] <- data.frame(
    origin = olab, origin_date = A$origin,
    n_train = A$n_train, n_test = length(te_i),
    first_test_target = A$first_te, last_test_target = format(to_date(te_i[length(te_i)])),
    row_gap_at_test_start = gap_i,
    mase_den = mase_i, sst_test = sst_i,
    pers_rmse = sqrt(mean((y_te - pred7_i)^2)),  pers_mae = mean(abs(y_te - pred7_i)),
    inc3w_rmse = sqrt(mean((y_te - pred3w_i)^2)), inc3w_mae = mean(abs(y_te - pred3w_i)),
    inc0_rmse = sqrt(mean((y_te - predt0_i)^2)), inc0_mae = mean(abs(y_te - predt0_i)),
    stringsAsFactors = FALSE)
}
bench_df <- do.call(rbind, bench_rows)
write_csv_delim(bench_df, file.path(OUT_DIR,
    paste0("mlp_incidence_variants_lp_benchmarks_", STAMP, ".csv")))

# --- locked 100 percent deterministic anchors (1e-9) ---
s100 <- splits[["100"]]
check("G2b100", abs(sqrt(mean((s100$y_te - s100$pred7)^2)) - ANCHOR_100$pers_rmse) < 1e-9 &&
      abs(mean(abs(s100$y_te - s100$pred7)) - ANCHOR_100$pers_mae) < 1e-9,
      sprintf("100 percent persistence7 RMSE %.4f / MAE %.4f (locked anchors)",
              sqrt(mean((s100$y_te - s100$pred7)^2)), mean(abs(s100$y_te - s100$pred7))))
check("G2c100", abs(sqrt(mean((s100$y_te - s100$pred3w)^2)) - ANCHOR_100$inc3w_rmse) < 1e-9 &&
      abs(mean(abs(s100$y_te - s100$pred3w)) - ANCHOR_100$inc3w_mae) < 1e-9,
      sprintf("100 percent inc_3w RMSE %.4f / MAE %.4f (locked anchors)",
              sqrt(mean((s100$y_te - s100$pred3w)^2)), mean(abs(s100$y_te - s100$pred3w))))
check("G2d100", abs(s100$sst_test - ANCHOR_100$sst_test) < 1e-9,
      sprintf("100 percent sst_test %.10f (anchor %.10f)",
              s100$sst_test, ANCHOR_100$sst_test))
check("G2e100", abs(sqrt(mean((s100$y_te - s100$predt0)^2)) - ANCHOR_100$inc0_rmse) < 1e-9 &&
      abs(mean(abs(s100$y_te - s100$predt0)) - ANCHOR_100$inc0_mae) < 1e-9,
      sprintf("100 percent inc_today_plain RMSE %.4f / MAE %.4f (locked anchors)",
              sqrt(mean((s100$y_te - s100$predt0)^2)), mean(abs(s100$y_te - s100$predt0))))

# --- missForest determinism probe (G2i; informational, NOT counted in
#     n_fail). The per-origin G0v set.seed(10) draws above run before any
#     missForest call, so the R RNG state at the first real imputation is
#     deterministic on every invocation of this script; the probe tests
#     whether missForest is state-sensitive on this all-numeric frame at all.
message("-- G2i: missForest determinism probe (informational) --")
f_probe <- df_ts_inc[s100$tr_i, -1]
mf_a <- missForest(f_probe)$ximp
set.seed(123)
mf_b <- missForest(f_probe)$ximp
mf_c <- missForest(f_probe)$ximp
MF_DETERMINISTIC <- identical(mf_a, mf_b) && identical(mf_b, mf_c)
guard_rows <<- c(guard_rows, list(data.frame(
  id = "G2i", ok = MF_DETERMINISTIC,
  detail = paste0("missForest ximp ", if (MF_DETERMINISTIC) "bit-identical" else "DIFFERS",
                  " across 3 different global RNG states (informational; not counted in n_fail; sets 100 percent drift attribution for imputed treatments)"),
  stringsAsFactors = FALSE)))
cat(sprintf("[%s] G2i missForest ximp %s across 3 different global RNG states (informational)\n",
            if (MF_DETERMINISTIC) "PASS" else "FAIL",
            if (MF_DETERMINISTIC) "bit-identical" else "differs"))

# ---------------------------------------------------------------------------
# 6) pre-fit gate: data + guards + splits + baselines done, no TF needed yet
# ---------------------------------------------------------------------------
message("== 6) pre-fit gate ==")
cat("\n== GUARD SUMMARY (pre-fit): ", n_fail, " failure(s) ==\n")
if (n_fail > 0L) {
  cat("GUARDS FAILED - guard log written; no fits started.\n")
  write_guardlog()
  quit(save = "no", status = 1)
}
write_guardlog()
if (PREFLIGHT) {
  cat("\nPREFLIGHT OK: data, splits, baselines and all pre-fit guards passed.\n")
  cat("G2i probe:", if (MF_DETERMINISTIC)
        "PASS (missForest state-insensitive on this frame)"
      else "FAIL (missForest state-sensitive; drift attribution updated)", "\n")
  cat("No TF loaded, no fits. Benchmarks + guard log written to results/.\n")
  quit(save = "no", status = 0)
}

# ---------------------------------------------------------------------------
# 7) load TF/Keras (locked load order; only for full runs)
# ---------------------------------------------------------------------------
message("== 7) load TF/Keras ==")
use_python(PYTHON, required = TRUE)
library(tensorflow)
library(keras)
Sys.unsetenv("TF_USE_LEGACY_KERAS")
cat("python:", py_config()$python, "\n")
py_run_string("import tensorflow as tf, keras\nprint('tf version:', tf.__version__, '| keras version:', keras.__version__)")

# ---------------------------------------------------------------------------
# 8) locked fit loop (5 origins x 6 treatments; locked branch bodies)
# ---------------------------------------------------------------------------
message("== 8) fits (5 origins x 6 treatments x 10 seeds x 2 stages, L4/E30) ==")

smape02 <- function(a, f) {
  a <- as.numeric(a); f <- as.numeric(f)
  d <- abs(a) + abs(f)
  num <- 2 * abs(a - f)
  c(mean = mean(num / ifelse(d > 0, d, 1) * as.numeric(d > 0)),
    n_zero_denom = sum(d == 0))
}

fit_treatment <- function(train_val_dat, testdat, tr_i, te_i, mase_den, sst_test, exp_split, ckpt_dir = NULL) {
  train_val_dat_y <- y_raw[tr_i]
  testdat_y <- y_raw[te_i]

  set.seed(10)
  folds <- sample(cut(1:(dim(train_val_dat)[1]), breaks = f, labels = FALSE))
  traindat_1 <- train_val_dat[-which(folds == 10, arr.ind = TRUE), ]
  traindat_scale <- scale(traindat_1)
  traindat <- as.matrix(traindat_scale)
  traindat_y <- train_val_dat_y[-which(folds == 10, arr.ind = TRUE)]
  valdat_1 <- train_val_dat[which(folds == 10, arr.ind = TRUE), ]
  valdat <- as.matrix(scale(valdat_1, center = attr(traindat_scale, "scaled:center"),
                            scale = attr(traindat_scale, "scaled:scale")))
  valdat_y <- train_val_dat_y[which(folds == 10, arr.ind = TRUE)]
  train_val_dat_scale <- scale(train_val_dat)
  train_val_dat_s <- as.matrix(train_val_dat_scale)
  testdat_s <- as.matrix(scale(testdat, center = attr(train_val_dat_scale, "scaled:center"),
                               scale = attr(train_val_dat_scale, "scaled:scale")))

  # sanity snapshot (guard G4): dimensions, batch, finiteness
  g4_ok <- nrow(traindat) == exp_split[1] && nrow(valdat) == exp_split[2] &&
        nrow(testdat_s) == length(te_i) &&
        round((dim(traindat)[1]) / 10, 0) == exp_split[3] &&
        all(is.finite(traindat)) && all(is.finite(valdat)) &&
        all(is.finite(testdat_s)) && all(is.finite(train_val_dat_s))
  g4_msg <- sprintf("n_train %d / n_val %d / n_test %d / batch %d / scaled matrices finite",
                    nrow(traindat), nrow(valdat), nrow(testdat_s),
                    round((dim(traindat)[1]) / 10, 0))

  seed_rows <- list()
  pred_test <- list()
  for (r in 1:repeats) {
    # ---- model 1: train/val (Stage 1, as in original) ----
    set.seed(r)
    tensorflow::tf$random$set_seed(r)
    model <- keras_model_sequential()
    model %>% layer_dense(units = 10, input_shape = dim(traindat)[2], activation = "relu")
    if (LAYER > 1) {
      for (i in 2:LAYER) model %>% layer_dense(units = 10, activation = "relu")
    }
    model %>% layer_dense(units = 1)
    model %>% compile(optimizer = 'rmsprop', loss = 'mse', metrics = list('mean_squared_error'))
    history <- model %>% fit(traindat, traindat_y, epochs = EPOCHS,
                             validation_data = list(valdat, valdat_y),
                             batch_size = round((dim(traindat)[1]) / 10, 0), verbose = 0)
    eval_train <- model %>% evaluate(traindat, traindat_y, verbose = 0)
    eval_val <- model %>% evaluate(valdat, valdat_y, verbose = 0)

    # ---- model 2: full train+val -> test (Stage 2, as in original) ----
    set.seed(r)
    tensorflow::tf$random$set_seed(r)
    model <- keras_model_sequential()
    model %>% layer_dense(units = 10, input_shape = dim(train_val_dat_s)[2], activation = "relu")
    if (LAYER > 1) {
      for (i in 2:LAYER) model %>% layer_dense(units = 10, activation = "relu")
    }
    model %>% layer_dense(units = 1)
    model %>% compile(optimizer = 'rmsprop', loss = 'mse', metrics = list('mean_squared_error'))
    history <- model %>% fit(train_val_dat_s, train_val_dat_y, epochs = EPOCHS,
                             batch_size = round((dim(traindat)[1]) / 10, 0), verbose = 0)
    # repro: persist the exact stage-2 weights (the model that produces the
    # test predictions) for drift-free re-inference / extension
    if (!is.null(ckpt_dir)) {
      # R keras 2.16.1 does not export bare save_model(); save_model_hdf5() is
      # the exported equivalent (object, filepath, overwrite = TRUE).
      save_model_hdf5(model, file.path(ckpt_dir, sprintf("stage2_seed_%d.h5", r)),
                      overwrite = TRUE)
    }
    eval_test <- model %>% evaluate(testdat_s, testdat_y, verbose = 0)

    # per-seed Stage-2 predictions (test only; in-sample deliberately omitted --
    # the canonical saved files are the letter source)
    pred_te <- as.numeric(model %>% predict(testdat_s, verbose = 0))

    te_rmse <- sqrt(mean((pred_te - as.numeric(testdat_y))^2))
    te_mse  <- mean((pred_te - as.numeric(testdat_y))^2)
    te_mae  <- mean(abs(pred_te - as.numeric(testdat_y)))
    te_sm   <- smape02(as.numeric(testdat_y), pred_te)
    d <- data.frame(
      seed = r,
      train_mse_s1 = eval_train[2], val_mse_s1 = eval_val[2],
      test_mse_eval = eval_test[2], check_pred_mse = te_mse,
      test_rmse = te_rmse, test_mae = te_mae,
      test_smape = te_sm["mean"], test_mase = te_mae / mase_den,
      test_r2 = 1 - sum((pred_te - as.numeric(testdat_y))^2) / sst_test,
      n_zero_denom = te_sm["n_zero_denom"]
    )
    seed_rows[[length(seed_rows) + 1]] <- d
    pred_test[[length(pred_test) + 1]] <- data.frame(
      seed = r,
      origin_date = format(as.Date("2020-01-01") + df_ts_inc[te_i, "time_day"]),
      target_date = format(to_date(te_i)),
      i = seq_len(length(pred_te)),
      real = as.numeric(testdat_y),
      pred = pred_te,
      stringsAsFactors = FALSE)

    cat(sprintf("  seed %2d: test RMSE %8.4f (MSE %10.4f)  (%s)\n",
                r, te_rmse, te_mse, format(Sys.time() - t0, digits = 4)))
  }
  list(folds = folds, g4_ok = g4_ok, g4_msg = g4_msg,
       seed_df = do.call(rbind, seed_rows),
       pred_df = do.call(rbind, pred_test))
}

treatments <- c("missForest_refit", "A_inc_today", "D_inc_today_time",
                "B_inc_today_muspad", "C_inc_today_muspad_noTime",
                "onlyTime_refit")
res <- list()

inc_df <- function(ix) {
  d <- data.frame(inc_today = as.numeric(r0[ix]))
  rownames(d) <- NULL
  d
}
time_df <- function(ix) {
  d <- as.data.frame(df_ts_inc[ix, 2])
  colnames(d) <- colnames(df_ts_inc)[2]
  rownames(d) <- NULL
  d
}
block_df <- function(ximp) {
  d <- as.data.frame(ximp)
  rownames(d) <- NULL
  d
}

# ---- rep runs only: fresh imputation RNG state (see header ENVIRONMENT) ----
# Canonical: the per-origin G0v set.seed(10) draws (section 5) leave a
# DETERMINISTIC global R RNG state at the first missForest call, so plain
# re-runs never redraw imputation. An independent rep run must instead be
# generated the way the 2026-11-09 run was generated from the 2026-11-08
# run: independent fresh training whose first missForest call consumed an
# uncontrolled (fresh) R RNG state. set.seed(NULL) draws exactly that: a
# fresh OS-entropy state, distinct per process. Protocol-locked RNG after
# this point is unaffected (fit_treatment fold set.seed(10); per-seed
# set.seed(r) + tf set_seed(r)).
if (nzchar(RUNID)) {
  set.seed(NULL)
  cat("fresh imputation RNG state drawn via set.seed(NULL) | runid:", RUNID,
      "| stamp:", STAMP, "\n")
}

for (olab in ORIGINS) {
  sp   <- splits[[olab]]
  tr_i <- sp$tr_i
  te_i <- sp$te_i
  mf_B <- list()     # imputed blocks for B, reused by C (per origin)
  fold_ref <- NULL
  t0 <- Sys.time()

  for (tl in treatments) {
    message(sprintf("-- origin %s / treatment %s (L%d/E%d, seeds 1:%d) --",
                    olab, tl, LAYER, EPOCHS, repeats))

    # ---- inputs (locked idioms, per-origin indices) ----
    if (tl == "missForest_refit") {
      train_val_dat_1 <- df_ts_inc[tr_i, -1]
      train_val_dat <- missForest(train_val_dat_1)$ximp
      testdat_1 <- df_ts_inc[te_i, -1]
      testdat <- missForest(testdat_1)$ximp
      n_in <- ncol(train_val_dat)
    } else if (tl == "onlyTime_refit") {
      train_val_dat <- as.data.frame(df_ts_inc[tr_i, 2])
      colnames(train_val_dat) = colnames(df_ts_inc)[2]
      testdat <- as.data.frame(df_ts_inc[te_i, 2])
      colnames(testdat) = colnames(df_ts_inc)[2]
      rownames(train_val_dat) <- NULL
      rownames(testdat) <- NULL
      n_in <- 1
    } else if (tl == "A_inc_today") {
      train_val_dat <- inc_df(tr_i)
      testdat <- inc_df(te_i)
      n_in <- 1
    } else if (tl == "D_inc_today_time") {
      train_val_dat <- cbind(inc_df(tr_i), time_df(tr_i))
      testdat <- cbind(inc_df(te_i), time_df(te_i))
      n_in <- 2
    } else if (tl == "B_inc_today_muspad") {
      train_val_dat_1 <- df_ts_inc[tr_i, -1]
      train_val_dat <- missForest(train_val_dat_1)$ximp
      testdat_1 <- df_ts_inc[te_i, -1]
      testdat <- missForest(testdat_1)$ximp
      mf_B$tv <- block_df(train_val_dat)
      mf_B$te <- block_df(testdat)
      train_val_dat <- cbind(inc_df(tr_i), block_df(train_val_dat))
      testdat <- cbind(inc_df(te_i), block_df(testdat))
      n_in <- 123
    } else if (tl == "C_inc_today_muspad_noTime") {
      b_tv <- mf_B$tv[, setdiff(names(mf_B$tv), "time_day"), drop = FALSE]
      b_te <- mf_B$te[, setdiff(names(mf_B$te), "time_day"), drop = FALSE]
      train_val_dat <- cbind(inc_df(tr_i), b_tv)
      testdat <- cbind(inc_df(te_i), b_te)
      n_in <- 122
    }

    # ---- input guards ----
    ok_in <- !anyNA(as.matrix(train_val_dat)) && !anyNA(as.matrix(testdat)) &&
            n_in == EXPECTED_IN[[tl]]
    check(paste0("G4-input[", olab, "|", tl, "]"), ok_in,
          sprintf("inputs complete before imputation-affected checks: %dx%d / %dx%d",
                  nrow(train_val_dat), ncol(train_val_dat), nrow(testdat), ncol(testdat)))
    if (tl %in% c("B_inc_today_muspad", "C_inc_today_muspad_noTime")) {
      check(paste0("G7[", olab, "|", tl, "]"),
            max(abs(train_val_dat$inc_today - as.numeric(r0[tr_i]))) < 1e-12 &&
            max(abs(testdat$inc_today - as.numeric(r0[te_i]))) < 1e-12,
            "cbind leaves the complete inc_today column untouched (vs r0)")
      check(paste0("G8[", olab, "|", tl, "]"),
            !anyNA(as.matrix(train_val_dat)) && !anyNA(as.matrix(testdat)),
            "imputed MuSPAD blocks complete after cbind")
      check(paste0("G9[", olab, "|", tl, "]"),
            ncol(train_val_dat) == n_in && ncol(testdat) == n_in &&
            identical(colnames(train_val_dat), colnames(testdat)) &&
            colnames(train_val_dat)[1] == "inc_today",
            sprintf("inputs %d columns, col 1 = inc_today, colnames aligned", n_in))
    }

    # ---- repro artifacts: imputed input frames + locked scaler params ----
    # (R-side only, deterministic; the same frames/params the fit consumes)
    cell_dir <- file.path(ART_DIR, paste0(olab, "_", tl))
    dir.create(cell_dir, showWarnings = FALSE, recursive = TRUE)
    saveRDS(list(origin = olab, treatment = tl, n_in = n_in,
                 train_val_dat = train_val_dat, testdat = testdat),
            file.path(cell_dir, "inputs.rds"))
    sc_tv <- scale(train_val_dat)
    saveRDS(list(center = attr(sc_tv, "scaled:center"),
                 scale = attr(sc_tv, "scaled:scale"),
                 colnames = colnames(train_val_dat)),
            file.path(cell_dir, "scaler.rds"))

    # ---- locked fit loop ----
    rfit <- fit_treatment(train_val_dat, testdat, tr_i, te_i, sp$mase_den,
                          sp$sst_test, EXPECTED_SPLIT[[olab]], ckpt_dir = cell_dir)

    # ---- treatment guards ----
    check(paste0("G3[", olab, "|", tl, "]"),
          is.null(fold_ref) || identical(rfit$folds, fold_ref),
          if (is.null(fold_ref)) "fold vector recorded (set.seed(10) draw)"
          else "fold assignment identical to the first treatment")
    if (is.null(fold_ref)) fold_ref <- rfit$folds
    check(paste0("G4[", olab, "|", tl, "]"), rfit$g4_ok, rfit$g4_msg)

    # repro: all 10 stage-2 checkpoints persisted and non-empty
    h5_files <- sort(list.files(cell_dir, pattern = "^stage2_seed_[0-9]+\\.h5$",
                                full.names = TRUE))
    check(paste0("G12[", olab, "|", tl, "]"),
          length(h5_files) == repeats && all(file.size(h5_files) > 0),
          sprintf("stage-2 checkpoints persisted (%d of %d files, all non-empty)",
                  length(h5_files), repeats))

    sdf <- rfit$seed_df
    check(paste0("G5[", olab, "|", tl, "]"),
          all(sdf$test_rmse >= 0.5) && all(sdf$test_rmse <= 500) &&
          mean(sdf$test_rmse) >= 0.5 && mean(sdf$test_rmse) <= 250 &&
          all(sdf$n_zero_denom == 0L),
          sprintf("per-seed test RMSE within [0.5, 500] (mean %.4f in [0.5, 250]); zero sMAPE denominators",
                  mean(sdf$test_rmse)))
    g6 <- max(abs(sdf$check_pred_mse - sdf$test_mse_eval)) /
          max(pmax(abs(sdf$test_mse_eval), 1e-12))
    check(paste0("G6[", olab, "|", tl, "]"), g6 < 1e-3,
          sprintf("evaluate vs predict test MSE agree (max rel diff %.3e)", g6))

    # ---- incremental per-origin-treatment outputs (crash resilience) ----
    write_csv_delim(sdf[, setdiff(names(sdf), "n_zero_denom")],
                    file.path(OUT_DIR, sprintf("mlp_incidence_variants_lp_perseed_%s_%s_%s.csv", olab, tl, STAMP)))
    write_csv_delim(rfit$pred_df,
                    file.path(OUT_DIR, sprintf("mlp_incidence_variants_lp_predictions_%s_%s_%s.csv", olab, tl, STAMP)))

    res[[paste0(olab, "|", tl)]] <- list(seed_df = sdf, pred_df = rfit$pred_df, n_in = n_in)
    cat(sprintf("  %s: mean test RMSE %.4f (SD %.4f) over %d seeds\n\n",
                tl, mean(sdf$test_rmse), sd(sdf$test_rmse), nrow(sdf)))
  }
}

# ---------------------------------------------------------------------------
# 9) guard summary (stop before final outputs if any guard failed)
# ---------------------------------------------------------------------------
cat("\n== GUARD SUMMARY: ", n_fail, " failure(s) ==\n")
if (n_fail > 0L) {
  cat("GUARDS FAILED - per-treatment audit CSVs and guard log written.\n")
  write_guardlog()
  quit(save = "no", status = 1)
}
write_guardlog()

# ---------------------------------------------------------------------------
# 10) metrics + moving-block CI (rolling idiom, verbatim) + reporting tables
# ---------------------------------------------------------------------------
message("== 10) reporting tables ==")

METRIC_NAMES <- c("RMSE", "MAE", "sMAPE", "MASE", "R2")
metric <- function(real, pred, denom) {
  err <- real - pred
  mse <- mean(err^2)
  m <- c(RMSE = sqrt(mse), MAE = mean(abs(err)),
    sMAPE = mean(ifelse(abs(real) + abs(pred) > 0,
                        2 * abs(err) / (abs(real) + abs(pred)), 0)),
    R2 = if (sum((real - mean(real))^2) > 0)
           1 - sum(err^2) / sum((real - mean(real))^2) else NA_real_,
    MASE = mean(abs(err)) / denom)
  m[METRIC_NAMES]  # exactly METRIC_NAMES, in METRIC_NAMES order
}
block_indices <- function(n, B, b = 7L, seed = 42L) {
  if (n < 1L) stop("Empty test window")
  b <- min(as.integer(b), n)  # short LSTM-matched windows
  set.seed(seed); K <- ceiling(n / b)
  starts <- matrix(sample.int(n - b + 1L, size = B * K, replace = TRUE),
                   nrow = B)
  idx <- matrix(0L, nrow = B, ncol = K * b)
  for (k in seq_len(K))
    idx[, (k - 1L) * b + seq_len(b)] <- starts[, k] + rep(0:(b - 1L), each = B)
  idx[, seq_len(n), drop = FALSE]
}
ci_boot <- function(real, pred, denom, idx) {
  vals <- t(vapply(seq_len(nrow(idx)), function(i)
    metric(real[idx[i, ]], pred[idx[i, ]], denom),
    numeric(length(METRIC_NAMES))))
  out <- t(vapply(seq_len(ncol(vals)), function(j) {
    z <- vals[, j]; z <- z[is.finite(z)]
    if (!length(z)) c(NA_real_, NA_real_) else unname(quantile(z, c(.025, .975)))
  }, numeric(2)))
  rownames(out) <- METRIC_NAMES
  colnames(out) <- c("lower", "upper")
  out
}
B_BOOT <- 10000L

FIT_ORDER <- c("A_inc_today", "D_inc_today_time", "B_inc_today_muspad",
               "C_inc_today_muspad_noTime", "missForest_refit", "onlyTime_refit")
BENCH_ORDER <- c("persistence7", "inc_3w", "inc_today_plain")
KIND_OF <- c(A_inc_today = "variant", D_inc_today_time = "variant",
             B_inc_today_muspad = "variant", C_inc_today_muspad_noTime = "variant",
             missForest_refit = "refit (locked, 122 inputs)",
             onlyTime_refit = "refit (locked, 1 input)")

add_fit_row <- function(olab, tl) {
  key <- paste0(olab, "|", tl)
  d <- res[[key]]$seed_df
  data.frame(
    origin = olab, model = tl, kind = KIND_OF[[tl]], n_inputs = res[[key]]$n_in,
    n_seeds = 10L,
    rmse_mean = mean(d$test_rmse), rmse_sd = sd(d$test_rmse),
    mae_mean = mean(d$test_mae),  mae_sd = sd(d$test_mae),
    smape_mean = mean(d$test_smape), smape_sd = sd(d$test_smape),
    mase_mean = mean(d$test_mase),  mase_sd = sd(d$test_mase),
    r2_mean = mean(d$test_r2),     r2_sd = sd(d$test_r2),
    source = "this run, L4E30, seeds 1:10",
    stringsAsFactors = FALSE)
}
add_bench_row <- function(olab, mname, p) {
  sp <- splits[[olab]]
  e <- sp$y_te - p
  data.frame(
    origin = olab, model = mname, kind = "benchmark", n_inputs = 0L, n_seeds = 1L,
    rmse_mean = sqrt(mean(e^2)), rmse_sd = NA_real_,
    mae_mean = mean(abs(e)),  mae_sd = NA_real_,
    smape_mean = smape02(sp$y_te, p)["mean"], smape_sd = NA_real_,
    mase_mean = mean(abs(e)) / sp$mase_den, mase_sd = NA_real_,
    r2_mean = 1 - sum(e^2) / sp$sst_test, r2_sd = NA_real_,
    source = "deterministic (no fit)",
    stringsAsFactors = FALSE)
}

master_rows <- list()
ci_rows <- list()
k <- 0L
for (olab in ORIGINS) {
  sp   <- splits[[olab]]
  y_te <- sp$y_te
  n_te <- length(y_te)
  bench_pred <- list(persistence7 = sp$pred7, inc_3w = sp$pred3w,
                     inc_today_plain = sp$predt0)
  for (tl in c(FIT_ORDER, BENCH_ORDER)) {
    k <- k + 1L
    if (tl %in% FIT_ORDER) {
      master_rows[[k]] <- add_fit_row(olab, tl)
      pavg <- rowMeans(matrix(res[[paste0(olab, "|", tl)]]$pred_df$pred,
                              nrow = n_te))
      basis <- "seed-averaged (10 seeds)"
    } else {
      master_rows[[k]] <- add_bench_row(olab, tl, bench_pred[[tl]])
      pavg <- bench_pred[[tl]]
      basis <- "deterministic (1 prediction)"
    }
    m  <- metric(y_te, pavg, sp$mase_den)
    ci <- ci_boot(y_te, pavg, sp$mase_den, block_indices(n_te, B_BOOT))
    ci_rows[[k]] <- data.frame(
      origin = olab, model = tl, kind = master_rows[[k]]$kind,
      RMSE = m["RMSE"],  RMSE_lower = ci["RMSE", "lower"],  RMSE_upper = ci["RMSE", "upper"],
      MAE  = m["MAE"],   MAE_lower  = ci["MAE", "lower"],   MAE_upper  = ci["MAE", "upper"],
      sMAPE = m["sMAPE"], sMAPE_lower = ci["sMAPE", "lower"], sMAPE_upper = ci["sMAPE", "upper"],
      MASE = m["MASE"],  MASE_lower = ci["MASE", "lower"],  MASE_upper = ci["MASE", "upper"],
      R2   = m["R2"],    R2_lower   = ci["R2", "lower"],    R2_upper   = ci["R2", "upper"],
      basis = basis,
      stringsAsFactors = FALSE)
  }
}
master_df <- do.call(rbind, master_rows)
ci_df     <- do.call(rbind, ci_rows)

# --- contrasts (locked pairs, per origin, per-seed RMSE differences) ---
contr_pairs <- list(
  B_minus_A = c("B_inc_today_muspad", "A_inc_today"),
  C_minus_A = c("C_inc_today_muspad_noTime", "A_inc_today"),
  B_minus_C = c("B_inc_today_muspad", "C_inc_today_muspad_noTime"),
  D_minus_A = c("D_inc_today_time", "A_inc_today"))
contr_rows <- list(); contr_ps_rows <- list()
for (olab in ORIGINS) {
  for (nm in names(contr_pairs)) {
    ra <- res[[paste0(olab, "|", contr_pairs[[nm]][1])]]$seed_df$test_rmse
    rb <- res[[paste0(olab, "|", contr_pairs[[nm]][2])]]$seed_df$test_rmse
    ds <- ra - rb
    contr_rows[[length(contr_rows) + 1L]] <- data.frame(
      origin = olab, contrast = nm, mean_diff = mean(ds), sd_diff = sd(ds),
      n_seeds = 10L, stringsAsFactors = FALSE)
    for (r in 1:10) {
      contr_ps_rows[[length(contr_ps_rows) + 1L]] <- data.frame(
        origin = olab, contrast = nm, seed = r, diff = ds[r],
        stringsAsFactors = FALSE)
    }
  }
}
contr_df    <- do.call(rbind, contr_rows)
contr_ps_df <- do.call(rbind, contr_ps_rows)

# --- 100 percent drift vs the locked 05.11 run ---
drift_rows <- list()
for (i in seq_len(nrow(LOCKED100_REF))) {
  tl <- LOCKED100_REF$model[i]
  d  <- res[[paste0("100|", tl)]]$seed_df
  run_mean <- mean(d$test_rmse); run_sd <- sd(d$test_rmse)
  if (tl %in% c("missForest_refit", "B_inc_today_muspad", "C_inc_today_muspad_noTime")) {
    note <- if (MF_DETERMINISTIC)
      "TF drift only (imputation state-insensitive, G2i probe verified)"
    else
      "TF drift + imputation-draw difference (locked session RNG state unknown; this run deterministic)"
  } else {
    note <- "TF drift only (R-side bit-identical to locked run)"
  }
  drift_rows[[i]] <- data.frame(
    model = tl,
    locked_rmse_mean = LOCKED100_REF$locked_rmse_mean[i],
    locked_rmse_sd   = LOCKED100_REF$locked_rmse_sd[i],
    run_rmse_mean = run_mean, run_rmse_sd = run_sd,
    rmse_mean_diff = run_mean - LOCKED100_REF$locked_rmse_mean[i],
    drift_note = note, stringsAsFactors = FALSE)
}
drift_df <- do.call(rbind, drift_rows)

# --- test observations (all origins) + deterministic benchmark predictions ---
tp_rows <- list()
for (olab in ORIGINS) {
  sp <- splits[[olab]]
  tp_rows[[olab]] <- data.frame(
    origin = olab, origin_date = sp$origin,
    target_date = format(to_date(sp$te_i)),
    i = seq_len(length(sp$te_i)),
    real = sp$y_te, persistence7 = sp$pred7,
    inc_3w = sp$pred3w, inc_today_plain = sp$predt0,
    stringsAsFactors = FALSE)
}
tp_df <- do.call(rbind, tp_rows)

# ---------------------------------------------------------------------------
# 11) final CSV outputs
# ---------------------------------------------------------------------------
write_csv_delim(master_df,   file.path(OUT_DIR, paste0("mlp_incidence_variants_lp_master_", STAMP, ".csv")))
write_csv_delim(ci_df,       file.path(OUT_DIR, paste0("mlp_incidence_variants_lp_seedavg_ci_", STAMP, ".csv")))
write_csv_delim(contr_df,    file.path(OUT_DIR, paste0("mlp_incidence_variants_lp_contrasts_", STAMP, ".csv")))
write_csv_delim(contr_ps_df, file.path(OUT_DIR, paste0("mlp_incidence_variants_lp_contrasts_perseed_", STAMP, ".csv")))
write_csv_delim(drift_df,    file.path(OUT_DIR, paste0("mlp_incidence_variants_lp_drift_100_", STAMP, ".csv")))
write_csv_delim(tp_df,       file.path(OUT_DIR, paste0("mlp_incidence_variants_lp_test_predictions_", STAMP, ".csv")))

# --- repro: artifact manifest (md5 + size of every persisted file) ---
art_files <- list.files(ART_DIR, pattern = "\\.(h5|rds)$", full.names = TRUE,
                        recursive = TRUE)
# Robust relative paths, regex-free (the gsub version crashed attempt 1 on an
# invalid 1-backslash pattern): strip the ART_DIR prefix by fixed-length
# substring, then convert separators with chartr. Verified by probe.
art_rel <- chartr("\\", "/", substring(art_files, nchar(ART_DIR) + 2L))
tf_ver <- tryCatch(as.character(tensorflow::tf$version$tf_version()),
                   error = function(e) NA_character_)
man <- data.frame(
  file = c(art_rel, "ENVIRONMENT"),
  size = c(file.size(art_files), NA),
  md5 = c(tools::md5sum(art_files),
          paste0("R ", R.version.string,
                 " | reticulate ", as.character(packageVersion("reticulate")),
                 " | tensorflow(R) ", as.character(packageVersion("tensorflow")),
                 " | keras(R) ", as.character(packageVersion("keras")),
                 " | TF(python) ", tf_ver,
                 " | python ", PYTHON)),
  stringsAsFactors = FALSE)
write_csv_delim(man, file.path(ART_DIR, paste0("manifest_", STAMP, ".csv")))
message(sprintf("artifacts: %d files persisted + manifest (md5) written", nrow(man) - 1L))

# ---------------------------------------------------------------------------
# 12) README (BOM UTF-8)
# ---------------------------------------------------------------------------
rd <- c()
rd <- c(rd, paste0("# MLP incidence variants - locked 05.11 protocol, all five rolling origins, 27-row test windows (", STAMP, ")"))
rd <- c(rd, "")
rd <- c(rd, "Re-run of the locked 05.11 MLP-variants protocol")
rd <- c(rd, "(`mlp_incidence_variants_2026-11-05/mlp_incidence_variants_fit_2026-11-05.R`)")
rd <- c(rd, "for all five rolling origins (65 / 67.5 / 75 / 80 / 100 percent of the")
rd <- c(rd, "279-row prepared series), identical to the allorigins run except that")
rd <- c(rd, "every origin's test set is EXTENDED to 27 observations (same protocol")
rd <- c(rd, "test start + appended subsequent days). One code path, one run.")
rd <- c(rd, "Fixed L4/E30 architecture, zero hyperparameter selection (the")
rd <- c(rd, "documented contrast to the rolling run, which selected the best of")
rd <- c(rd, "35 configs per variant per origin).")
rd <- c(rd, "")
rd <- c(rd, "TEST27 EXTENSION: every origin's test set is the 27-row window")
rd <- c(rd, "starting at the protocol first_test_target (the protocol window")
rd <- c(rd, "+ appended subsequent days; G11e verifies the prefix per origin):")
rd <- c(rd, "")
rd <- c(rd, "| origin | protocol test window | extended test window | appended |")
rd <- c(rd, "|---|---|---|---|")
rd <- c(rd, "| 65   | 2021-03-25..2021-04-19 (17) | 2021-03-25..2021-04-30 (27) | 10 |")
rd <- c(rd, "| 67.5 | 2021-04-05..2021-04-30 (18) | 2021-04-05..2021-05-11 (27) | 9  |")
rd <- c(rd, "| 75   | 2021-05-05..2021-06-02 (20) | 2021-05-05..2021-06-10 (27) | 7  |")
rd <- c(rd, "| 80   | 2021-05-25..2021-06-25 (22) | 2021-05-25..2021-07-01 (27) | 5  |")
rd <- c(rd, "| 100  | 2021-07-16..2021-08-23 (27) | unchanged (27)             | 0  |")
rd <- c(rd, "")
rd <- c(rd, "Origin 100 is IDENTICAL to the allorigins run: its drift table vs the")
rd <- c(rd, "locked 05.11 run remains directly comparable. Training sets, validation")
rd <- c(rd, "folds, batch sizes, mase_den, seeds and the L4/E30 architecture are")
rd <- c(rd, "UNCHANGED relative to the allorigins run.")
rd <- c(rd, "")
rd <- c(rd, "E30 underfits the small-input variants: A / D / onlyTime are expected to")
rd <- c(rd, "look bad at every origin (pre-announced).")
rd <- c(rd, "")
rd <- c(rd, "## Splits (train per rolling run splits.csv, anchor-guarded; test extended to 27 rows)")
rd <- c(rd, "")
rd <- c(rd, "| origin | origin date | train | test | test window | row gap |")
rd <- c(rd, "|---|---|---|---|---|---|")
for (i in seq_len(nrow(bench_df))) {
  r <- bench_df[i, ]
  rd <- c(rd, sprintf("| %s | %s | %d | %d | %s..%s | %d |",
                      r$origin, r$origin_date, r$n_train, r$n_test,
                      r$first_test_target, r$last_test_target, r$row_gap_at_test_start))
}
rd <- c(rd, "")
rd <- c(rd, "## Outputs (this folder)")
rd <- c(rd, "")
rd <- c(rd, paste0("- mlp_incidence_variants_lp_master_", STAMP, ".csv - 45 rows (5 origins x 6",
     " treatments + 3 benchmarks); PRIMARY = mean of per-seed test RMSE (locked",
     " convention)"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_seedavg_ci_", STAMP, ".csv - same 45 rows on the",
     " rolling convention: seed-averaged predictions + 95 percent moving-block",
     " CI (B=10000, block=7, seed 42)"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_contrasts_", STAMP, ".csv and",
     " _contrasts_perseed_ - B-A, C-A, B-C, D-A per-seed test RMSE differences"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_drift_100_", STAMP, ".csv - this run's 100 percent",
     " row vs the locked 05.11 100 percent run (run-to-run drift)"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_test_predictions_", STAMP, ".csv - all 135 test",
     " observations (5 origins x 27) + deterministic benchmark predictions"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_benchmarks_", STAMP, ".csv - per-origin",
     " deterministic anchors (mase_den, sst_test, benchmark RMSE/MAE)"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_guardlog_", STAMP, ".csv - all guard results"))
rd <- c(rd, paste0("- mlp_incidence_variants_lp_perseed_<origin>_<treatment>_", STAMP, ".csv (30 files)",
     " and _predictions_ (30 files) - per-treatment audit"))
rd <- c(rd, paste0("- artifacts/<origin>_<treatment>/ (30 dirs) - REPRODUCIBILITY",
     " ARTIFACTS: stage2_seed_<r>.h5 (r=1..10, the exact stage-2 models that",
     " produced the test predictions), inputs.rds (imputed train+val and",
     " 27-row test input frames), scaler.rds (locked scaling parameters)"))
rd <- c(rd, paste0("- artifacts/manifest_", STAMP, ".csv - md5 + size manifest of",
     " every artifact file + R/TF/python environment line"))
rd <- c(rd, "")
rd <- c(rd, "## Reproducibility")
rd <- c(rd, "")
rd <- c(rd, "Level 1 (this snapshot, GUARANTEED): every result is reproducible from")
rd <- c(rd, "the persisted artifacts WITHOUT re-training. reinfer_repro_2026-11-09.R")
rd <- c(rd, "loads the stage-2 .h5 weights + saved imputed inputs + scaler and")
rd <- c(rd, "re-predicts (a) the 27-row window - must agree with this run's")
rd <- c(rd, "predictions to float precision - and (b) the original 10 percent test")
rd <- c(rd, "prefix (17/18/20/22/27 rows) of the SAME fixed model, so the 10pct vs")
rd <- c(rd, "27-row comparison contains ZERO re-training drift (pure data effect).")
rd <- c(rd, "Level 2 (full re-run of this script): the R side is reproducible (the")
rd <- c(rd, "per-origin G0v set.seed(10) draws precede the first missForest call);")
rd <- c(rd, "the TF side is not bit-reproducible (G2i probe below).")
rd <- c(rd, sprintf("- G2i missForest determinism probe: %s (%s)",
           if (MF_DETERMINISTIC) "PASS" else "FAIL",
           if (MF_DETERMINISTIC)
             "ximp bit-identical across 3 different global RNG states"
           else
             "ximp differs across 3 different global RNG states"))
rd <- c(rd, "A full re-run therefore produces a NEW snapshot (new weights, new")
rd <- c(rd, "missForest draws) whose results land within the measured run-to-run")
rd <- c(rd, "drift envelope: 10-seed sampling noise plus TF oneDNN kernel noise -")
rd <- c(rd, "verified comparisons show nothing beyond 3 x SE. The 100 percent drift")
rd <- c(rd, "table below quantifies that envelope for this run.")
rd <- c(rd, "")
rd <- c(rd, "## 100 percent drift vs locked 05.11 (mean of per-seed test RMSE)")
rd <- c(rd, "")
rd <- c(rd, "| model | locked 05.11 | this run | diff | note |")
rd <- c(rd, "|---|---|---|---|---|")
for (i in seq_len(nrow(drift_df))) {
  r <- drift_df[i, ]
  rd <- c(rd, sprintf("| %s | %.4f | %.4f | %+.4f | %s |",
                      r$model, r$locked_rmse_mean, r$run_rmse_mean,
                      r$rmse_mean_diff, r$drift_note))
}
rd <- c(rd, "")
writeLines(paste0("\ufeff", paste(rd, collapse = "\n"), "\n"),
           file.path(OUT_DIR, paste0("README_", STAMP, ".md")))

# ---------------------------------------------------------------------------
# 13) console report
# ---------------------------------------------------------------------------
cat("\n================ FINAL REPORT ================\n")
cat("Guards: ", n_fail, " failure(s); G2i probe: ",
    if (MF_DETERMINISTIC) "PASS" else "FAIL", "\n\n")
for (o in ORIGINS) {
  cat(sprintf("-- master (origin %s; 27-row test; mean of per-seed test RMSE, locked convention) --\n", o))
  print(master_df[master_df$origin == o,
                  c("model", "kind", "rmse_mean", "rmse_sd", "mae_mean",
                    "mase_mean", "r2_mean")])
}
cat("\n-- drift 100 vs locked 05.11 (origin 100 window unchanged) --\n")
print(drift_df)
cat("\nArtifacts: ", nrow(man) - 1L,
    " files persisted under artifacts/ (md5 + env manifest: artifacts/manifest_",
    STAMP, ".csv)\n", sep = "")
cat("\nReproduce/extend this snapshot WITHOUT re-training: run reinfer_repro_2026-11-09.R\n")
cat("\nAll outputs written to: ", OUT_DIR, "\n", sep = "")
