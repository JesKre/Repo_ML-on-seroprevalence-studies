# MuSPAD LASSO rolling-origin evaluation, four LSTM/VAR-matched origins plus original 100% training reference; test start dates matched to original LSTM prediction files; test size = ceiling(10% of LASSO training observations).
# Uses validated RKI incidence reconstruction; standard glmnet for five fitted models.
# Run in RStudio: source("lasso_rolling_origins_revision.R")
# Dependencies: glmnet, missForest, tidyr, dplyr (tidyverse).
# Does not overwrite the original LASSO results.
suppressPackageStartupMessages({library(glmnet); library(missForest); library(tidyverse)})
BASE <- "S:/PROJACTIVE/MUSPAD-LABORERGEBNISSE/LOKI_ML"
DATA_FILE <- Sys.getenv("LASSO_DATA_FILE", file.path(BASE,"Datasets","Time_series_data_incidence_1W_binary_classnumber_var_subset_missing_zero_2025-02-14.RData"))
CITY_CSV <- Sys.getenv("LASSO_CITY_CSV",file.path(BASE,"Datasets","Time_series_data_all_cities_levelcount_varsubset_basic_binary_classnumber_2024-12-06.csv"))
RKI_CSV <- Sys.getenv("LASSO_RKI_CSV",file.path(BASE,"Datasets","COVID-19-Faelle_7-Tage-Inzidenz_Landkreise.csv"))
OUT_DIR <- Sys.getenv("LASSO_ROLL_OUT",file.path(BASE,"muspad-ml-loki-sp2.1","LASSO","rolling_origin_results_LSTM_start_10pct_fullmetrics_ci_5models"))
for (f in c(DATA_FILE,CITY_CSV,RKI_CSV)) if (!file.exists(f)) stop("Required input file missing: ",f)
dir.create(OUT_DIR,recursive=TRUE,showWarnings=FALSE)
SEED <- 42L
B <- as.integer(Sys.getenv("LASSO_BOOTSTRAP_B","10000"))
if (is.na(B) || B < 100L) stop("LASSO_BOOTSTRAP_B must be >= 100")
BLOCK <- 7L
# Match the original LSTM test START dates, then use 10% of LASSO training observations.
LSTM_SPLITS <- Sys.getenv('LASSO_LSTM_SPLITS', file.path(BASE,
 'muspad-ml-loki-sp2.1','Compare_models','Graphics','Predicted_values',
 'LSTM_original_origin_dates.csv'))
if (!file.exists(LSTM_SPLITS)) stop('First run inspect_LSTM_origins_and_match_LASSO.R; missing ',LSTM_SPLITS)
lstm_splits <- read.csv(LSTM_SPLITS, stringsAsFactors=FALSE)
if (!identical(as.character(lstm_splits$origin_label),c('65','67.5','75','80'))) stop('Unexpected LSTM origin labels/order')
origins <- as.Date(lstm_splits$train_last)
origin_labels <- c("65","67.5","75","80","100")
check <- function(id,ok,detail="") {
 if (!isTRUE(ok)) stop("[FAIL] ",id," ",detail)
 cat("[PASS] ",id," ",detail,"\n",sep="")
}
env <- new.env()
load(DATA_FILE,envir=env)
if (!exists("df_ts_inc",envir=env,inherits=FALSE)) stop("Missing df_ts_inc in RData")
d0 <- env[["df_ts_inc"]]
d0[["time_day"]] <- as.numeric(as.character(d0[["time_day"]]))
stopifnot(identical(names(d0)[1],"Inzidenz"))
check("G0",nrow(d0)==280L && ncol(d0)==123L,"Original data shape 280 x 123")
y_raw280 <- as.numeric(d0[[1]])
p168 <- which(d0[["time_day"]]==168)
check("G0b",length(p168)==1L,"Exactly one excluded time_day 168")
d <- d0[-p168,,drop=FALSE]
y_raw <- y_raw280[-p168]
if (any(!is.finite(y_raw) | y_raw<=0)) stop("Target incidence not positive/finite")
d[[1]] <- log(y_raw)
# 2) Recover the standort (city mix) of each row from the city panel csv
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
tbl <- table(standort280)
check("G1b", all(standort280 %in% KNOWN),
      sprintf("standort labels valid; counts: %s",
              paste(sprintf("%s=%d", names(tbl), tbl), collapse = ", ")))

# ---------------------------------------------------------------------------
# 3) Build the daily RKI grid for the 8 source districts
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
# 4) Incident features + guard G1 (city-mix reconstruction of Inzidenz)
# ---------------------------------------------------------------------------
message("== 4) incident features + G1 reconstruction guard ==")
off280 <- d0[["time_day"]]
r0_280 <- numeric(280L); r1_280 <- numeric(280L); r2_280 <- numeric(280L)
rec    <- numeric(280L)
# Grid mapping (see header): saved Inzidenz at origin D_i = m[b0] with
# b0 = position of Fit_to_date = D_i (= RKI value published at D_i + 7,
# the target). Value published at D_i (window D_i-6..D_i) = m[b0 - 7];
# published at D_i-7 / D_i-14 = m[b0 - 14] / m[b0 - 21].
for (u in unique(standort280)) {
  i   <- which(standort280 == u)
  m   <- mix_series[[u]]
  b0  <- match(as.Date("2020-01-01") + off280[i], wide$Fit_to_date)
  stopifnot(!anyNA(b0), min(b0) >= 21L)
  rec[i]    <- m[b0]
  r0_280[i] <- m[b0 - 7L]
  r1_280[i] <- m[b0 - 14L]
  r2_280[i] <- m[b0 - 21L]
}
mdiff <- max(abs(rec - y_raw280))
check("G1e", mdiff < 1e-8,
      sprintf("city-mix reproduces the saved Inzidenz for all 280 rows (max abs diff %.3e)", mdiff))

r0 <- r0_280[-p168]; r1 <- r1_280[-p168]; r2 <- r2_280[-p168]
check("G1f", !anyNA(c(r0, r1, r2)) && all(r0 >= 0) && all(r1 >= 0) && all(r2 >= 0),
      "incident features complete for the 279 prepared rows")


# Original predictor block: time_day + 121 MuSPAD predictors.
locked_feat <- d[, -1, drop=FALSE]
FEATS <- list(
 incidence_today = data.frame(inc_today=r0),
 time_only = data.frame(time_day=d$time_day),
 MuSPAD = locked_feat,
 MuSPAD_incidence_no_time = cbind(data.frame(inc_today=r0),locked_feat[,setdiff(names(locked_feat),"time_day"),drop=FALSE]),
 MuSPAD_no_time_no_incidence = locked_feat[,setdiff(names(locked_feat),"time_day"),drop=FALSE]
)
# Fixed model-specific seed offsets preserve the original full-run seed assignments.
MODEL_SEED_OFFSET <- c(incidence_today=1L, time_only=3L, MuSPAD=4L,
                       MuSPAD_incidence_no_time=6L, MuSPAD_no_time_no_incidence=7L)
# All five fitted models are evaluated by default.
requested <- Sys.getenv("LASSO_MODELS","")
if (nzchar(requested)) {
 selected <- trimws(strsplit(requested,",",fixed=TRUE)[[1]])
 if (!all(selected %in% names(FEATS))) stop("Unknown model: ",paste(setdiff(selected,names(FEATS)),collapse=","))
 FEATS <- FEATS[selected]
}
# No test-set imputation: missForest is trained ONLY on training rows; remaining
# test NAs are filled with training-derived medians (or training modes).
# This is an intentional leakage-safe change from the locked script, which
# separately ran missForest on the test set.
prep_features <- function(train,test,seed) {
 a <- as.data.frame(train); b <- as.data.frame(test)
 for (nm in names(a)) {
   if (is.factor(a[[nm]]) || is.character(a[[nm]])) {
     lv <- unique(as.character(a[[nm]][!is.na(a[[nm]])]))
     a[[nm]] <- factor(as.character(a[[nm]]),levels=lv)
     b[[nm]] <- factor(as.character(b[[nm]]),levels=lv)
   } else {
     a[[nm]] <- as.numeric(a[[nm]])
     b[[nm]] <- as.numeric(b[[nm]])
   }
   if (all(is.na(a[[nm]]))) stop("Entire training feature missing: ",nm)
 }
 set.seed(seed)
 if (anyNA(a)) {
   if (ncol(a)>1L) a <- missForest::missForest(a,verbose=FALSE)$ximp
   else {
     nm <- names(a)[1]
     if (is.factor(a[[nm]])) {
       mode <- names(sort(table(a[[nm]]),decreasing=TRUE))[1]
       a[[nm]][is.na(a[[nm]])] <- mode
     } else a[[nm]][is.na(a[[nm]])] <- median(a[[nm]],na.rm=TRUE)
   }
 }
 for (nm in names(a)) {
   if (is.factor(a[[nm]])) {
     mode <- names(sort(table(a[[nm]]),decreasing=TRUE))[1]
     b[[nm]] <- as.character(b[[nm]])
     b[[nm]][is.na(b[[nm]]) | !(b[[nm]] %in% levels(a[[nm]]))] <- mode
     b[[nm]] <- factor(b[[nm]],levels=levels(a[[nm]]))
   } else {
     b[[nm]][is.na(b[[nm]])] <- median(a[[nm]],na.rm=TRUE)
   }
 }
 # Consistent one-hot representation; train-only factor levels.
 if (any(vapply(a,is.factor,logical(1)))) {
   mm <- model.matrix(~ . - 1,data=rbind(a,b))
   xtr <- mm[seq_len(nrow(a)),,drop=FALSE]
   xte <- mm[nrow(a)+seq_len(nrow(b)),,drop=FALSE]
 } else {
   xtr <- as.matrix(a); xte <- as.matrix(b)
 }
 center <- colMeans(xtr)
 sc <- apply(xtr,2,sd)
 sc[!is.finite(sc) | sc==0] <- 1
 xtr <- sweep(sweep(xtr,2,center,"-"),2,sc,"/")
 xte <- sweep(sweep(xte,2,center,"-"),2,sc,"/")
 if (any(!is.finite(xtr)) || any(!is.finite(xte))) stop("Nonfinite predictors after preprocessing")
 list(train=xtr,test=xte)
}
# All metrics are calculated on the original (non-log) incidence scale.
# MAPE/sMAPE are returned as fractions, not percentages, consistent with the
# existing project tables. RMSLE uses log1p, as in Metrics::rmsle.
METRIC_NAMES <- c("MSE","RMSE","MAE","MAPE","sMAPE","RMSLE","R2","MASE")
metric <- function(real,pred,denom) {
 err <- real-pred
 mse <- mean(err^2)
 c(MSE=mse, RMSE=sqrt(mse), MAE=mean(abs(err)),
   MAPE=if (all(real != 0)) mean(abs(err)/abs(real)) else NA_real_,
   sMAPE=mean(ifelse(abs(real)+abs(pred)>0,
                    2*abs(err)/(abs(real)+abs(pred)),0)),
   RMSLE=if (all(real>=0) && all(pred>=0))
           sqrt(mean((log1p(real)-log1p(pred))^2)) else NA_real_,
   R2=if (sum((real-mean(real))^2)>0)
         1-sum(err^2)/sum((real-mean(real))^2) else NA_real_,
   MASE=mean(abs(err))/denom)
}
block_indices <- function(n,B,b=7L,seed=42L) {
 if (n < 1L) stop("Empty test window")
 b <- min(as.integer(b), n)  # short LSTM-matched windows
 set.seed(seed); K <- ceiling(n/b)
 starts <- matrix(sample.int(n-b+1L,size=B*K,replace=TRUE),nrow=B)
 idx <- matrix(0L,nrow=B,ncol=K*b)
 for (k in seq_len(K)) idx[,(k-1L)*b+seq_len(b)] <- starts[,k]+rep(0:(b-1L),each=B)
 idx[,seq_len(n),drop=FALSE]
}
iid_indices <- function(n,B,seed=42L) {
 set.seed(seed)
 matrix(sample.int(n,size=B*n,replace=TRUE),nrow=B,ncol=n)
}
ci_boot <- function(real,pred,denom,idx) {
 vals <- t(vapply(seq_len(nrow(idx)),function(i)
   metric(real[idx[i,]],pred[idx[i,]],denom),numeric(length(METRIC_NAMES))))
 out <- t(vapply(seq_len(ncol(vals)),function(j) {
   z <- vals[,j]; z <- z[is.finite(z)]
   if (!length(z)) c(NA_real_,NA_real_) else unname(quantile(z,c(.025,.975)))
 },numeric(2)))
 rownames(out) <- METRIC_NAMES
 colnames(out) <- c("lower","upper")
 out
}
make_result <- function(origin_label,origin,model,set,real,pred,denom,
                        n_train,n_test,idx_block=NULL,idx_iid=NULL) {
 m <- metric(real,pred,denom)
 if (set == "test") {
   mb <- ci_boot(real,pred,denom,idx_block)
   iid <- ci_boot(real,pred,denom,idx_iid)
 } else {
   mb <- iid <- matrix(NA_real_,nrow=length(m),ncol=2L)
 }
 data.frame(origin_label=origin_label,origin=format(origin),model=model,
   set=set,metric=names(m),value=unname(m),
   ci_mb_lo=mb[,1],ci_mb_hi=mb[,2],
   ci_iid_lo=iid[,1],ci_iid_hi=iid[,2],
   n_train=n_train,n_test=n_test)
}

# Standard glmnet for ALL models. glmnet >= 5 requires >=2 input columns.
# For one-feature models, add a duplicate placeholder column and exclude it
# explicitly from both CV and final fitting. The placeholder is NEVER fitted.
fit_glmnet_standard <- function(x_train,x_test,y_train,seed) {
  stopifnot(nrow(x_train)==length(y_train),ncol(x_train)==ncol(x_test))
  excluded <- NULL
  if (ncol(x_train)==1L) {
    x_train <- cbind(x_train,placeholder_excluded=x_train[,1])
    x_test <- cbind(x_test,placeholder_excluded=x_test[,1])
    excluded <- 2L
  }
  args <- list(x=x_train,y=y_train,alpha=1,
               lambda=10^seq(2,-2,by=-.1),nfolds=10)
  if (!is.null(excluded)) args$exclude <- excluded
  set.seed(seed)
  cv <- do.call(glmnet::cv.glmnet,args)
  lam <- cv$lambda.min
  fitargs <- list(x=x_train,y=y_train,alpha=1,lambda=lam)
  if (!is.null(excluded)) fitargs$exclude <- excluded
  fit <- do.call(glmnet::glmnet,fitargs)
  list(pred=as.numeric(exp(predict(fit,newx=x_test,s=lam))),
       pred_train=as.numeric(exp(predict(fit,newx=x_train,s=lam))),
       lambda=lam,nz=sum(as.matrix(coef(fit))[-1,1]!=0))
}

results <- list(); preds <- list(); splits <- list(); lambda_rows <- list()
target_dates <- as.Date("2020-01-01") + d$time_day + 7L
feature_dates <- as.Date("2020-01-01") + d$time_day
# The 100% reference is the ORIGINAL full training split (251 rows),
# not training on test outcomes. It preserves 27 untouched test rows.
check("G100",length(target_dates)>=278L &&
      max(target_dates[1:251]) < min(target_dates[252:278]),
      "Original 251/27 full-training reference split is chronological")
origins <- c(origins,max(target_dates[1:251]))
for (oi in seq_along(origins)) {
 origin <- origins[oi]
 if (origin_labels[oi]=="100") {
   tr <- 1:251
   te <- 252:278
 } else {
   tr <- which(target_dates<=origin)
   lstm_start <- as.Date(lstm_splits$test_first[oi])
   if (is.na(lstm_start)) stop("Missing LSTM test start for ", origin_labels[oi])
   if (lstm_start <= origin) stop("LSTM test start must follow training cutoff for ",origin_labels[oi])
   n_target <- as.integer(ceiling(length(tr) * 0.10))
   eligible <- which(target_dates >= lstm_start & target_dates > origin)
   if (length(eligible) < n_target) stop("Not enough observations from LSTM test start at ",origin_labels[oi],
       "%: need ",n_target,", available ",length(eligible))
   te <- head(eligible, n_target)
   if (target_dates[te[1]] != lstm_start) warning("LSTM first test date ",format(lstm_start),
       " is missing in LASSO at ",origin_labels[oi],"%; using first available ",format(target_dates[te[1]]))
   stopifnot(length(te) == n_target)
   cat("  LSTM test start: ",format(lstm_start),"; LASSO first available: ",
       format(target_dates[te[1]]),"; target n_test: ",n_target,"\n",sep="")
 }
 if (length(te)==0L) stop("No test observations at origin ",origin)
 if (length(tr)<10L || any(target_dates[tr]>origin) || any(target_dates[te]<=origin)) stop("Split invalid")
 denom <- mean(abs(diff(y_raw[tr])))
 if (!is.finite(denom) || denom<=0) stop("Invalid MASE denominator")
 cat("\nOrigin ",origin_labels[oi],"% ",format(origin)," training=",length(tr)," test=",length(te),"\n",sep="")
 splits[[oi]] <- data.frame(origin_label=origin_labels[oi],origin=format(origin),n_train=length(tr),n_test=length(te),
   first_test_target=format(min(target_dates[te])),last_test_target=format(max(target_dates[te])))
 cat("  Bootstrap block length: ", min(BLOCK,length(te)), " observations\n", sep="")
 idx <- block_indices(length(te),B,BLOCK,42L)
 idx_iid <- iid_indices(length(te),B,42L)
 for (mi in seq_along(FEATS)) {
   nm <- names(FEATS)[mi]; f <- FEATS[[mi]]
   run_seed <- SEED+oi*100L+unname(MODEL_SEED_OFFSET[nm])
   yy <- log(y_raw[tr])
   xx <- prep_features(f[tr,,drop=FALSE],f[te,,drop=FALSE],run_seed)
   fitted <- fit_glmnet_standard(xx$train,xx$test,yy,run_seed)
   pp <- fitted$pred; lam <- fitted$lambda; nz <- fitted$nz
   if (any(!is.finite(pp) | pp<=0)) stop("Bad prediction at ",origin," ",nm)
   m <- metric(y_raw[te],pp,denom)
   results[[length(results)+1L]] <- make_result(origin_labels[oi],origin,nm,
      "train",y_raw[tr],fitted$pred_train,denom,length(tr),length(te))
   results[[length(results)+1L]] <- make_result(origin_labels[oi],origin,nm,
      "test",y_raw[te],pp,denom,length(tr),length(te),idx,idx_iid)
   preds[[length(preds)+1L]] <- data.frame(origin_label=origin_labels[oi],origin=format(origin),model=nm,
      set="train",row_id=tr,feature_date=format(feature_dates[tr]),target_date=format(target_dates[tr]),
      real=y_raw[tr],predicted=fitted$pred_train)
   preds[[length(preds)+1L]] <- data.frame(origin_label=origin_labels[oi],origin=format(origin),model=nm,
      set="test",row_id=te,feature_date=format(feature_dates[te]),target_date=format(target_dates[te]),
      real=y_raw[te],predicted=pp)
   lambda_rows[[length(lambda_rows)+1L]] <- data.frame(origin_label=origin_labels[oi],model=nm,
      lambda_min=lam,n_nonzero=nz)
   cat("  ",nm,": RMSE=",round(m["RMSE"],3)," MAE=",round(m["MAE"],3),"\n",sep="")
 }


}
write.csv(do.call(rbind,splits),file.path(OUT_DIR,"splits.csv"),row.names=FALSE)
write.csv(do.call(rbind,preds),file.path(OUT_DIR,"predictions.csv"),row.names=FALSE)
write.csv(do.call(rbind,results),file.path(OUT_DIR,"metrics_train_test_ci.csv"),row.names=FALSE)
write.csv(do.call(rbind,lambda_rows),file.path(OUT_DIR,"selected_lambdas.csv"),row.names=FALSE)
cat("\nSaved to: ",normalizePath(OUT_DIR),"\n",sep="")

# Wide format for manuscript tables: each metric is a column, with both CIs.
metric_long <- do.call(rbind,results)
metric_wide <- tidyr::pivot_wider(metric_long,
  id_cols=c(origin_label,origin,model,set,n_train,n_test),
  names_from=metric,
  values_from=c(value,ci_mb_lo,ci_mb_hi,ci_iid_lo,ci_iid_hi),
  names_glue="{metric}_{.value}")
write.csv(metric_wide,file.path(OUT_DIR,"metrics_train_test_wide.csv"),row.names=FALSE)
cat("Training and test metrics: MSE, RMSE, MAE, MAPE, sMAPE, RMSLE, R2, MASE.\n")
cat("Test CIs: 95% percentile, moving-block (7 observations) and IID; ",B," replicates.\n",sep="")
