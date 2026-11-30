# Reproduce MLP performance from the published prediction objects (base R).
script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE))
stopifnot(length(script_file)==1L)
ROOT <- dirname(normalizePath(script_file, mustWork=TRUE))
D <- Sys.getenv("MLP_PRED_DIR", file.path(dirname(ROOT), "Compare_models", "Graphics", "Predicted_values"))
O <- Sys.getenv("MLP_METRICS_DIR", file.path(ROOT,"results","metrics"))
folders <- c("65"="65percentData","67.5"="675percentData","75"="threefourthData","80"="80percentData","100"="fullData")
nt <- c("65"=170,"67.5"=179,"75"=200,"80"=212,"100"=251)
np <- c("65"=17,"67.5"=18,"75"=20,"80"=22,"100"=27)
files <- list(MuSPAD_time=c("MLP_MuSPAD_time_no_inc_seeds","MLP_7day_MuSPAD_seeds"), time_only=c("MLP_time_only_seeds","MLP_7day_baseline_seeds"), incidence_only="MLP_incidence_only_seeds", MuSPAD_incidence="MLP_MuSPAD_incidence_no_time_seeds")
METRIC_NAMES <- c("RMSE", "MAE", "sMAPE", "MASE", "R2")
metric <- function(real, pred, denom) {
  err <- real - pred
  m <- c(RMSE  = sqrt(mean(err^2)),
         MAE   = mean(abs(err)),
         sMAPE = mean(ifelse(abs(real) + abs(pred) > 0,
                             2 * abs(err) / (abs(real) + abs(pred)), 0)),
         R2    = if (sum((real - mean(real))^2) > 0)
                   1 - sum(err^2) / sum((real - mean(real))^2) else NA_real_,
         MASE  = mean(abs(err)) / denom)
  m[METRIC_NAMES]  # exactly METRIC_NAMES, in METRIC_NAMES order
}
block_indices <- function(n, B, b = 7L, seed = 42L) {
  if (n < 1L) stop("Empty test window")
  b <- min(as.integer(b), n)  # short LSTM-matched windows
  set.seed(seed); K <- ceiling(n / b)
  starts <- matrix(sample.int(n - b + 1L, size = B * K, replace = TRUE), nrow = B)
  idx <- matrix(0L, nrow = B, ncol = K * b)
  for (k in seq_len(K))
    idx[, (k - 1L) * b + seq_len(b)] <- starts[, k] + rep(0:(b - 1L), each = B)
  idx[, seq_len(n), drop = FALSE]
}
ci_boot <- function(real, pred, denom, idx) {
  vals <- t(vapply(seq_len(nrow(idx)), function(i)
    metric(real[idx[i, ]], pred[idx[i, ]], denom), numeric(length(METRIC_NAMES))))
  out <- t(vapply(seq_len(ncol(vals)), function(j) {
    z <- vals[, j]; z <- z[is.finite(z)]
    if (!length(z)) c(NA_real_, NA_real_) else unname(quantile(z, c(.025, .975)))
  }, numeric(2)))
  rownames(out) <- METRIC_NAMES
  colnames(out) <- c("lower", "upper")
  out
}

read_frame <- function(path) {
 e <- new.env(parent=baseenv()); obj <- load(path,envir=e)
 frames <- Filter(is.data.frame,mget(obj,envir=e))
 if(length(frames)!=1L) stop("Expected one data frame: ",path)
 x <- frames[[1L]]
 stopifnot(all(c("time","Incidence","real_vs_pred","set","seed") %in% names(x)))
 x$time <- as.Date(x$time); x$Incidence <- as.numeric(x$Incidence)
 x$seed <- as.integer(as.character(x$seed)); x$set <- tolower(trimws(as.character(x$set)))
 x$set[x$set=="train"] <- "training"; x$set[x$set=="testing"] <- "test"
 x$real_vs_pred <- tolower(trimws(as.character(x$real_vs_pred)))
 stopifnot(!anyNA(x$time),all(is.finite(x$Incidence)),setequal(x$seed,1:10),all(x$set %in% c("training","test")),all(x$real_vs_pred %in% c("real","predicted")),!anyDuplicated(x[c("time","seed","set","real_vs_pred")]))
 x
}
mat <- function(x,split,n) {
 x <- x[x$set==split,]; dates <- sort(unique(x$time)); stopifnot(length(dates)==n,nrow(x)==20*n)
 get <- function(kind) {
 z <- x[x$real_vs_pred==kind,]; z <- z[order(z$seed,z$time),]
 stopifnot(nrow(z)==10*n,all(z$seed==rep(1:10,each=n)),all(z$time==rep(dates,10)))
 matrix(z$Incidence,nrow=n)
 }
 y <- get("real"); stopifnot(all(y==y[,1])); list(y=y[,1],p=get("predicted"),dates=dates)
}
rows <- list()
for(o in names(folders)) {
 baseline <- NULL
 for(m in names(files)) {
 stem <- files[[m]]
 if(length(stem)==2L) stem <- stem[if(o=="100") 2L else 1L]
 candidates <- file.path(D,folders[[o]],paste0(stem,".RData")); path <- candidates[file.exists(candidates)]
 if(length(path)!=1L) stop("Expected exactly one prediction file for ",o," / ",m,": ",paste(candidates,collapse=", "))
 x <- read_frame(path); A <- mat(x,"training",nt[[o]]); Z <- mat(x,"test",np[[o]])
 stopifnot(max(A$dates)<min(Z$dates))
 obs <- list(A$dates,A$y,Z$dates,Z$y)
 if(is.null(baseline)) baseline <- obs else stopifnot(isTRUE(all.equal(obs,baseline,tolerance=1e-10)))
 den <- mean(abs(diff(A$y))); stopifnot(is.finite(den),den>0)
 tm <- apply(A$p,2,function(p) metric(A$y,p,den)); em <- apply(Z$p,2,function(p) metric(Z$y,p,den))
 avg <- metric(Z$y,rowMeans(Z$p),den); ci <- ci_boot(Z$y,rowMeans(Z$p),den,block_indices(np[[o]],10000L))
 rows[[length(rows)+1L]] <- data.frame(origin=o,model=m,metric=METRIC_NAMES,n_train=nt[[o]],n_test=np[[o]],train_mean=rowMeans(tm),train_sd=apply(tm,1,sd),test_seed_mean=rowMeans(em),test_seed_sd=apply(em,1,sd),test_seedavg=avg,ci95lo=ci[,1],ci95hi=ci[,2],row.names=NULL)
 message("Validated: ",path)
 }
}
result <- do.call(rbind,rows); stopifnot(nrow(result)==100L)
dir.create(O,recursive=TRUE,showWarnings=FALSE)
write.csv(result,file.path(O,"MLP_rolling_origins_metrics.csv"),row.names=FALSE)
message("Wrote 100 metric rows for 20 model-origin combinations.")
