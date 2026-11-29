# Export FOUR LSTM-START-ALIGNED 10%-WINDOW LASSO models for the existing LSTM/VAR figures.
# Run AFTER lasso_rolling_origins_LSTM_start_10pct_fullmetrics_ci.R.
BASE <- 'S:/PROJACTIVE/MUSPAD-LABORERGEBNISSE/LOKI_ML/muspad-ml-loki-sp2.1'
RESULTS <- Sys.getenv('LASSO_ROLL_OUT', file.path(BASE,'LASSO','rolling_origin_results_LSTM_start_10pct_fullmetrics_ci'))
ROOT <- file.path(BASE,'Compare_models','Graphics','Predicted_values')
f <- file.path(RESULTS,'predictions.csv')
if (!file.exists(f)) stop('Missing LSTM-start-aligned 10% predictions: ', f)
p <- read.csv(f, stringsAsFactors=FALSE)
required <- c('origin_label','model','set','target_date','real','predicted')
if (!all(required %in% names(p))) stop('Missing columns: ',paste(setdiff(required,names(p)),collapse=', '))
models <- c(time_only='LASSO_baseline', MuSPAD='LASSO_MuSPAD',
            incidence_today='LASSO_incidence_only',
            MuSPAD_incidence_no_time='LASSO_MuSPAD_incidence_no_time')
folders <- c('65'='65percentData','67.5'='675percentData','75'='threefourthData','80'='80percentData')
for (origin in names(folders)) {
  dest <- file.path(ROOT,unname(folders[origin]))
  if (!dir.exists(dest)) stop('Missing original plot folder: ',dest)
  for (model in names(models)) {
    x <- p[as.character(p$origin_label)==origin & p$model==model,,drop=FALSE]
    if (!nrow(x)) stop('No rows for ',origin,' / ',model)
    ntr <- sum(tolower(x$set)=='train'); nte <- sum(tolower(x$set)=='test')
    if (nte != ceiling(0.10*ntr)) stop('Unexpected 10% test count for ',origin,' / ',model,': ',nte,' vs ',ceiling(0.10*ntr))
    cat('Origin ',origin,' / ',model,': training=',ntr,', test=',nte,'\n',sep='')
    dates <- as.Date(x$target_date)
    if (anyNA(dates)) stop('Invalid target dates for ',origin,' / ',model)
    if (!all(tolower(x$set) %in% c('train','test'))) stop('Unexpected Set labels')
    if (any(!is.finite(x$real)|!is.finite(x$predicted))) stop('Nonfinite predictions')
    set <- ifelse(tolower(x$set)=='test','Test','Training')
    real_vs_pred <- rbind(
      data.frame(time=dates,Incidence=x$real,real_vs_pred='Real',set=set),
      data.frame(time=dates,Incidence=x$predicted,real_vs_pred='Predicted',set=set)
    )
    real_vs_pred <- real_vs_pred[order(real_vs_pred$time,real_vs_pred$real_vs_pred),]
    dest_file <- file.path(dest,paste0(unname(models[model]),'_7day.RData'))
    # Only the four explicitly named LASSO files are replaced; LSTM/VAR files remain untouched.
    if (file.exists(dest_file)) {
      backup <- paste0(dest_file,'.before_LSTM_start_10pct.bak')
      if (!file.exists(backup) && !file.copy(dest_file,backup)) stop('Backup failed: ',dest_file)
    }
    save(real_vs_pred,file=dest_file)
    cat('Saved ',dest_file,'; test dates: ',paste(format(sort(unique(dates[set=='Test']))),collapse=', '),'\n',sep='')
  }
}
cat('Done. Now run the manuscript plotting script\n')
