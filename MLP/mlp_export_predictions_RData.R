# Export the 18 revised manuscript prediction objects from saved inference CSVs.
# The original modeling data is required only for the irregular date index.
D <- Sys.getenv('MLP_RUN_DIR','MLP/results/refit')
O <- Sys.getenv('MLP_PRED_DIR','MLP/results/Predicted_values_export')
S <- Sys.getenv('MLP_LP_STAMP','refit')
rd <- function(prefix, subdir='') read.csv(file.path(D,subdir,paste0(prefix,S,'.csv')),sep=';')
tr <- rd('reinfer_train_stage2_predictions_','reinfer'); te <- rd('reinfer_predictions_','reinfer'); b <- rd('mlp_incidence_variants_lp_benchmarks_')
e <- new.env(); load(Sys.getenv('MLP_DATA_FILE'),envir=e); x <- e$df_ts_inc
x$time_day <- as.numeric(x$time_day); x <- x[x$time_day!=168,]; stopifnot(nrow(x)==279)
dates <- as.Date('2020-01-01')+x$time_day+7
np <- c('65'=17,'67.5'=18,'75'=20,'80'=22,'100'=27)
folders <- setNames(c('65percentData','675percentData','threefourthData','80percentData','fullData'),names(np))
stems <- c(missForest_refit='MLP_MuSPAD_time_no_inc_seeds',onlyTime_refit='MLP_time_only_seeds',A_inc_today='MLP_incidence_only_seeds',C_inc_today_muspad_noTime='MLP_MuSPAD_incidence_no_time_seeds')
for(o in names(np)) for(m in names(stems)) {
 if(o=='100' && m %in% c('missForest_refit','onlyTime_refit')) next
 q <- b[b$origin==o,]; ti <- which(dates<=as.Date(q$origin_date)); ei <- head(which(dates>=as.Date(q$first_test_target)),np[[o]])
 stopifnot(length(ti)==q$n_train,length(ei)==np[[o]])
 a <- tr[tr$origin==o & tr$treatment==m,]; z <- te[te$olab==o & te$tl==m & te$i<=np[[o]],]
 part <- function(v,ix,label) {
  stopifnot(nrow(v)==10*length(ix),!anyDuplicated(v[c('seed','i')]),all(v$i %in% seq_along(ix)),all(v$seed %in% 1:10),max(abs(v$real-x[ix[v$i],1]))<1e-10)
  v <- v[order(v$i,v$seed),]
  data.frame(time=rep(dates[ix[v$i]],each=2L),real_vs_pred=rep(c('Real','Predicted'),nrow(v)),Incidence=as.vector(rbind(v$real,v$pred)),set=label,seed=rep(v$seed,each=2L))
 }
 df_graph <- rbind(part(a,ti,'Training'),part(z,ei,'Test'))
 folder <- file.path(O,folders[[o]]); dir.create(folder,recursive=TRUE,showWarnings=FALSE)
 f <- file.path(folder,paste0(stems[[m]],'.RData')); if(file.exists(f)) stop('Refusing to overwrite: ',f)
 save(df_graph,file=f)
}
