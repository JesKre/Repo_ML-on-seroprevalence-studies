
# MuSPAD forecasting figures: 16 panels (4 x 4), .tif output.
# 18.8 x 20.8 cm (7.40 x 8.19 in), 300 dpi, lossless LZW.
# Read-only predictions; never overwrite existing outputs.
# Requires ggplot2, dplyr, stringr.

library(ggplot2)
library(dplyr)
library(stringr)

Sys.setlocale("LC_TIME", "C")

script_file <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value=TRUE))
stopifnot(length(script_file)==1L)
SCRIPT_DIR <- dirname(normalizePath(script_file, mustWork=TRUE))

INPUT_ROOT <- Sys.getenv("MUSPAD_PRED_DIR", file.path(SCRIPT_DIR, "Predicted_values"))

OUTPUT_ROOT <- Sys.getenv("MUSPAD_FIG_DIR", file.path(SCRIPT_DIR, "Amended_figures_16panel_TIF_v10"))

# Common y-axis settings for all figures
Y_MIN <- 0
Y_MAX <- 600
Y_BREAKS <- seq(Y_MIN, Y_MAX, by = 150)

# Figure dimensions
FIG_WIDTH_CM <- 18.8
FIG_HEIGHT_CM <- 20.8

# Names are facet labels.
# File patterns identify the original RData files.
model_patterns <- c(
  "LASSO MuSPAD" = "^(LASSO_MuSPAD_7day|LASSO_7day_MuSPAD)$",
  "LASSO time" = "^(LASSO_baseline_7day|LASSO_7day_baseline)$",
  "LASSO MuSPAD incidence" = "^LASSO_MuSPAD_incidence_no_time_7day",
  "LASSO incidence" = "^LASSO_incidence_only_7day",
  "MLP MuSPAD time" = "^(MLP_7day_MuSPAD_seeds|MLP_MuSPAD_time_no_inc_seeds)$",
  "MLP time" = "^(MLP_7day_baseline_seeds|MLP_time_only_seeds)$",
  "MLP MuSPAD incidence" = "^MLP_MuSPAD_incidence_no_time_seeds",
  "MLP incidence" = "^MLP_incidence_only_seeds",
  "LSTM MuSPAD" = "^LSTM_7day_MuSPAD_seeds",
  "LSTM baseline" = "^LSTM_7day_baseline_seeds",
  "VAR MuSPAD p=7" = "^VAR.*MuSPAD.*p7",
  "VAR baseline p=7" = "^VAR.*baseline.*p7",
  "VAR MuSPAD p=14" = "^VAR.*MuSPAD.*p14",
  "VAR baseline p=14" = "^VAR.*baseline.*p14",
  "VAR MuSPAD p=21" = "^VAR.*MuSPAD.*p21",
  "VAR baseline p=21" = "^VAR.*baseline.*p21"
)

origins <- c(
  "fullData",
  "65percentData",
  "675percentData",
  "threefourthData",
  "80percentData"
)

# Derive order from names so changing facet labels
# cannot break matching.
model_order <- names(model_patterns)

stopifnot(
  length(model_order) == 16L,
  !anyDuplicated(model_order)
)


# ============================================================
# Identify models from filenames
# ============================================================

identify_model <- function(filename) {
  
  stem <- tools::file_path_sans_ext(basename(filename))
  
  matches <- names(model_patterns)[
    vapply(model_patterns, function(pattern) {
      grepl(pattern, stem, ignore.case = TRUE)
    }, logical(1))
  ]
  
  if (!length(matches)) {
    return(NA_character_)
  }
  
  matches[which.max(nchar(unname(model_patterns[matches])))]
}


# ============================================================
# Read original predictions
# ============================================================

read_predictions <- function(folder, requested_models) {
  
  files <- list.files(
    folder,
    pattern = "\\.[Rr][Dd]ata$",
    full.names = TRUE
  )
  
  if (!length(files)) {
    stop("No RData files found in: ", folder)
  }
  
  model_names <- vapply(
    files,
    identify_model,
    character(1)
  )
  
  selected <- !is.na(model_names) &
    model_names %in% requested_models
  
  files <- files[selected]
  model_names <- model_names[selected]
  
  if (!length(files)) {
    stop("No recognized model files found in: ", folder)
  }
  
  duplicates <- unique(
    model_names[duplicated(model_names)]
  )
  
  if (length(duplicates)) {
    stop(
      "Multiple RData files match models in ", folder, ": ",
      paste(duplicates, collapse = ", "),
      ". Resolve duplicate files/patterns."
    )
  }
  
  missing <- setdiff(requested_models, model_names)
  
  if (length(missing)) {
    stop(
      "Missing model files in ", folder, ": ",
      paste(missing, collapse = ", ")
    )
  }
  
  out <- lapply(seq_along(files), function(i) {
    
    env <- new.env(parent = baseenv())
    loaded <- load(files[i], envir = env)
    
    frames <- Filter(
      is.data.frame,
      mget(loaded, envir = env)
    )
    
    if (length(frames) != 1L) {
      stop(
        "Expected exactly one data frame in ",
        files[i], "; found ", length(frames)
      )
    }
    
    df <- frames[[1L]]
    
    needed <- c(
      "time",
      "Incidence",
      "real_vs_pred",
      "set"
    )
    
    if (!all(needed %in% names(df))) {
      stop(
        "Missing columns in ", files[i], ": ",
        paste(
          setdiff(needed, names(df)),
          collapse = ", "
        )
      )
    }
    
    df$time <- as.Date(df$time)
    df$Incidence <- as.numeric(df$Incidence)
    
    df$real_vs_pred <- tolower(
      trimws(as.character(df$real_vs_pred))
    )
    
    if (!all(df$real_vs_pred %in% c("real", "predicted"))) {
      stop("Unexpected real_vs_pred values in ", files[i])
    }
    
    # --------------------------------------------------------
    # Standardize training/test labels.
    # Prevent missing point shapes due to inconsistent labels.
    # --------------------------------------------------------
    
    original_set <- as.character(df$set)
    normalized_set <- tolower(trimws(original_set))
    
    df$Set <- case_when(
      normalized_set %in% c("training", "train") ~ "Training",
      normalized_set %in% c("testing", "test") ~ "Test",
      TRUE ~ NA_character_
    )
    
    if (anyNA(df$Set)) {
      stop(
        "Unexpected set labels in ", files[i], ": ",
        paste(
          unique(original_set[is.na(df$Set)]),
          collapse = ", "
        )
      )
    }
    
    df$Model <- model_names[i]
    
    df$has_seeds <- grepl(
      "seeds",
      basename(files[i]),
      ignore.case = TRUE
    )
    
    df
  })
  
  dplyr::bind_rows(out)
}


# ============================================================
# Create 16-panel overview figure
# ============================================================

create_overview_graphic_amended <- function(
    folder,
    model_order,
    show_range = TRUE
) {
  
  df <- read_predictions(folder, model_order)
  
  df$Model <- factor(
    df$Model,
    levels = model_order
  )
  
  df$Set <- factor(
    df$Set,
    levels = c("Training", "Test")
  )
  
  # --------------------------------------------------------
  # Aggregate predictions across random seeds
  # --------------------------------------------------------
  
  plot_data <- df %>%
    filter(
      is.finite(Incidence),
      !is.na(time)
    ) %>%
    group_by(
      Model,
      time,
      real_vs_pred,
      Set,
      has_seeds
    ) %>%
    summarise(
      Incidence_mean = mean(Incidence),
      Incidence_min = min(Incidence),
      Incidence_max = max(Incidence),
      .groups = "drop"
    )
  
  if (!nrow(plot_data)) {
    stop("No usable incidence data in ", folder)
  }
  
  # --------------------------------------------------------
  # Diagnostic output: training/test observations
  # --------------------------------------------------------
  
  message(
    "\nTraining/test observations for: ",
    basename(folder)
  )
  
  print(
    plot_data %>%
      count(Model, Set, real_vs_pred),
    n = Inf
  )
  
  # --------------------------------------------------------
  # Diagnostic output: prediction ranges
  # --------------------------------------------------------
  
  prediction_summary <- plot_data %>%
    filter(real_vs_pred == "predicted") %>%
    group_by(Model) %>%
    summarise(
      min_prediction = min(Incidence_mean),
      max_prediction = max(Incidence_mean),
      min_seed_prediction = min(Incidence_min),
      max_seed_prediction = max(Incidence_max),
      n_above_limit = sum(Incidence_mean > Y_MAX),
      n_below_limit = sum(Incidence_mean < Y_MIN),
      .groups = "drop"
    )
  
  message(
    "\nPrediction ranges for: ",
    basename(folder)
  )
  
  print(prediction_summary, n = Inf, width = Inf)
  
  # --------------------------------------------------------
  # Identify predictions outside the displayed y-axis range.
  # These are marked with triangles.
  # Original predictions remain unchanged.
  # --------------------------------------------------------
  
  truncated_high <- plot_data %>%
    filter(
      real_vs_pred == "predicted",
      Incidence_mean > Y_MAX
    ) %>%
    mutate(y_display = Y_MAX)
  
  truncated_low <- plot_data %>%
    filter(
      real_vs_pred == "predicted",
      Incidence_mean < Y_MIN
    ) %>%
    mutate(y_display = Y_MIN)
  
  # --------------------------------------------------------
  # Initialize plot
  # --------------------------------------------------------
  
  p <- ggplot(
    plot_data,
    aes(x = time, y = Incidence_mean)
  )
  
  # --------------------------------------------------------
  # Add seed ranges FIRST, so ribbons remain behind
  # the prediction and observation lines and points.
  # --------------------------------------------------------
  
  if (show_range) {
    
    ribbons <- plot_data %>%
      filter(
        has_seeds,
        real_vs_pred == "predicted"
      )
    
    p <- p +
      geom_ribbon(
        data = ribbons,
        aes(
          x = time,
          ymin = Incidence_min,
          ymax = Incidence_max,
          fill = real_vs_pred,
          group = Model
        ),
        alpha = 0.3,
        inherit.aes = FALSE,
        show.legend = FALSE
      )
  }
  
  # --------------------------------------------------------
  # Add observed and predicted incidence
  # --------------------------------------------------------
  
  p <- p +
    geom_line(
      aes(
        color = real_vs_pred,
        group = real_vs_pred
      ),
      linewidth = 0.35
    ) +
    geom_point(
      aes(
        color = real_vs_pred,
        shape = Set
      ),
      size = 0.9,
      stroke = 0.5
    )
  
  # --------------------------------------------------------
  # Mark predictions above the upper y-axis limit
  # --------------------------------------------------------
  
  if (nrow(truncated_high) > 0) {
    
    p <- p +
      geom_point(
        data = truncated_high,
        aes(
          x = time,
          y = y_display,
          color = real_vs_pred
        ),
        shape = 17,
        size = 1.5,
        inherit.aes = FALSE,
        show.legend = FALSE
      )
  }
  
  # --------------------------------------------------------
  # Mark negative predictions below the lower y-axis limit
  # --------------------------------------------------------
  
  if (nrow(truncated_low) > 0) {
    
    p <- p +
      geom_point(
        data = truncated_low,
        aes(
          x = time,
          y = y_display,
          color = real_vs_pred
        ),
        shape = 25,
        fill = "#F8766D",
        size = 1.5,
        stroke = 0.3,
        inherit.aes = FALSE,
        show.legend = FALSE
      )
  }
  
  # --------------------------------------------------------
  # Facets, axes, colors and formatting
  # --------------------------------------------------------
  
  p <- p +
    facet_wrap(
      ~Model,
      ncol = 4,
      drop = FALSE
    ) +
    theme_bw() +
    xlab("Time") +
    ylab("COVID-19 incidence") +
    scale_color_manual(
      name = "Observed vs. Predicted",
      values = c(
        "predicted" = "#F8766D",
        "real" = "#00BFC4"
      ),
      breaks = c("predicted", "real"),
      labels = c("Predicted", "Observed")
    ) +
    scale_fill_manual(
      values = c(
        "predicted" = "#F8766D",
        "real" = "#00BFC4"
      )
    ) +
    scale_shape_manual(
      name = "Set",
      values = c(
        "Training" = 16,
        "Test" = 4
      ),
      breaks = c("Training", "Test"),
      drop = FALSE
    ) +
    scale_x_date(
      date_breaks = "3 months",
      date_labels = "%b %Y"
    ) +
    scale_y_continuous(
      breaks = Y_BREAKS,
      expand = expansion(mult = c(0.025, 0.025))
    ) +
    coord_cartesian(
      ylim = c(Y_MIN, Y_MAX)
    ) +
    theme(
      legend.position = "bottom",
      axis.text = element_text(size = 9),
      axis.title = element_text(
        size = 10,
        face = "bold"
      ),
      axis.text.x = element_text(
        angle = 330,
        vjust = 0.5
      ),
      strip.text = element_text(size = 9)
    )
  
  return(p)
}


# ============================================================
# Save figures without overwriting existing files
# ============================================================

save_new_only <- function(
    plot,
    filename,
    width_cm,
    height_cm,
    dpi = 300
) {
  
  if (file.exists(filename)) {
    stop(
      "Refusing to overwrite existing file: ",
      filename
    )
  }
  
  if (tolower(tools::file_ext(filename)) != "tif") {
    stop("Expected .tif output file: ", filename)
  }
  
  ggplot2::ggsave(
    filename = filename,
    plot = plot,
    device = "tiff",
    width = width_cm,
    height = height_cm,
    units = "cm",
    dpi = dpi,
    compression = "lzw",
    bg = "white",
    limitsize = FALSE
  )
}


# ============================================================
# Validate input and output directories
# ============================================================

if (
  normalizePath(INPUT_ROOT, mustWork = TRUE) ==
  normalizePath(OUTPUT_ROOT, mustWork = FALSE)
) {
  stop("OUTPUT_ROOT must differ from INPUT_ROOT")
}

if (!dir.exists(OUTPUT_ROOT)) {
  dir.create(
    OUTPUT_ROOT,
    recursive = TRUE
  )
}


# ============================================================
# Generate figures for all five rolling origins
# ============================================================

for (origin in origins) {
  
  folder <- file.path(INPUT_ROOT, origin)
  
  if (!dir.exists(folder)) {
    stop("Missing input folder: ", folder)
  }
  
  outdir <- file.path(OUTPUT_ROOT, origin)
  
  if (!dir.exists(outdir)) {
    dir.create(
      outdir,
      recursive = TRUE
    )
  }
  
  for (show_range in c(TRUE, FALSE)) {
    
    kind <- if (show_range) {
      "with_range"
    } else {
      "mean_only"
    }
    
    p <- create_overview_graphic_amended(
      folder = folder,
      model_order = model_order,
      show_range = show_range
    )
    
    outfile <- file.path(
      outdir,
      paste0(
        "ggplot_forecast_",
        origin,
        "_16panel_AMENDED_",
        kind,
        ".tif"
      )
    )
    
    save_new_only(
      p,
      outfile,
      width_cm = FIG_WIDTH_CM,
      height_cm = FIG_HEIGHT_CM
    )
    
    message("Created: ", outfile)
  }
}

message(
  "\nAll 16-panel TIF figures completed; ",
  "original files were not modified."
)
