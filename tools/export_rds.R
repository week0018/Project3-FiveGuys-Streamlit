# =============================================================================
# One-off export of the Shiny app's R objects into plain files for Python.
#
#   Rscript export_rds.R <part> <shiny_reference_dir> <out_dir>
#
# READ-ONLY with respect to the Shiny reference: it only calls readRDS / read.csv there.
# Base R only (no data.table): reading several large data.table RDS files in one
# R session crashed on this machine, so build_data.py runs each part in its own
# process.
#
# Matrices are written as little-endian float64 binaries in R's column-major
# order (reshape with order="F" in numpy). Data frames go to UTF-8 CSV with
# doubles at 17 significant digits (exact round trip).
# The "rng" part re-runs the exact set.seed()/sample() calls of the Shiny app so
# Python can show the same sampled points / example photos.
# The "ref" part computes reference numbers with the same formulas as the Shiny
# server code; verify.py compares the Python results against them.
# =============================================================================
args <- commandArgs(trailingOnly = TRUE)
part <- args[1]; src <- args[2]; out <- args[3]
dir.create(out, showWarnings = FALSE, recursive = TRUE)

p_in  <- function(...) file.path(src, ...)
p_out <- function(...) file.path(out, ...)

wbin <- function(x, name) {
  con <- file(p_out(paste0(name, ".bin")), "wb")
  writeBin(as.double(x), con, size = 8, endian = "little")
  close(con)
  d <- if (is.null(dim(x))) length(x) else dim(x)
  cat(paste(d, collapse = ","), file = p_out(paste0(name, ".dim")))
}
wcsv <- function(df, name) {
  nm <- names(df)
  df <- as.data.frame(unclass(df), stringsAsFactors = FALSE)
  # write.csv keeps only 15 significant digits; 17 round-trips every double exactly
  for (j in seq_along(df)) if (is.double(df[[j]])) {
    x <- df[[j]]; s <- sprintf("%.17g", x); s[is.na(x)] <- NA; df[[j]] <- s
  }
  names(df) <- nm                      # keep names verbatim (no make.names)
  write.csv(df, p_out(paste0(name, ".csv")), row.names = FALSE, fileEncoding = "UTF-8", na = "")
}
wvec <- function(x, name) wcsv(data.frame(value = x, stringsAsFactors = FALSE), name)

if (part == "pca_model") {
  m <- readRDS(p_in("pca", "pca_model.rds"))
  wbin(m$x_bar, "pca_model_x_bar"); wbin(m$V, "pca_model_V"); wbin(m$Z, "pca_model_Z")
  wbin(m$var_explained, "pca_model_var_explained")
  wcsv(data.frame(id = m$id, category = m$category), "pca_model_meta")
}

if (part == "pca_study") {
  s <- readRDS(p_in("pca", "pca_study.rds"))
  for (n in c("center", "V", "sdev", "Ztr", "Zte", "var_explained", "F_train"))
    wbin(s[[n]], paste0("pca_study_", n))
  for (n in c("cats", "train_id", "test_id", "ytr", "yte", "best_pair", "best_triple",
              "second_triple", "fwd_path"))
    wvec(s[[n]], paste0("pca_study_", n))
  wcsv(s$map_stats, "pca_study_map_stats")
  wcsv(s$fwd_curve, "pca_study_fwd_curve")
  wcsv(s$results, "pca_study_results")
  pr <- as.data.frame(s$preds, stringsAsFactors = FALSE)
  names(pr) <- colnames(s$preds)
  wcsv(pr, "pca_study_preds")
}

if (part == "data1_a") {
  a <- readRDS(p_in("data1", "shiny_finding_a.rds"))
  wcsv(a$user_comparison, "fa_user_comparison")
  wcsv(a$top_genre_users, "fa_top_genre_users")
}

if (part == "data1_b") {
  b <- readRDS(p_in("data1", "shiny_finding_b.rds"))
  wcsv(b$genre_tag_stats, "fb_genre_tag_stats")
  wcsv(b$movie_top_tags, "fb_movie_top_tags")
  wcsv(b$movie_tag_summary, "fb_movie_tag_summary")
}

if (part == "data1_small") {
  wcsv(readRDS(p_in("data1", "shiny_genre_ratings.rds")), "genre_ratings")
  wcsv(readRDS(p_in("data1", "shiny_movie_ratings.rds")), "movie_ratings")
  wcsv(readRDS(p_in("data1", "shiny_tag_options.rds")), "tag_options")
}

if (part == "data1_mtags") {
  wcsv(readRDS(p_in("data1", "shiny_movie_tags.rds")), "movie_tags")
}

# ---- R random draws / orderings / palettes used by the Shiny plots ----------
if (part == "rng") {
  s <- readRDS(p_in("pca", "pca_study.rds"))
  # score_plot(): set.seed(1); ord <- sample(seq_along(x)), x = 1,600 training scores
  set.seed(1); wvec(sample(seq_len(length(s$ytr))), "rng_pca_score_order")
  # flip_examples(): per compared engine, set.seed(1) then pick(fixed), pick(broken)
  orig <- s$results$engine[1]
  rows <- list()
  for (e in s$results$engine[-1]) {
    old <- s$preds[, orig]; new <- s$preds[, e]
    ro <- old == s$yte; rn <- new == s$yte
    fixed <- which(!ro & rn); broken <- which(ro & !rn)
    set.seed(1)
    pick <- function(v) if (length(v) > 6) sort(sample(v, 6)) else v
    pf <- pick(fixed); pb <- pick(broken)
    if (length(pf)) rows[[length(rows) + 1]] <- data.frame(engine = e, kind = "fixed", slot = seq_along(pf), test_row = pf)
    if (length(pb)) rows[[length(rows) + 1]] <- data.frame(engine = e, kind = "broken", slot = seq_along(pb), test_row = pb)
  }
  wcsv(do.call(rbind, rows), "rng_pca_flip_picks")

  # Data2: row order of the embedding = movieId column of subs_embed.csv
  ids <- read.csv(p_in("data2", "subs_embed.csv"),
                  colClasses = c("integer", rep("NULL", 100)))$movieId
  n <- length(ids)
  set.seed(0); wvec(sample(n, min(8000, n)), "rng_d2_genre_map_idx")
  set.seed(0); wvec(sample(n, min(4000, n)), "rng_d2_bg_idx")
  meta <- read.csv(p_in("data2", "subs_meta.csv"), na.strings = "", encoding = "UTF-8",
                   stringsAsFactors = FALSE)
  meta <- meta[match(ids, meta$movieId), , drop = FALSE]
  meta$title  <- ifelse(is.na(meta$title), paste0("movieId ", meta$movieId), as.character(meta$title))
  meta$genres <- ifelse(is.na(meta$genres), "(no genres listed)", as.character(meta$genres))
  wvec(order(tolower(meta$title)), "rng_d2_title_order")
  main <- vapply(strsplit(meta$genres, "|", fixed = TRUE), `[`, "", 1)
  top  <- names(sort(table(main), decreasing = TRUE))
  wvec(top[seq_len(min(6, length(top)))], "rng_d2_top_genres")
  # cmp_example_choices(): unique query movies ordered by title (R collation)
  ex <- read.csv(p_in("data2", "cmp_examples.csv"), encoding = "UTF-8", stringsAsFactors = FALSE)
  u <- ex[!duplicated(ex$query_movieId), , drop = FALSE]
  wvec(u$query_movieId[order(u$query_title)], "rng_d2_example_order")

  # palettes used by base-R image() / colorRampPalette in the PCA tab
  wvec(gray.colors(256, 0, 1), "pal_gray256")
  wvec(hcl.colors(101, "Blue-Red 3"), "pal_bluered101")
  wvec(colorRampPalette(c("#FFF5F5", "#F3B6B8", "#CC2027", "#6B0F13"))(100), "pal_seq100")
}

# ---- reference numbers (same formulas as the Shiny server code) -------------
if (part == "ref") {
  ref <- list()
  put <- function(k, v) ref[[k]] <<- v

  # PCA ------------------------------------------------------------------
  m <- readRDS(p_in("pca", "pca_model.rds"))
  f_stat <- function(Z, yy) apply(Z, 2, function(z) {
    mm <- tapply(z, yy, mean); n <- tapply(z, yy, length)
    b <- sum(n * (mm - mean(z))^2) / (length(mm) - 1)
    w <- sum((z - mm[yy])^2) / (length(z) - length(mm))
    b / w })
  put("pca_F_model_pc2", unname(f_stat(m$Z[, 2, drop = FALSE], m$category)))
  put("pca_F_model_pc7", unname(f_stat(m$Z[, 7, drop = FALSE], m$category)))
  put("pca_cumvar20", sum(m$var_explained[1:20]))
  put("pca_cumvar50", sum(m$var_explained[1:50]))
  put("pca_extremes_pc2_low", head(order(m$Z[, 2]), 5))
  put("pca_extremes_pc2_high", rev(tail(order(m$Z[, 2]), 5)))
  # boxplot(z ~ category, outline = FALSE): whisker/hinge stats per category (PC2, PC6)
  for (p in c(2, 6)) put(paste0("pca_box_pc", p), unlist(lapply(c("Boots", "Sandals", "Shoes", "Slippers"),
    function(c) boxplot.stats(m$Z[m$category == c, p])$stats)))

  # Data1 Finding A (movie level, min 20) ---------------------------------
  a <- readRDS(p_in("data1", "shiny_genre_ratings.rds"))
  a <- as.data.frame(unclass(a), stringsAsFactors = FALSE)
  a <- a[a$genre != "(no genres listed)" & a$rating_count >= 20, ]
  st <- do.call(rbind, lapply(split(a$rating_mean, a$genre), function(x)
    data.frame(movie_count = length(x), mean_rating = mean(x), median_rating = median(x),
               Q1 = unname(quantile(x, .25)), Q3 = unname(quantile(x, .75)), IQR = IQR(x))))
  st$genre <- rownames(st); wcsv(st, "ref_fa_movie_min20")

  # Finding A (user level) -------------------------------------------------
  fa <- readRDS(p_in("data1", "shiny_finding_a.rds"))
  uc <- as.data.frame(unclass(fa$user_comparison), stringsAsFactors = FALSE)
  for (k in c(1, 3, 5)) {
    x <- uc[uc$top_count >= k & uc$other_count >= k, ]
    put(paste0("fa_user_k", k), c(n = nrow(x), mean = mean(x$difference), median = median(x$difference),
                                  q1 = unname(quantile(x$difference, .25)), q3 = unname(quantile(x$difference, .75)),
                                  pos = mean(x$difference > 0), neg = mean(x$difference < 0),
                                  zero = mean(x$difference == 0)))
  }
  x <- uc[uc$top_count >= 1 & uc$other_count >= 1 & uc$top_genre == "Drama" & !is.na(uc$top_genre), ]
  put("fa_user_k1_drama", c(n = nrow(x), mean = mean(x$difference), pos = mean(x$difference > 0)))

  # Finding B --------------------------------------------------------------
  fb <- readRDS(p_in("data1", "shiny_finding_b.rds"))
  gts <- as.data.frame(unclass(fb$genre_tag_stats), stringsAsFactors = FALSE)
  x <- gts[gts$genre == "Drama" & !is.na(gts$tag), ]
  top <- head(x[order(-x$tag_count, -x$movie_count), ], 10)
  put("fb_b1_drama_top10_tag_count", top$tag)
  top2 <- head(x[order(-x$movie_count, -x$tag_count), ], 10)
  put("fb_b1_drama_top10_movie_count", top2$tag)
  row <- x[x$tag == "twist ending", ]
  put("fb_b3_twist", c(tag_count = row$tag_count, movie_count = row$movie_count,
                       rank_a = sum(x$tag_count > row$tag_count) + 1,
                       rank_m = sum(x$movie_count > row$movie_count) + 1,
                       n_tags = nrow(x), med_apm = median(x$applications_per_movie)))
  mts <- as.data.frame(unclass(fb$movie_tag_summary), stringsAsFactors = FALSE)
  put("fb_b2_296_total_tags", mts$total_tags[match(296L, mts$movieId)])
  mtop <- as.data.frame(unclass(fb$movie_top_tags), stringsAsFactors = FALSE)
  t296 <- mtop[mtop$movieId == 296 & !is.na(mtop$tag), ]
  put("fb_b2_296_top_tags", t296$tag[order(-t296$tag_count)])

  # Finding C: Drama / "thought-provoking" / 100+ ratings --------------------
  r  <- as.data.frame(unclass(readRDS(p_in("data1", "shiny_movie_ratings.rds"))), stringsAsFactors = FALSE)
  r  <- r[r$genre != "(no genres listed)", ]
  mt <- as.data.frame(unclass(readRDS(p_in("data1", "shiny_movie_tags.rds"))), stringsAsFactors = FALSE)
  mu <- aggregate(tag ~ movieId + genre, data = mt, FUN = length)
  put("fb_b2_296_drama_unique_tags", mu$tag[mu$movieId == 296 & mu$genre == "Drama"])
  g <- "Drama"; tg <- "thought-provoking"; mn <- 100
  rt <- r[r$genre == g & r$rating_count >= mn, ]
  ids <- mt$movieId[mt$genre == g & mt$tag == tg]
  rt$has_tag <- rt$movieId %in% ids
  rt$band <- cut(rt$rating_count, breaks = c(20, 100, 500, 2000, Inf),
                 labels = c("20-99", "100-499", "500-1,999", "2,000+"), right = FALSE)
  one <- function(s) c(n = nrow(s), mean = mean(s$rating_mean), median = median(s$rating_mean),
                       q1 = unname(quantile(s$rating_mean, .25)), q3 = unname(quantile(s$rating_mean, .75)),
                       iqr = IQR(s$rating_mean), cnt = median(s$rating_count))
  put("fc_with", one(rt[rt$has_tag, ])); put("fc_without", one(rt[!rt$has_tag, ]))
  strat <- do.call(rbind, lapply(levels(rt$band), function(b) {
    s <- rt[!is.na(rt$band) & rt$band == b, ]; sw <- s[s$has_tag, ]; so <- s[!s$has_tag, ]
    data.frame(band = b, n_with = nrow(sw), n_without = nrow(so),
               mean_with = if (nrow(sw)) mean(sw$rating_mean) else NA,
               mean_without = if (nrow(so)) mean(so$rating_mean) else NA)
  }))
  strat$gap <- strat$mean_with - strat$mean_without
  strat$total <- strat$n_with + strat$n_without
  strat <- strat[strat$total > 0, ]
  ok <- !is.na(strat$gap)
  put("fc_wdiff", weighted.mean(strat$gap[ok], strat$total[ok]))
  wcsv(strat, "ref_fc_strat")

  # Data2 movie explorer: 5 nearest neighbours of movie 296 ------------------
  emb <- read.csv(p_in("data2", "subs_embed.csv"))
  Z <- as.matrix(emb[, -1]); Zn <- Z / pmax(sqrt(rowSums(Z^2)), 1e-9)
  r296 <- match(296L, emb$movieId)
  sims <- drop(Zn %*% Zn[r296, ]); sims[r296] <- -Inf
  topn <- order(sims, decreasing = TRUE)[1:5]
  put("d2_nn296_ids", emb$movieId[topn]); put("d2_nn296_sims", sims[topn])

  writeLines(jsonlite::toJSON(ref, auto_unbox = TRUE, digits = NA, pretty = TRUE),
             p_out("r_reference.json"), useBytes = TRUE)
}
if (part == "d1_plots") {
  # Chart-layer numbers computed by ggplot2 itself (stat_bin / stat_boxplot) for
  # the Data1 plots, built from the same ggplot specifications as the Shiny code.
  suppressPackageStartupMessages(library(ggplot2))
  ref <- list()
  put <- function(k, v) ref[[k]] <<- v
  df_of <- function(x) as.data.frame(unclass(x), stringsAsFactors = FALSE)
  hist_ld <- function(p) { l <- layer_data(p, 1); list(xmin = l$xmin, xmax = l$xmax, count = l$count) }
  box_ld <- function(p, levs) { l <- layer_data(p, 1)
    list(level = levs[l$x], ymin = l$ymin, lower = l$lower, middle = l$middle, upper = l$upper,
         ymax = l$ymax, n_out = lengths(l$outliers)) }

  # Finding A user level: u_hist
  uc <- df_of(readRDS(p_in("data1", "shiny_finding_a.rds"))$user_comparison)
  for (cfg in list(list(k = 1, tg = "All"), list(k = 5, tg = "Drama"))) {
    x <- uc[uc$top_count >= cfg$k & uc$other_count >= cfg$k, ]
    if (cfg$tg != "All") x <- x[!is.na(x$top_genre) & x$top_genre == cfg$tg, ]
    p <- ggplot(data.frame(difference = x$difference), aes(difference)) +
      geom_histogram(binwidth = 0.1, boundary = 0)
    put(paste0("u_hist_k", cfg$k, "_", cfg$tg), hist_ld(p))
  }
  # 06 paired_plot: bins = 50
  pd <- read.csv(p_in("data1", "step11_paired_differences.csv"), stringsAsFactors = FALSE)
  for (cm in unique(pd$comparison)) {
    p <- ggplot(pd[pd$comparison == cm, ], aes(rmse_difference)) + geom_histogram(bins = 50)
    put(paste0("paired_", cm), hist_ld(p))
  }
  # Finding A movie level: a_box (genres ordered by median)
  a <- df_of(readRDS(p_in("data1", "shiny_genre_ratings.rds")))
  a <- a[a$genre != "(no genres listed)", ]
  for (mn in c(1, 20, 1000)) {
    dt <- a[a$rating_count >= mn, ]
    levs <- sort(unique(dt$genre))
    p <- ggplot(data.frame(genre = factor(dt$genre, levels = levs), rating_mean = dt$rating_mean),
                aes(genre, rating_mean)) + geom_boxplot()
    put(paste0("a_box_min", mn), box_ld(p, levs))
  }
  # Finding C: c_box
  r  <- df_of(readRDS(p_in("data1", "shiny_movie_ratings.rds")))
  r  <- r[r$genre != "(no genres listed)", ]
  mt <- df_of(readRDS(p_in("data1", "shiny_movie_tags.rds")))
  for (cfg in list(list(g = "Drama", t = "thought-provoking", mn = 100),
                   list(g = "Comedy", t = "dark comedy", mn = 500))) {
    rt <- r[r$genre == cfg$g & r$rating_count >= cfg$mn, ]
    ids <- mt$movieId[mt$genre == cfg$g & mt$tag == cfg$t]
    grp <- factor(ifelse(rt$movieId %in% ids, "with", "without"), levels = c("with", "without"))
    p <- ggplot(data.frame(group = grp, rating_mean = rt$rating_mean), aes(group, rating_mean)) + geom_boxplot()
    put(paste0("c_box_", cfg$g, "_", cfg$mn), box_ld(p, levels(grp)))
  }
  writeLines(jsonlite::toJSON(ref, auto_unbox = TRUE, digits = NA, pretty = TRUE),
             p_out("ref_d1_plots.json"), useBytes = TRUE)
}

# ---------------------------------------------------------------------------------------
# Data2 title-similarity robustness check, run with the Shiny module's own server code.
# The "_sequel" moduleServer of data2_module.R is taken from the sourced data2_server()
# and driven with shiny::testServer(): the K radio is set, the button is pressed once,
# and the reactive result plus the rendered status / table / note outputs are saved.
if (part == "d2_seq") {
  suppressPackageStartupMessages({ library(shiny); library(data.table); library(ggplot2) })
  source(p_in("data2_module.R"), local = globalenv())
  dd <- p_in("data2")
  b <- body(data2_server)                     # { original(id, data_dir); moduleServer(<id>_sequel, fn) }
  stopifnot(identical(b[[3]][[1]], as.name("moduleServer")))
  fn_env <- new.env(parent = globalenv()); fn_env$data_dir <- dd
  seq_fn <- eval(b[[3]][[3]], fn_env)
  seq_mod <- function(id) moduleServer(id, seq_fn)

  txt <- function(x) if (is.list(x) && !is.null(x$html)) as.character(x$html) else as.character(x)
  out_l <- list()
  for (k in c("5", "10")) {
    testServer(seq_mod, {
      session$setInputs(seq_k = k, seq_run = 0)
      status0 <- txt(output$seq_status)
      session$setInputs(seq_run = 1)
      r <- seq_result()
      out_l[[paste0("K", k)]] <<- list(
        summary = r$summary, n_queries = r$n_queries, k = r$k, title_share = r$title_share,
        status_before = status0, status_after = txt(output$seq_status),
        table_html = txt(output$seq_table), note_html = txt(output$seq_note))
    })
  }
  # the sampled query movies (same RNG calls as the module) for verify.py's recomputation
  d <- data2_load_data(dd)
  set.seed(2026)
  qr <- sample(which(lengths(d$gsets) > 0L), min(30L, sum(lengths(d$gsets) > 0L)))
  out_l$query_movieIds <- d$ids[qr]
  writeLines(jsonlite::toJSON(out_l, auto_unbox = TRUE, digits = NA, pretty = TRUE, dataframe = "columns"),
             p_out("d2_seq.json"), useBytes = TRUE)
}
cat("done:", part, "\n")
