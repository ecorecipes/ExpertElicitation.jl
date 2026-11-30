# Clean-room cross-language reference fixture generator using R SHELF and ahpsurvey.
# Compares numerical outputs only; zero GPL R source code is copied into ExpertElicitation.jl.

.libPaths(c("/Users/lshsf3/Library/R/arm64/4.6/library", .libPaths()))

suppressPackageStartupMessages({
  library(SHELF)
  library(ahpsurvey)
  library(jsonlite)
})

script_args <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", script_args, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
out_dir <- normalizePath(file.path(script_dir, "..", "test", "fixtures", "validation"), mustWork = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ==============================================================================
# 1. SHELF 1.13.0 Reference Fixtures
# ==============================================================================

extract_fit <- function(fit) {
  list(
    normal = list(mean = fit$Normal$mean[1], sd = fit$Normal$sd[1], ssq = fit$ssq$normal[1]),
    t = list(location = fit$Student.t$location[1], scale = fit$Student.t$scale[1],
             df = fit$Student.t$df[1], ssq = fit$ssq$t[1]),
    gamma = list(shape = fit$Gamma$shape[1], rate = fit$Gamma$rate[1], ssq = fit$ssq$gamma[1]),
    lognormal = list(meanlog = fit$Log.normal$mean.log.X[1], sdlog = fit$Log.normal$sd.log.X[1],
                     ssq = fit$ssq$lognormal[1]),
    beta = list(shape1 = fit$Beta$shape1[1], shape2 = fit$Beta$shape2[1], ssq = fit$ssq$beta[1])
  )
}

# Case 1: Symmetric unbounded quartiles
f_sym <- fitdist(vals = c(20, 30, 40), probs = c(0.25, 0.50, 0.75), lower = -Inf, upper = Inf, tdf = 3)

# Case 2: Right-skewed bounded on [0, 100]
f_skew <- fitdist(vals = c(20, 30, 45), probs = c(0.25, 0.50, 0.75), lower = 0, upper = 100, tdf = 3)

# Case 3: Shifted lower bound [10, 100]
f_shift <- fitdist(vals = c(15, 22, 35), probs = c(0.25, 0.50, 0.75), lower = 10, upper = 100, tdf = 3)

# Case 4: Probability on [0, 1] with 5 quantiles
f_prob <- fitdist(vals = c(0.12, 0.25, 0.38, 0.52, 0.71),
                  probs = c(0.05, 0.25, 0.50, 0.75, 0.95),
                  lower = 0, upper = 1, tdf = 3)

# Case 5: Roulette chip allocation
r_edges <- c(0, 10, 20, 30, 40, 50, 60)
r_chips <- c(0, 2, 5, 8, 4, 1)
r_cum <- cumsum(r_chips) / sum(r_chips)
r_keep <- r_cum > 0 & r_cum < 1
f_roul <- fitdist(vals = r_edges[-1][r_keep], probs = r_cum[r_keep], lower = 0, upper = 60, tdf = 3)

# Case 6: Multi-expert linear pool (3 experts on [0, 1])
v_mat <- matrix(c(0.15, 0.28, 0.42,
                  0.25, 0.40, 0.58,
                  0.35, 0.52, 0.70), nrow = 3, ncol = 3)
p_vec <- c(0.25, 0.50, 0.75)
f_multi <- fitdist(vals = v_mat, probs = p_vec, lower = 0, upper = 1)
x_eval <- c(0.15, 0.30, 0.45, 0.60, 0.75)
q_eval <- c(0.05, 0.25, 0.50, 0.75, 0.95)
w_eq <- c(1/3, 1/3, 1/3)
w_uneq <- c(0.5, 0.3, 0.2)

shelf_fixture <- list(
  provenance = list(
    r_version = R.version.string,
    shelf_version = as.character(packageVersion("SHELF")),
    script = "validation/elicitation_reference.R"
  ),
  cases = list(
    symmetric_unbounded = list(
      vals = c(20, 30, 40), probs = c(0.25, 0.50, 0.75), lower = NULL, upper = NULL, tdf = 3,
      normal = list(mean = f_sym$Normal$mean[1], sd = f_sym$Normal$sd[1], ssq = f_sym$ssq$normal[1]),
      t = list(location = f_sym$Student.t$location[1], scale = f_sym$Student.t$scale[1],
               df = f_sym$Student.t$df[1], ssq = f_sym$ssq$t[1])
    ),
    skewed_0_100 = c(
      list(vals = c(20, 30, 45), probs = c(0.25, 0.50, 0.75), lower = 0, upper = 100, tdf = 3),
      extract_fit(f_skew)
    ),
    shifted_10_100 = c(
      list(vals = c(15, 22, 35), probs = c(0.25, 0.50, 0.75), lower = 10, upper = 100, tdf = 3),
      extract_fit(f_shift)
    ),
    prob_unit_5q = c(
      list(vals = c(0.12, 0.25, 0.38, 0.52, 0.71),
           probs = c(0.05, 0.25, 0.50, 0.75, 0.95), lower = 0, upper = 1, tdf = 3),
      extract_fit(f_prob)
    ),
    roulette_0_60 = c(
      list(bin_edges = r_edges, chips = r_chips,
           vals = r_edges[-1][r_keep], probs = r_cum[r_keep], lower = 0, upper = 60, tdf = 3),
      extract_fit(f_roul)
    )
  ),
  linear_pool = list(
    vals_by_expert = lapply(1:3, function(j) as.numeric(v_mat[, j])),
    probs = p_vec,
    lower = 0, upper = 1,
    beta_params = list(shape1 = as.numeric(f_multi$Beta$shape1),
                       shape2 = as.numeric(f_multi$Beta$shape2)),
    normal_params = list(mean = as.numeric(f_multi$Normal$mean),
                         sd = as.numeric(f_multi$Normal$sd)),
    x_eval = x_eval,
    q_eval = q_eval,
    weights_equal = w_eq,
    weights_unequal = w_uneq,
    beta_equal_cdf = as.numeric(plinearpool(f_multi, x_eval, d = "beta", w = w_eq)),
    beta_equal_quantile = as.numeric(qlinearpool(f_multi, q_eval, d = "beta", w = w_eq)),
    beta_unequal_cdf = as.numeric(plinearpool(f_multi, x_eval, d = "beta", w = w_uneq)),
    beta_unequal_quantile = as.numeric(qlinearpool(f_multi, q_eval, d = "beta", w = w_uneq)),
    normal_unequal_cdf = as.numeric(plinearpool(f_multi, x_eval, d = "normal", w = w_uneq)),
    normal_unequal_quantile = as.numeric(qlinearpool(f_multi, q_eval, d = "normal", w = w_uneq))
  )
)

write_json(shelf_fixture, file.path(out_dir, "shelf_reference.json"),
           auto_unbox = TRUE, pretty = TRUE, digits = 12, null = "null")

# ==============================================================================
# 2. ahpsurvey 0.4.3 Reference Fixtures
# ==============================================================================

# Consistent 3x3 matrix from w = [0.5, 0.3, 0.2]
w_true3 <- c(0.5, 0.3, 0.2)
A_cons3 <- outer(w_true3, w_true3, "/")

# Mildly inconsistent 3x3 matrix
A_inc3 <- matrix(c(1,   3,   5,
                   1/3, 1,   2,
                   1/5, 1/2, 1), nrow = 3, byrow = TRUE)

# 4x4 ecological conservation priority matrix (consistent: CR < 0.10)
A_cons4 <- matrix(c(1,   2,   4,   6,
                    1/2, 1,   3,   4,
                    1/4, 1/3, 1,   2,
                    1/6, 1/4, 1/2, 1), nrow = 4, byrow = TRUE)

# 5x5 strongly inconsistent matrix (CR > 0.10)
A_bad5 <- matrix(c(1,   5,   1/3, 4,   2,
                   1/5, 1,   6,   1/2, 3,
                   3,   1/6, 1,   5,   1/4,
                   1/4, 2,   1/5, 1,   4,
                   1/2, 1/3, 4,   1/4, 1), nrow = 5, byrow = TRUE)

# Group of 4 experts on 4 conservation criteria
A_g1 <- A_cons4
A_g2 <- matrix(c(1,   3,   5,   7,
                 1/3, 1,   2,   4,
                 1/5, 1/2, 1,   3,
                 1/7, 1/4, 1/3, 1), nrow = 4, byrow = TRUE)
A_g3 <- matrix(c(1,   1,   3,   5,
                 1,   1,   3,   4,
                 1/3, 1/3, 1,   2,
                 1/5, 1/4, 1/2, 1), nrow = 4, byrow = TRUE)
A_g4 <- matrix(c(1,   2,   3,   5,
                 1/2, 1,   2,   3,
                 1/3, 1/2, 1,   2,
                 1/5, 1/3, 1/2, 1), nrow = 4, byrow = TRUE)

eval_ahp_case <- function(A, atts, saaty_ri) {
  n <- nrow(A)
  w_eig <- as.numeric(ahp.indpref(list(A), atts, method = "eigen")[1, ])
  w_geo <- as.numeric(ahp.indpref(list(A), atts, method = "geometric")[1, ])
  eig <- eigen(A)
  idx <- which.max(Re(eig$values))
  lmax <- Re(eig$values[idx])
  v_exact <- Re(eig$vectors[, idx])
  if (sum(v_exact) < 0) v_exact <- -v_exact
  w_eig_exact <- as.numeric(v_exact / sum(v_exact))
  ci <- (lmax - n) / (n - 1)
  cr_saaty <- as.numeric(ahp.cr(list(A), atts, ri = saaty_ri))
  cr_default <- as.numeric(ahp.cr(list(A), atts))
  list(
    matrix = unname(lapply(seq_len(n), function(i) as.numeric(A[i, ]))),
    criteria = atts,
    weights_eigen = w_eig_exact,
    weights_eigen_ahpsurvey = w_eig,
    weights_geometric = w_geo,
    lambda_max = lmax,
    ci = ci,
    saaty_ri = saaty_ri,
    cr_saaty = cr_saaty,
    cr_ahpsurvey_default = cr_default
  )
}

atts3 <- c("biodiversity", "connectivity", "cost")
atts4 <- c("biodiversity", "habitat_area", "water_quality", "cost")
atts5 <- c("c1", "c2", "c3", "c4", "c5")

group_mats <- list(A_g1, A_g2, A_g3, A_g4)
aij_mat <- ahp.aggjudge(group_mats, atts4, aggmethod = "geometric")
aij_w_eig <- as.numeric(ahp.indpref(list(aij_mat), atts4, method = "eigen")[1, ])
aij_w_geo <- as.numeric(ahp.indpref(list(aij_mat), atts4, method = "geometric")[1, ])
aij_cr_saaty <- as.numeric(ahp.cr(list(aij_mat), atts4, ri = 0.90))
aip_w_eig <- as.numeric(ahp.aggpref(group_mats, atts4, method = "eigen", aggmethod = "geometric"))
aip_w_geo <- as.numeric(ahp.aggpref(group_mats, atts4, method = "geometric", aggmethod = "geometric"))
# Normalize AIP to sum to 1 (ahpsurvey returns raw geometric mean of priorities)
aip_w_eig_norm <- aip_w_eig / sum(aip_w_eig)
aip_w_geo_norm <- aip_w_geo / sum(aip_w_geo)

ahp_fixture <- list(
  provenance = list(
    r_version = R.version.string,
    ahpsurvey_version = as.character(packageVersion("ahpsurvey")),
    script = "validation/elicitation_reference.R"
  ),
  single = list(
    consistent_3x3 = eval_ahp_case(A_cons3, atts3, 0.58),
    mild_inconsistent_3x3 = eval_ahp_case(A_inc3, atts3, 0.58),
    conservation_4x4 = eval_ahp_case(A_cons4, atts4, 0.90),
    inconsistent_5x5 = eval_ahp_case(A_bad5, atts5, 1.12)
  ),
  group_4x4 = list(
    criteria = atts4,
    matrices = lapply(group_mats, function(M) unname(lapply(seq_len(nrow(M)), function(i) as.numeric(M[i, ])))),
    aij_matrix = unname(lapply(seq_len(nrow(aij_mat)), function(i) as.numeric(aij_mat[i, ]))),
    aij_weights_eigen = aij_w_eig,
    aij_weights_geometric = aij_w_geo,
    aij_cr_saaty = aij_cr_saaty,
    aip_weights_eigen = aip_w_eig_norm,
    aip_weights_geometric = aip_w_geo_norm
  )
)

write_json(ahp_fixture, file.path(out_dir, "ahpsurvey_reference.json"),
           auto_unbox = TRUE, pretty = TRUE, digits = 12, null = "null")

cat("Wrote R validation fixtures to", out_dir, "\n")
