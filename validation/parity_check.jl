#!/usr/bin/env julia
# Live cross-language parity verification for ExpertElicitation.jl v0.1.3 against
# Python (`scipy.stats`, `scipy.interpolate`, `scipy.special`, `numpy`) and
# R (`stats`, `boot`).
#
# Run with DecisionAnalysis available in the environment, e.g.:
#   julia +1.13 --project=. validation/parity_check.jl
#
# Optional environment overrides:
#   PARITY_PYTHON  - path to Python executable with numpy & scipy
#   PARITY_RSCRIPT - path to Rscript executable (respects R_LIBS_USER)

using DecisionAnalysis: DecisionAnalysis, BinomialStudy, NormalStudy
using Distributions: Distributions, Beta, Normal, cdf, kurtosis, logpdf, mean, pdf,
    quantile, skewness, var
using ExpertElicitation: ExpertElicitation, MCModel, ModifiedPERT, PERT,
    ProxyTransferShift, QuantileJudgement, apply_transfer_bias, conditional_quantile,
    fit_conditional_quantiles, fit_metalog, fit_pert_quantiles, mc_decision_problem,
    mc_evsi, mc_prob, mc_stoc, mc_summary, tornado_uncertainty, tornado_variability
using JSON: JSON
using Random: Xoshiro
using Statistics: Statistics
using Test: @test, @testset

const TOL = 1.0e-8

function resolve_python()
    env_py = get(ENV, "PARITY_PYTHON", "")
    !isempty(env_py) && return env_py
    default_venv = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/pyvenv/bin/python"
    isfile(default_venv) && return default_venv
    return "python3"
end

function resolve_rscript()
    env_r = get(ENV, "PARITY_RSCRIPT", "")
    !isempty(env_r) && return env_r
    return "Rscript"
end

function run_python_parity(payload_path::String)
    py_exe = resolve_python()
    py_code = raw"""
    import json, math, sys
    import numpy as np
    from scipy import stats, special, optimize, interpolate

    with open(sys.argv[1], "r") as f:
        data = json.load(f)

    out = {"scipy_version": stats.__name__, "numpy_version": np.__version__}

    # 1. PERT / ModifiedPERT parity via scipy.stats.beta
    pert_out = []
    for case in data["pert_cases"]:
        a, m, b, lam = case["a"], case["m"], case["b"], case["lambda"]
        span = b - a
        alpha = 1.0 + lam * (m - a) / span
        beta_p = 1.0 + lam * (b - m) / span
        dist = stats.beta(alpha, beta_p, loc=a, scale=span)
        xs = np.array(case["xs"], dtype=float)
        ps = np.array(case["ps"], dtype=float)
        pert_out.append({
            "mean": float(dist.mean()),
            "var": float(dist.var()),
            "skewness": float(dist.stats(moments="s")),
            "kurtosis": float(dist.stats(moments="k")),
            "pdf": [float(v) for v in dist.pdf(xs)],
            "logpdf": [float(v) for v in dist.logpdf(xs)],
            "cdf": [float(v) for v in dist.cdf(xs)],
            "quantile": [float(v) for v in dist.ppf(ps)],
        })
    out["pert"] = pert_out

    # 2. Metalog (Keelin 2016) parity
    def metalog_M(a, y):
        t = math.log(y / (1.0 - y))
        u = y - 0.5
        k = len(a)
        val = a[0] + a[1] * t
        if k >= 3:
            val += a[2] * u * t
        if k >= 4:
            val += a[3] * u
        for j in range(5, k + 1):
            if j % 2 == 1:
                val += a[j - 1] * (u ** ((j - 1) // 2))
            else:
                val += a[j - 1] * (u ** ((j // 2) - 1)) * t
        return val

    def metalog_dMdy(a, y):
        t = math.log(y / (1.0 - y))
        u = y - 0.5
        inv_y1my = 1.0 / (y * (1.0 - y))
        k = len(a)
        d = a[1] * inv_y1my
        if k >= 3:
            d += a[2] * (u * inv_y1my + t)
        if k >= 4:
            d += a[3]
        for j in range(5, k + 1):
            if j % 2 == 1:
                m_pow = (j - 1) // 2
                d += a[j - 1] * m_pow * (u ** (m_pow - 1))
            else:
                m_pow = (j // 2) - 1
                d += a[j - 1] * ((u ** m_pow) * inv_y1my + m_pow * (u ** (m_pow - 1)) * t)
        return d

    def metalog_q(a, lo, hi, y):
        m = metalog_M(a, y)
        if lo is not None and hi is not None:
            return (lo + hi * math.exp(m)) / (1.0 + math.exp(m))
        elif lo is not None:
            return lo + math.exp(m)
        elif hi is not None:
            return hi - math.exp(-m)
        return m

    def metalog_pdf(a, lo, hi, y):
        m = metalog_M(a, y)
        d = metalog_dMdy(a, y)
        if lo is not None and hi is not None:
            s = 1.0 / (1.0 + math.exp(-m))
            dx_dm = (hi - lo) * s * (1.0 - s)
            return 1.0 / (dx_dm * d)
        elif lo is not None:
            return 1.0 / (math.exp(m) * d)
        elif hi is not None:
            return 1.0 / (math.exp(-m) * d)
        return 1.0 / d

    metalog_out = []
    for case in data["metalog_cases"]:
        a = case["a"]
        lo = case["lower"]
        hi = case["upper"]
        ps = case["ps"]
        qs = [metalog_q(a, lo, hi, p) for p in ps]
        pdfs = [metalog_pdf(a, lo, hi, p) for p in ps]
        cdfs = [
            float(optimize.brentq(lambda y: metalog_q(a, lo, hi, y) - x, 1e-12, 1.0 - 1e-12, xtol=1e-14))
            for x in qs
        ]
        metalog_out.append({"quantile": qs, "pdf": pdfs, "cdf": cdfs})
    out["metalog"] = metalog_out

    # 3. mc_summary and mc_prob
    mat = np.array(data["mc_vu_matrix"], dtype=float)  # shape (nsv, nsu)
    probs = data["mc_probs"]
    lim = data["mc_lim"]
    stat_rows = [
        np.mean(mat, axis=0),
        np.std(mat, axis=0, ddof=1),
    ]
    for p in probs:
        stat_rows.append(np.quantile(mat, p, axis=0, method="linear"))
    stat_mat = np.vstack(stat_rows)
    out["mc_summary"] = {
        "median": [float(v) for v in np.median(stat_mat, axis=1)],
        "mean": [float(v) for v in np.mean(stat_mat, axis=1)],
        "lower": [float(v) for v in np.quantile(stat_mat, lim[0], axis=1, method="linear")],
        "upper": [float(v) for v in np.quantile(stat_mat, lim[1], axis=1, method="linear")],
    }

    thr = float(data["mc_prob_threshold"])
    mc_prob_out = {}
    for dname, fn in [
        ("gt", lambda a: a > thr),
        ("ge", lambda a: a >= thr),
        ("lt", lambda a: a < thr),
        ("le", lambda a: a <= thr),
    ]:
        draws = np.mean(fn(mat), axis=0)
        mc_prob_out[dname] = {
            "mean": float(np.mean(draws)),
            "median": float(np.median(draws)),
            "lower": float(np.quantile(draws, lim[0], method="linear")),
            "upper": float(np.quantile(draws, lim[1], method="linear")),
        }
    out["mc_prob"] = mc_prob_out

    # 4. tornado_variability (Spearman & Pearson) and tornado_uncertainty
    Y_t = np.array(data["tornado"]["Y"], dtype=float)  # (nsv, nsu)
    nsv, nsu = Y_t.shape
    tv_out = {}
    for name, X_raw in data["tornado"]["X_v"].items():
        X_t = np.array(X_raw, dtype=float)
        rs = []
        rp = []
        for u in range(nsu):
            xu = X_t[:, 0] if X_t.shape[1] == 1 else X_t[:, u]
            yu = Y_t[:, u]
            rs.append(float(stats.spearmanr(xu, yu).statistic))
            rp.append(float(stats.pearsonr(xu, yu).statistic))
        rs = np.array(rs)
        rp = np.array(rp)
        tv_out[name] = {
            "spearman_median": float(np.median(rs)),
            "spearman_mean": float(np.mean(rs)),
            "spearman_lower": float(np.quantile(rs, lim[0], method="linear")),
            "spearman_upper": float(np.quantile(rs, lim[1], method="linear")),
            "pearson_median": float(np.median(rp)),
        }
    out["tornado_variability"] = tv_out

    y_u_mean = np.mean(Y_t, axis=0)
    tu_out = {}
    for name, x_u in data["tornado"]["X_u"].items():
        tu_out[name] = float(stats.spearmanr(np.array(x_u, dtype=float), y_u_mean).statistic)
    out["tornado_uncertainty"] = tu_out

    # 5. mc_evsi importance-sampling weights, ESS, and EVSI value
    evsi_out = {}
    for label, ev in data["mc_evsi"].items():
        Q = np.array(ev["Q"], dtype=float)        # (na, nsu)
        L = np.array(ev["L"], dtype=float)        # (K, nsu)
        K, n = L.shape
        w = np.full(n, 1.0 / n)
        v = np.full(K, 1.0 / K)
        act_now = float(np.max(Q @ w))
        # Verify log-likelihood against scipy.stats up to additive row constants
        if ev["kind"] == "binomial":
            p_draws = np.array(ev["param_draws"], dtype=float)
            xs = np.array(ev["sim_data"], dtype=int)
            n_tr = int(ev["n"])
            L_scipy = stats.binom.logpmf(xs[:, None], n_tr, p_draws[None, :])
        else:
            mu_draws = np.array(ev["param_draws"], dtype=float)
            xbars = np.array(ev["sim_data"], dtype=float)
            sd_obs = float(ev["sd"]) / math.sqrt(float(ev["n"]))
            L_scipy = stats.norm.logpdf(xbars[:, None], loc=mu_draws[None, :], scale=sd_obs)

        # Compute exact posterior weights from both Julia L and scipy L_scipy
        log_w_ref = L_scipy + np.log(w)[None, :]
        log_w_ref -= special.logsumexp(log_w_ref, axis=1, keepdims=True)
        pi_ref = np.exp(log_w_ref)

        log_w_jl = L + np.log(w)[None, :]
        log_w_jl -= special.logsumexp(log_w_jl, axis=1, keepdims=True)
        pi_jl = np.exp(log_w_jl)

        max_weight_diff = float(np.max(np.abs(pi_ref - pi_jl)))
        ess = 1.0 / np.sum(pi_ref ** 2, axis=1)
        post_means = pi_ref @ Q.T  # (K, na)
        a_star = int(np.argmax(Q @ w))
        gains = np.max(post_means, axis=1) - post_means[:, a_star]
        evsi_val = float(np.dot(v, gains))
        direct_val = float(np.dot(v, np.max(post_means, axis=1))) - act_now
        evsi_out[label] = {
            "max_weight_diff": max_weight_diff,
            "evsi": evsi_val,
            "direct_value": direct_val,
            "enbs": float(ev["population"]) * evsi_val - float(ev["cost"]),
            "minimum_ess": float(np.min(ess)),
            "median_ess": float(np.sort(ess)[(K - 1) // 2]),
            "mean_ess": float(np.dot(v, ess)),
        }
    out["mc_evsi"] = evsi_out

    # 6. Conditional-quantile Fritsch-Carlson PCHIP parity
    pchip_in = data["pchip"]
    pchip_fn = interpolate.PchipInterpolator(pchip_in["xs"], pchip_in["ys"])
    out["pchip"] = [float(v) for v in pchip_fn(pchip_in["eval_x"])]

    # 7. Proxy-taxon transfer-bias bounded Beta parity
    tb = data["transfer_beta"]
    tb_dist = stats.beta(tb["alpha"], tb["beta"], loc=tb["lower"], scale=tb["upper"] - tb["lower"])
    out["transfer_beta"] = {
        "mean": float(tb_dist.mean()),
        "var": float(tb_dist.var()),
        "quantiles": [float(v) for v in tb_dist.ppf(tb["ps"])],
    }

    print(json.dumps(out))
    """
    cmd = `$py_exe -c $py_code $payload_path`
    return JSON.parse(read(cmd, String))
end

function run_r_parity(payload_path::String)
    r_exe = resolve_rscript()
    r_lib = "/Users/lshsf3/.gemini/antigravity-cli/brain/f7e8ceaa-2d6a-458d-a534-5060581a6612/scratch/rlib"
    r_code = raw"""
    args <- commandArgs(trailingOnly = TRUE)
    suppressMessages(library(stats))
    suppressMessages(library(boot))

    # Minimal JSON parser/emitter using R base/jsonlite-free approach? Use jsonlite if available,
    # else fall back cleanly. Check jsonlite first.
    if (!requireNamespace("jsonlite", quietly = TRUE)) {
      stop("jsonlite required in R for parity check")
    }
    data <- jsonlite::fromJSON(args[1], simplifyVector = TRUE, simplifyDataFrame = FALSE, simplifyMatrix = FALSE)

    # Helper to convert list-of-lists matrix (row-major from JSON) into R numeric matrix
    to_mat <- function(lst) {
      do.call(rbind, lapply(lst, as.numeric))
    }

    out <- list(r_version = R.version.string)

    # 1. PERT / ModifiedPERT parity via R stats::dbeta / pbeta / qbeta
    pert_out <- lapply(data$pert_cases, function(case) {
      a <- case$a; m <- case$m; b <- case$b; lam <- case$lambda
      span <- b - a
      alpha <- 1 + lam * (m - a) / span
      beta_p <- 1 + lam * (b - m) / span
      xs <- as.numeric(case$xs)
      ps <- as.numeric(case$ps)
      u <- (xs - a) / span
      mu <- (a + lam * m + b) / (lam + 2)
      v <- (mu - a) * (b - mu) / (lam + 3)
      list(
        mean = mu,
        var = v,
        pdf = dbeta(u, alpha, beta_p) / span,
        logpdf = dbeta(u, alpha, beta_p, log = TRUE) - log(span),
        cdf = pbeta(u, alpha, beta_p),
        quantile = a + span * qbeta(ps, alpha, beta_p)
      )
    })
    out$pert <- pert_out

    # 2. Metalog (Keelin 2016) parity via R stats::uniroot
    metalog_M <- function(a, y) {
      t <- log(y / (1 - y))
      u <- y - 0.5
      k <- length(a)
      val <- a[1] + a[2] * t
      if (k >= 3) val <- val + a[3] * u * t
      if (k >= 4) val <- val + a[4] * u
      if (k >= 5) {
        for (j in 5:k) {
          if (j %% 2 == 1) val <- val + a[j] * (u ^ ((j - 1) %/% 2))
          else val <- val + a[j] * (u ^ ((j %/% 2) - 1)) * t
        }
      }
      val
    }
    metalog_q <- function(a, lo, hi, y) {
      m <- metalog_M(a, y)
      if (!is.null(lo) && !is.null(hi)) return((lo + hi * exp(m)) / (1 + exp(m)))
      if (!is.null(lo)) return(lo + exp(m))
      if (!is.null(hi)) return(hi - exp(-m))
      m
    }
    out$metalog <- lapply(data$metalog_cases, function(case) {
      a <- as.numeric(case$a)
      lo <- case$lower; hi <- case$upper
      ps <- as.numeric(case$ps)
      qs <- sapply(ps, function(p) metalog_q(a, lo, hi, p))
      cdfs <- sapply(qs, function(x) {
        uniroot(function(y) metalog_q(a, lo, hi, y) - x, c(1e-12, 1 - 1e-12), tol = 1e-14)$root
      })
      list(quantile = as.numeric(qs), cdf = as.numeric(cdfs))
    })

    # 3. mc_summary, mc_prob, and boot::boot SE check
    mat <- to_mat(data$mc_vu_matrix)
    probs <- as.numeric(data$mc_probs)
    lim <- as.numeric(data$mc_lim)
    stat_mat <- rbind(
      apply(mat, 2, mean),
      apply(mat, 2, sd),
      do.call(rbind, lapply(probs, function(p) apply(mat, 2, quantile, probs = p, type = 7, names = FALSE)))
    )
    out$mc_summary <- list(
      median = as.numeric(apply(stat_mat, 1, median)),
      mean = as.numeric(apply(stat_mat, 1, mean)),
      lower = as.numeric(apply(stat_mat, 1, quantile, probs = lim[1], type = 7, names = FALSE)),
      upper = as.numeric(apply(stat_mat, 1, quantile, probs = lim[2], type = 7, names = FALSE))
    )

    # boot::boot consistency check on epistemic means
    set.seed(2026)
    ep_means <- apply(mat, 2, mean)
    b_obj <- boot::boot(ep_means, statistic = function(d, idx) mean(d[idx]), R = 200)
    out$boot_epistemic_mean_t0 <- as.numeric(b_obj$t0)
    out$boot_epistemic_mean_se <- as.numeric(sd(b_obj$t))

    thr <- as.numeric(data$mc_prob_threshold)
    out$mc_prob <- list(
      gt = { d <- apply(mat > thr, 2, mean); list(mean = mean(d), median = median(d), lower = unname(quantile(d, lim[1], type = 7)), upper = unname(quantile(d, lim[2], type = 7))) },
      ge = { d <- apply(mat >= thr, 2, mean); list(mean = mean(d), median = median(d), lower = unname(quantile(d, lim[1], type = 7)), upper = unname(quantile(d, lim[2], type = 7))) },
      lt = { d <- apply(mat < thr, 2, mean); list(mean = mean(d), median = median(d), lower = unname(quantile(d, lim[1], type = 7)), upper = unname(quantile(d, lim[2], type = 7))) },
      le = { d <- apply(mat <= thr, 2, mean); list(mean = mean(d), median = median(d), lower = unname(quantile(d, lim[1], type = 7)), upper = unname(quantile(d, lim[2], type = 7))) }
    )

    # 4. tornado_variability (Spearman & Pearson) and tornado_uncertainty
    Y_t <- to_mat(data$tornado$Y)
    nsu <- ncol(Y_t)
    tv_out <- list()
    for (nm in names(data$tornado$X_v)) {
      X_t <- to_mat(data$tornado$X_v[[nm]])
      rs <- numeric(nsu)
      rp <- numeric(nsu)
      for (u in seq_len(nsu)) {
        xu <- if (ncol(X_t) == 1) X_t[, 1] else X_t[, u]
        yu <- Y_t[, u]
        rs[u] <- cor(xu, yu, method = "spearman")
        rp[u] <- cor(xu, yu, method = "pearson")
      }
      tv_out[[nm]] <- list(
        spearman_median = median(rs),
        spearman_mean = mean(rs),
        spearman_lower = unname(quantile(rs, lim[1], type = 7)),
        spearman_upper = unname(quantile(rs, lim[2], type = 7)),
        pearson_median = median(rp)
      )
    }
    out$tornado_variability <- tv_out

    y_u_mean <- apply(Y_t, 2, mean)
    tu_out <- list()
    for (nm in names(data$tornado$X_u)) {
      tu_out[[nm]] <- cor(as.numeric(data$tornado$X_u[[nm]]), y_u_mean, method = "spearman")
    }
    out$tornado_uncertainty <- tu_out

    # 5. mc_evsi importance-sampling weights & EVSI via R stats::dbinom / dnorm
    evsi_out <- list()
    for (lbl in names(data$mc_evsi)) {
      ev <- data$mc_evsi[[lbl]]
      Q <- to_mat(ev$Q)
      L_jl <- to_mat(ev$L)
      K <- nrow(L_jl); n <- ncol(L_jl)
      w <- rep(1 / n, n)
      v <- rep(1 / K, K)
      act_now <- max(as.numeric(Q %*% w))

      p_draws <- as.numeric(ev$param_draws)
      sim_d <- as.numeric(ev$sim_data)
      L_r <- matrix(0, nrow = K, ncol = n)
      if (ev$kind == "binomial") {
        n_tr <- as.integer(ev$n)
        for (k in seq_len(K)) L_r[k, ] <- dbinom(sim_d[k], size = n_tr, prob = p_draws, log = TRUE)
      } else {
        sd_obs <- as.numeric(ev$sd) / sqrt(as.numeric(ev$n))
        for (k in seq_len(K)) L_r[k, ] <- dnorm(sim_d[k], mean = p_draws, sd = sd_obs, log = TRUE)
      }

      norm_weights <- function(Lmat) {
        P <- matrix(0, nrow = nrow(Lmat), ncol = ncol(Lmat))
        for (k in seq_len(nrow(Lmat))) {
          lw <- Lmat[k, ] + log(w)
          m <- max(lw)
          pw <- exp(lw - m)
          P[k, ] <- pw / sum(pw)
        }
        P
      }
      pi_r <- norm_weights(L_r)
      pi_jl <- norm_weights(L_jl)
      max_w_diff <- max(abs(pi_r - pi_jl))
      ess <- 1 / rowSums(pi_r ^ 2)
      post_means <- pi_r %*% t(Q)
      a_star <- which.max(as.numeric(Q %*% w))
      gains <- apply(post_means, 1, max) - post_means[, a_star]
      evsi_val <- sum(v * gains)
      direct_val <- sum(v * apply(post_means, 1, max)) - act_now
      evsi_out[[lbl]] <- list(
        max_weight_diff = max_w_diff,
        evsi = evsi_val,
        direct_value = direct_val,
        enbs = as.numeric(ev$population) * evsi_val - as.numeric(ev$cost),
        minimum_ess = min(ess),
        median_ess = sort(ess)[(K + 1) %/% 2],
        mean_ess = sum(v * ess)
      )
    }
    out$mc_evsi <- evsi_out

    cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 16))
    """
    env = copy(ENV)
    if isdir(r_lib) && !haskey(env, "R_LIBS_USER")
        env["R_LIBS_USER"] = r_lib
    end
    cmd = addenv(`$r_exe -e $r_code $payload_path`, env)
    return JSON.parse(read(cmd, String))
end

function mat_to_rows(M::AbstractMatrix{<:Real})
    return [Float64[Float64(M[i, j]) for j in axes(M, 2)] for i in axes(M, 1)]
end

function main()
    rng = Xoshiro(2026)

    # 1. PERT / ModifiedPERT cases
    pert_dists = [
        PERT(0.1, 0.5, 0.9),
        PERT(0.05, 0.2, 0.8, 4.0),
        ModifiedPERT(10.0, 25.0, 80.0, 6.0),
    ]
    pert_cases = map(pert_dists) do d
        a, m, b, lam = Float64(d.a), Float64(d.m), Float64(d.b), Float64(d.λ)
        xs = collect(range(a + 0.05 * (b - a), b - 0.05 * (b - a); length = 7))
        ps = Float64[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
        return Dict{String, Any}(
            "a" => a, "m" => m, "b" => b, "lambda" => lam, "xs" => xs, "ps" => ps
        )
    end

    # 2. Metalog cases (unbounded, lower-bounded, doubly bounded)
    m_unb = fit_metalog([0.1, 0.5, 0.9], [10.0, 15.0, 24.0]).distribution
    m_semi = fit_metalog([0.1, 0.5, 0.9], [2.0, 5.0, 14.0]; lower = 0.0).distribution
    m_bnd = fit_metalog([0.1, 0.5, 0.9], [0.15, 0.42, 0.78]; lower = 0.0, upper = 1.0).distribution
    metalog_dists = [m_unb, m_semi, m_bnd]
    m_ps = Float64[0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    metalog_cases = map(metalog_dists) do md
        return Dict{String, Any}(
            "a" => collect(Float64, md.a),
            "lower" => isfinite(md.lower) ? md.lower : nothing,
            "upper" => isfinite(md.upper) ? md.upper : nothing,
            "ps" => m_ps,
        )
    end

    # 3. 2D-MC node for mc_summary & mc_prob
    mu_u = mc_stoc(PERT(1.0, 2.0, 3.5), :U; nsu = 40, rng = Xoshiro(101))
    sd_u = mc_stoc(PERT(0.3, 0.6, 1.1), :U; nsu = 40, rng = Xoshiro(102))
    x_vu = mc_stoc(Normal, :VU, mu_u, sd_u; nsv = 60, rng = Xoshiro(103))
    mc_probs = Float64[0.025, 0.25, 0.5, 0.75, 0.975]
    mc_lim = Float64[0.025, 0.975]
    mc_thr = 2.25
    jl_summary = mc_summary(x_vu; probs = mc_probs, lim = mc_lim, name = :risk)
    jl_probs = Dict(
        "gt" => mc_prob(x_vu, mc_thr; direction = :gt, lim = mc_lim),
        "ge" => mc_prob(x_vu, mc_thr; direction = :ge, lim = mc_lim),
        "lt" => mc_prob(x_vu, mc_thr; direction = :lt, lim = mc_lim),
        "le" => mc_prob(x_vu, mc_thr; direction = :le, lim = mc_lim),
    )

    # 4. Tornado variability & uncertainty
    v1 = mc_stoc(Normal(0.0, 1.0), :V; nsv = 60, rng = Xoshiro(201))
    # Include deliberate ties in v2 to verify exact tie-rank parity
    v2_raw = mc_stoc(Normal(0.0, 1.0), :V; nsv = 60, rng = Xoshiro(202))
    v2 = ExpertElicitation.mc_apply(x -> round(x; digits = 1), v2_raw)
    u1 = mc_stoc(PERT(0.2, 0.5, 0.8), :U; nsu = 40, rng = Xoshiro(203))
    u2 = mc_stoc(PERT(0.1, 0.3, 0.6), :U; nsu = 40, rng = Xoshiro(204))
    y_vu = 2.5 * u1 + 0.8 * u2 + 1.2 * v1 - 0.5 * v2 + 0.3 * x_vu
    mc_mod = MCModel(; v1, v2, x_vu, u1, u2, y_vu)
    jl_tv_s = tornado_variability(mc_mod, :y_vu; inputs = [:v1, :v2, :x_vu], method = :spearman, lim = mc_lim)
    jl_tv_p = tornado_variability(mc_mod, :y_vu; inputs = [:v1, :v2, :x_vu], method = :pearson, lim = mc_lim)
    jl_tu = tornado_uncertainty(mc_mod, :y_vu; inputs = [:u1, :u2], probs = Float64[], include_mean = true, method = :spearman)

    # 5. mc_evsi importance-sampling parity (BinomialStudy & NormalStudy)
    nsu_ev = 80
    nsv_ev = 30
    p_u = mc_stoc(Beta(4.0, 6.0), :U; nsu = nsu_ev, rng = Xoshiro(301))
    r_u = mc_stoc(Normal(0.5, 0.2), :U; nsu = nsu_ev, rng = Xoshiro(302))
    eps_v = mc_stoc(Normal(0.0, 0.1), :V; nsv = nsv_ev, rng = Xoshiro(303))
    mc_out = (;
        status_quo = 10.0 * p_u + 2.0 * r_u + eps_v,
        intervene = 20.0 * p_u + 4.0 * r_u - 5.0 + eps_v,
        intensive = 30.0 * p_u + 1.0 * r_u - 10.5 + eps_v,
    )
    u_nodes = (; p_estab = p_u, rate = r_u)
    dp = mc_decision_problem(mc_out, u_nodes; baseline = :status_quo)

    # Simulate study data explicitly so Julia, Python, and R evaluate the EXACT same datasets
    des_bin = BinomialStudy(:p_estab; n = 25)
    res_bin = mc_evsi(
        mc_out, u_nodes, des_bin;
        method = :importance_sampling, baseline = :status_quo,
        rng = Xoshiro(2026), cost = 0.25, population = 2.0
    )
    # Reconstruct exact simulated dataset values using the same seed derivation
    seed_bin = Int(mod(rand(Xoshiro(2026), UInt64), UInt64(typemax(Int) - 1)) + UInt64(1))
    rng_sim_bin = Xoshiro(seed_bin)
    bin_rows = [
        (; p_estab = dp.belief.draws.p_estab[i], rate = dp.belief.draws.rate[i])
            for i in 1:nsu_ev
    ]
    sim_bin = [DecisionAnalysis.simulate_study(rng_sim_bin, des_bin, θ).x1 for θ in bin_rows]

    des_norm = NormalStudy(:rate; n = 15, sd = 0.25)
    res_norm = mc_evsi(
        mc_out, u_nodes, des_norm;
        method = :importance_sampling, baseline = :status_quo,
        rng = Xoshiro(2027), cost = 0.1, population = 1.5
    )
    seed_norm = Int(mod(rand(Xoshiro(2027), UInt64), UInt64(typemax(Int) - 1)) + UInt64(1))
    rng_sim_norm = Xoshiro(seed_norm)
    sim_norm = [DecisionAnalysis.simulate_study(rng_sim_norm, des_norm, θ).xbar for θ in bin_rows]

    # 6. Conditional-quantile PCHIP parity
    c_xs = Float64[10.0, 18.0, 25.0, 32.0]
    c_judg = [
        QuantileJudgement([0.1, 0.5, 0.9], [0.15, 0.3, 0.48]; lower = 0.0, upper = 1.0),
        QuantileJudgement([0.1, 0.5, 0.9], [0.5, 0.72, 0.88]; lower = 0.0, upper = 1.0),
        QuantileJudgement([0.1, 0.5, 0.9], [0.4, 0.62, 0.82]; lower = 0.0, upper = 1.0),
        QuantileJudgement([0.1, 0.5, 0.9], [0.08, 0.2, 0.38]; lower = 0.0, upper = 1.0),
    ]
    c_mod = fit_conditional_quantiles(c_xs, c_judg; family = :pert, bounds = (0.0, 1.0))
    c_eval = collect(range(10.0, 32.0; length = 19))

    # 7. Transfer-bias bounded Beta parity
    sh_bnd = ProxyTransferShift(-0.22, 0.08; variance_inflation = 1.8, bounds = (0.0, 1.0))
    env_bnd = apply_transfer_bias(PERT(0.15, 0.35, 0.65), sh_bnd; n_grid = 5)
    d_tb_lo = env_bnd.lower::Beta
    tb_ps = Float64[0.05, 0.25, 0.5, 0.75, 0.95]

    payload = Dict{String, Any}(
        "pert_cases" => pert_cases,
        "metalog_cases" => metalog_cases,
        "mc_vu_matrix" => mat_to_rows(x_vu.data[:, :, 1]),
        "mc_probs" => mc_probs,
        "mc_lim" => mc_lim,
        "mc_prob_threshold" => mc_thr,
        "tornado" => Dict{String, Any}(
            "Y" => mat_to_rows(y_vu.data[:, :, 1]),
            "X_v" => Dict{String, Any}(
                "v1" => mat_to_rows(v1.data[:, :, 1]),
                "v2" => mat_to_rows(v2.data[:, :, 1]),
                "x_vu" => mat_to_rows(x_vu.data[:, :, 1]),
            ),
            "X_u" => Dict{String, Any}(
                "u1" => Float64[u1.data[1, u, 1] for u in 1:40],
                "u2" => Float64[u2.data[1, u, 1] for u in 1:40],
            ),
        ),
        "mc_evsi" => Dict{String, Any}(
            "binomial" => Dict{String, Any}(
                "kind" => "binomial",
                "n" => 25,
                "cost" => 0.25,
                "population" => 2.0,
                "Q" => mat_to_rows(dp.expected_utilities_by_u),
                "L" => mat_to_rows(res_bin.study.loglikelihood),
                "param_draws" => dp.belief.draws.p_estab,
                "sim_data" => sim_bin,
            ),
            "normal" => Dict{String, Any}(
                "kind" => "normal",
                "n" => 15,
                "sd" => 0.25,
                "cost" => 0.1,
                "population" => 1.5,
                "Q" => mat_to_rows(dp.expected_utilities_by_u),
                "L" => mat_to_rows(res_norm.study.loglikelihood),
                "param_draws" => dp.belief.draws.rate,
                "sim_data" => sim_norm,
            ),
        ),
        "pchip" => Dict{String, Any}(
            "xs" => c_mod.cond_vals,
            "ys" => c_mod.medians,
            "eval_x" => c_eval,
        ),
        "transfer_beta" => Dict{String, Any}(
            "alpha" => d_tb_lo.α,
            "beta" => d_tb_lo.β,
            "lower" => 0.0,
            "upper" => 1.0,
            "ps" => tb_ps,
        ),
    )

    mktempdir() do tmp
        payload_path = joinpath(tmp, "parity_payload.json")
        open(payload_path, "w") do io
            JSON.print(io, payload)
        end

        py = run_python_parity(payload_path)
        rr = run_r_parity(payload_path)

        max_err_py = 0.0
        max_err_r = 0.0

        @testset "Cross-language parity: Python scipy.stats & R stats/boot (< $TOL)" begin
            @testset "PERT / ModifiedPERT" begin
                for (i, d) in enumerate(pert_dists)
                    xs = pert_cases[i]["xs"]
                    ps = pert_cases[i]["ps"]
                    py_c = py["pert"][i]
                    r_c = rr["pert"][i]
                    for (jl_v, py_v, r_v) in (
                            (mean(d), Float64(py_c["mean"]), Float64(r_c["mean"])),
                            (var(d), Float64(py_c["var"]), Float64(r_c["var"])),
                        )
                        e_py = abs(jl_v - py_v)
                        e_r = abs(jl_v - r_v)
                        max_err_py = max(max_err_py, e_py)
                        max_err_r = max(max_err_r, e_r)
                        @test e_py < TOL
                        @test e_r < TOL
                    end
                    @test abs(skewness(d) - Float64(py_c["skewness"])) < TOL
                    @test abs(kurtosis(d) - Float64(py_c["kurtosis"])) < TOL
                    for (j, x) in enumerate(xs)
                        for (jl_v, py_v, r_v) in (
                                (pdf(d, x), Float64(py_c["pdf"][j]), Float64(r_c["pdf"][j])),
                                (logpdf(d, x), Float64(py_c["logpdf"][j]), Float64(r_c["logpdf"][j])),
                                (cdf(d, x), Float64(py_c["cdf"][j]), Float64(r_c["cdf"][j])),
                            )
                            max_err_py = max(max_err_py, abs(jl_v - py_v))
                            max_err_r = max(max_err_r, abs(jl_v - r_v))
                            @test abs(jl_v - py_v) < TOL
                            @test abs(jl_v - r_v) < TOL
                        end
                    end
                    for (j, p) in enumerate(ps)
                        q_jl = quantile(d, p)
                        max_err_py = max(max_err_py, abs(q_jl - Float64(py_c["quantile"][j])))
                        max_err_r = max(max_err_r, abs(q_jl - Float64(r_c["quantile"][j])))
                        @test abs(q_jl - Float64(py_c["quantile"][j])) < TOL
                        @test abs(q_jl - Float64(r_c["quantile"][j])) < TOL
                    end
                end
            end

            @testset "Metalog (unbounded, semi-bounded, bounded)" begin
                for (i, md) in enumerate(metalog_dists)
                    py_c = py["metalog"][i]
                    r_c = rr["metalog"][i]
                    for (j, p) in enumerate(m_ps)
                        q_jl = quantile(md, p)
                        pdf_jl = pdf(md, q_jl)
                        cdf_jl = cdf(md, q_jl)
                        max_err_py = max(max_err_py, abs(q_jl - Float64(py_c["quantile"][j])))
                        max_err_py = max(max_err_py, abs(pdf_jl - Float64(py_c["pdf"][j])))
                        max_err_py = max(max_err_py, abs(cdf_jl - Float64(py_c["cdf"][j])))
                        max_err_r = max(max_err_r, abs(q_jl - Float64(r_c["quantile"][j])))
                        max_err_r = max(max_err_r, abs(cdf_jl - Float64(r_c["cdf"][j])))
                        @test abs(q_jl - Float64(py_c["quantile"][j])) < TOL
                        @test abs(pdf_jl - Float64(py_c["pdf"][j])) < TOL
                        @test abs(cdf_jl - Float64(py_c["cdf"][j])) < TOL
                        @test abs(q_jl - Float64(r_c["quantile"][j])) < TOL
                        @test abs(cdf_jl - Float64(r_c["cdf"][j])) < TOL
                    end
                end
            end

            @testset "mc_summary & mc_prob (+ R boot check)" begin
                for fld in ("median", "mean", "lower", "upper")
                    jl_vec = getfield(jl_summary, Symbol(fld))
                    py_vec = Float64.(py["mc_summary"][fld])
                    r_vec = Float64.(rr["mc_summary"][fld])
                    e_py = maximum(abs.(jl_vec .- py_vec))
                    e_r = maximum(abs.(jl_vec .- r_vec))
                    max_err_py = max(max_err_py, e_py)
                    max_err_r = max(max_err_r, e_r)
                    @test e_py < TOL
                    @test e_r < TOL
                end
                # R boot::boot t0 matches epistemic mean of variability mean exactly
                e_boot = abs(jl_summary.mean[1] - Float64(rr["boot_epistemic_mean_t0"]))
                max_err_r = max(max_err_r, e_boot)
                @test e_boot < TOL
                @test Float64(rr["boot_epistemic_mean_se"]) > 0.0

                for dir in ("gt", "ge", "lt", "le")
                    jl_p = jl_probs[dir]
                    for fld in ("mean", "median", "lower", "upper")
                        jl_v = getproperty(jl_p, Symbol(fld))
                        py_v = Float64(py["mc_prob"][dir][fld])
                        r_v = Float64(rr["mc_prob"][dir][fld])
                        max_err_py = max(max_err_py, abs(jl_v - py_v))
                        max_err_r = max(max_err_r, abs(jl_v - r_v))
                        @test abs(jl_v - py_v) < TOL
                        @test abs(jl_v - r_v) < TOL
                    end
                end
            end

            @testset "tornado_variability & tornado_uncertainty" begin
                for (i, inp) in enumerate(jl_tv_s.inputs)
                    nm = String(inp)
                    py_v = py["tornado_variability"][nm]
                    r_v = rr["tornado_variability"][nm]
                    for (jl_val, k) in (
                            (jl_tv_s.median[i], "spearman_median"),
                            (jl_tv_s.mean[i], "spearman_mean"),
                            (jl_tv_s.lower[i], "spearman_lower"),
                            (jl_tv_s.upper[i], "spearman_upper"),
                        )
                        max_err_py = max(max_err_py, abs(jl_val - Float64(py_v[k])))
                        max_err_r = max(max_err_r, abs(jl_val - Float64(r_v[k])))
                        @test abs(jl_val - Float64(py_v[k])) < TOL
                        @test abs(jl_val - Float64(r_v[k])) < TOL
                    end
                end
                for (i, inp) in enumerate(jl_tv_p.inputs)
                    nm = String(inp)
                    @test abs(jl_tv_p.median[i] - Float64(py["tornado_variability"][nm]["pearson_median"])) < TOL
                    @test abs(jl_tv_p.median[i] - Float64(rr["tornado_variability"][nm]["pearson_median"])) < TOL
                end
                for (i, inp) in enumerate(jl_tu.inputs)
                    nm = String(inp)
                    jl_r = jl_tu.correlations[i, 1]
                    max_err_py = max(max_err_py, abs(jl_r - Float64(py["tornado_uncertainty"][nm])))
                    max_err_r = max(max_err_r, abs(jl_r - Float64(rr["tornado_uncertainty"][nm])))
                    @test abs(jl_r - Float64(py["tornado_uncertainty"][nm])) < TOL
                    @test abs(jl_r - Float64(rr["tornado_uncertainty"][nm])) < TOL
                end
            end

            @testset "mc_evsi importance weights, ESS & EVSI/ENBS" begin
                for (lbl, res) in (("binomial", res_bin), ("normal", res_norm))
                    py_e = py["mc_evsi"][lbl]
                    r_e = rr["mc_evsi"][lbl]
                    @test Float64(py_e["max_weight_diff"]) < TOL
                    @test Float64(r_e["max_weight_diff"]) < TOL
                    for (jl_v, k) in (
                            (Float64(res.evsi.value), "evsi"),
                            (Float64(res.evsi.details.direct_value), "direct_value"),
                            (Float64(res.enbs.value), "enbs"),
                            (Float64(res.evsi.details.minimum_ess), "minimum_ess"),
                            (Float64(res.evsi.details.median_ess), "median_ess"),
                            (Float64(res.evsi.details.mean_ess), "mean_ess"),
                        )
                        max_err_py = max(max_err_py, abs(jl_v - Float64(py_e[k])))
                        max_err_r = max(max_err_r, abs(jl_v - Float64(r_e[k])))
                        @test abs(jl_v - Float64(py_e[k])) < TOL
                        @test abs(jl_v - Float64(r_e[k])) < TOL
                    end
                end
            end

            @testset "Conditional-quantile PCHIP & Transfer-bias bounded Beta" begin
                py_pchip = Float64.(py["pchip"])
                jl_pchip = Float64[conditional_quantile(c_mod, x, 0.5) for x in c_eval]
                e_pchip = maximum(abs.(jl_pchip .- py_pchip))
                max_err_py = max(max_err_py, e_pchip)
                @test e_pchip < TOL

                py_tb = py["transfer_beta"]
                @test abs(mean(d_tb_lo) - Float64(py_tb["mean"])) < TOL
                @test abs(var(d_tb_lo) - Float64(py_tb["var"])) < TOL
                for (j, p) in enumerate(tb_ps)
                    @test abs(quantile(d_tb_lo, p) - Float64(py_tb["quantiles"][j])) < TOL
                end
            end
        end

        println("PARITY CHECK PASSED!")
        println("  Max absolute discrepancy vs Python scipy.stats/numpy: ", max_err_py)
        println("  Max absolute discrepancy vs R stats/boot:             ", max_err_r)
    end
    return nothing
end

main()
