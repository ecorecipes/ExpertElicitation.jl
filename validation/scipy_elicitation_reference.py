"""
Independent Python (NumPy/SciPy) cross-language validation reference generator for
ExpertElicitation.jl.

Generates `test/fixtures/validation/scipy_elicitation_reference.json` covering:
  1. Cooke's Classical Model (calibration, information, optimal alpha*, global & item DM,
     equal-weight DM, 3-quantile and 5-quantile protocols)
  2. Modified Beta-PERT closed-form moments, PDF, CDF, and quantiles
  3. IDEA four-step credible-interval rescaling (linear and log-odds; Hemming et al. 2018)
  4. Logarithmic pooling (exact exponential family + heterogeneous numerical quadrature)
     and inter-expert divergences (KL, Jensen-Shannon, Total Variation, 1-Wasserstein)
  5. Structured CPTs: Cain (2001), Henrion (1989) Noisy-OR, Diez (1993) Noisy-MAX,
     and Fenton, Neil & Caballero (2007) Truncated-Normal Ranked Nodes
  6. MCDA Swing, SMART, and SMARTER (ROC centroid) weights
"""

import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, stats


def bin_probs(probs):
    p = [probs[0]]
    for k in range(1, len(probs)):
        p.append(probs[k] - probs[k - 1])
    p.append(1.0 - probs[-1])
    return np.array(p, dtype=float)


def rel_info(s, p):
    acc = 0.0
    for sk, pk in zip(s, p):
        if sk > 0.0:
            acc += sk * math.log(sk / pk)
    return max(0.0, acc)


def cooke_calibration(s_emp, p_theor, M):
    ri = rel_info(s_emp, p_theor)
    df = len(p_theor) - 1
    return float(stats.chi2.sf(2.0 * M * ri, df))


def cooke_information(quantiles, lo, hi, probs):
    p = bin_probs(probs)
    z = [lo] + list(quantiles) + [hi]
    b = [(z[k + 1] - z[k]) / (hi - lo) for k in range(len(p))]
    return float(rel_info(p, b))


def pw_uniform_cdf(x, knots, cdf_knots):
    if x <= knots[0]:
        return 0.0
    if x >= knots[-1]:
        return 1.0
    idx = int(np.searchsorted(knots, x, side="right")) - 1
    idx = min(max(idx, 0), len(knots) - 2)
    t = (x - knots[idx]) / (knots[idx + 1] - knots[idx])
    return cdf_knots[idx] + t * (cdf_knots[idx + 1] - cdf_knots[idx])


def pool_piecewise_uniform(item_q, weights, lo, hi, probs):
    E, r = item_q.shape
    cdf_knots = [0.0] + list(probs) + [1.0]
    active = [e for e in range(E) if weights[e] > 0.0]
    knots_list = [[lo] + list(item_q[e, :]) + [hi] for e in active]
    grid = sorted(set([lo, hi] + [float(item_q[e, j]) for e in active for j in range(r)]))
    F_grid = []
    for xg in grid:
        acc = sum(weights[e] * pw_uniform_cdf(xg, knots_list[idx], cdf_knots)
                  for idx, e in enumerate(active))
        F_grid.append(min(1.0, max(0.0, acc)))
    F_grid[0] = 0.0
    F_grid[-1] = 1.0
    dm_q = []
    for pj in probs:
        k = next((i for i, fv in enumerate(F_grid) if fv >= pj), len(grid) - 1)
        if k == 0:
            dm_q.append(grid[0])
        elif F_grid[k] == F_grid[k - 1]:
            dm_q.append(grid[k - 1])
        else:
            t = (pj - F_grid[k - 1]) / (F_grid[k] - F_grid[k - 1])
            dm_q.append(grid[k - 1] + t * (grid[k] - grid[k - 1]))
    return dm_q


def run_cooke_reference(seed_reals, expert_seed_q, expert_target_q, probs, overshoot=0.10,
                        item_weights=False):
    E, M, r = expert_seed_q.shape
    T = expert_target_q.shape[1]
    p_bins = bin_probs(probs)

    seed_ranges = []
    for m in range(M):
        raw_lo = min(float(np.min(expert_seed_q[:, m, 0])), seed_reals[m])
        raw_hi = max(float(np.max(expert_seed_q[:, m, -1])), seed_reals[m])
        pad = overshoot * (raw_hi - raw_lo)
        seed_ranges.append((raw_lo - pad, raw_hi + pad))

    target_ranges = []
    for t in range(T):
        raw_lo = float(np.min(expert_target_q[:, t, 0]))
        raw_hi = float(np.max(expert_target_q[:, t, -1]))
        pad = overshoot * (raw_hi - raw_lo)
        target_ranges.append((raw_lo - pad, raw_hi + pad))

    cal = []
    info_seed_mat = np.zeros((E, M))
    info_target_mat = np.zeros((E, T))
    for e in range(E):
        counts = np.zeros(r + 1, dtype=float)
        for m in range(M):
            q = expert_seed_q[e, m, :]
            b_idx = int(np.searchsorted(q, seed_reals[m], side="left"))
            counts[b_idx] += 1.0
            info_seed_mat[e, m] = cooke_information(q, seed_ranges[m][0], seed_ranges[m][1], probs)
        cal.append(cooke_calibration(counts / M, p_bins, M))
        for t in range(T):
            info_target_mat[e, t] = cooke_information(
                expert_target_q[e, t, :], target_ranges[t][0], target_ranges[t][1], probs
            )
    cal = np.array(cal)
    info_seed = np.mean(info_seed_mat, axis=1)

    alphas = sorted(set([0.0] + [float(c) for c in cal if c > 0.0]))
    best = None
    for a in alphas:
        mask = cal >= a
        raw_g = np.where(mask, cal * info_seed, 0.0)
        if np.sum(raw_g) <= 0.0:
            continue
        w_g = raw_g / np.sum(raw_g)
        w_seed = np.zeros((M, E))
        valid = True
        for m in range(M):
            if item_weights:
                raw_m = np.where(mask, cal * info_seed_mat[:, m], 0.0)
                if np.sum(raw_m) <= 0.0:
                    valid = False
                    break
                w_seed[m, :] = raw_m / np.sum(raw_m)
            else:
                w_seed[m, :] = w_g
        if not valid:
            continue
        counts = np.zeros(r + 1, dtype=float)
        dm_sq = np.zeros((M, r))
        info_sum = 0.0
        for m in range(M):
            qm = pool_piecewise_uniform(
                expert_seed_q[:, m, :], w_seed[m, :], seed_ranges[m][0], seed_ranges[m][1], probs
            )
            dm_sq[m, :] = qm
            counts[int(np.searchsorted(qm, seed_reals[m], side="left"))] += 1.0
            info_sum += cooke_information(qm, seed_ranges[m][0], seed_ranges[m][1], probs)
        dm_cal = cooke_calibration(counts / M, p_bins, M)
        dm_info = info_sum / M
        dm_comb = dm_cal * dm_info
        if best is None or dm_comb > best["dm_combined"] + 1e-15:
            best = {
                "alpha_star": a,
                "global_weights": w_g.tolist(),
                "dm_calibration": dm_cal,
                "dm_information_seed": dm_info,
                "dm_combined": dm_comb,
                "dm_seed_quantiles": dm_sq.tolist(),
                "mask": mask,
                "w_g": w_g,
            }

    # Target quantiles for PW-DM
    dm_tq = np.zeros((T, r))
    for t in range(T):
        if item_weights:
            raw_t = np.where(best["mask"], cal * info_target_mat[:, t], 0.0)
            wt = raw_t / np.sum(raw_t) if np.sum(raw_t) > 0.0 else best["w_g"]
        else:
            wt = best["w_g"]
        dm_tq[t, :] = pool_piecewise_uniform(
            expert_target_q[:, t, :], wt, target_ranges[t][0], target_ranges[t][1], probs
        )

    # Equal-weight DM
    ew = np.full(E, 1.0 / E)
    ew_counts = np.zeros(r + 1, dtype=float)
    ew_info_sum = 0.0
    ew_sq = np.zeros((M, r))
    for m in range(M):
        qm = pool_piecewise_uniform(
            expert_seed_q[:, m, :], ew, seed_ranges[m][0], seed_ranges[m][1], probs
        )
        ew_sq[m, :] = qm
        ew_counts[int(np.searchsorted(qm, seed_reals[m], side="left"))] += 1.0
        ew_info_sum += cooke_information(qm, seed_ranges[m][0], seed_ranges[m][1], probs)
    ew_cal = cooke_calibration(ew_counts / M, p_bins, M)
    ew_info = ew_info_sum / M
    ew_tq = np.zeros((T, r))
    for t in range(T):
        ew_tq[t, :] = pool_piecewise_uniform(
            expert_target_q[:, t, :], ew, target_ranges[t][0], target_ranges[t][1], probs
        )

    return {
        "calibration": cal.tolist(),
        "information_seed": info_seed.tolist(),
        "alpha_star": best["alpha_star"],
        "global_weights": best["global_weights"],
        "dm_calibration": best["dm_calibration"],
        "dm_information_seed": best["dm_information_seed"],
        "dm_combined_score": best["dm_combined"],
        "dm_seed_quantiles": best["dm_seed_quantiles"],
        "dm_target_quantiles": dm_tq.tolist(),
        "ew_calibration": ew_cal,
        "ew_information_seed": ew_info,
        "ew_combined_score": ew_cal * ew_info,
        "ew_target_quantiles": ew_tq.tolist(),
        "seed_intrinsic_ranges": [list(rng) for rng in seed_ranges],
        "target_intrinsic_ranges": [list(rng) for rng in target_ranges],
    }


def build_cooke_cases():
    # 6 experts, 8 ecological seed questions, 2 target questions (3-quantile)
    seed_reals = [0.62, 14.5, 0.34, 85.0, 2.8, 0.78, 42.0, 0.19]
    probs3 = [0.05, 0.50, 0.95]
    # Well-calibrated experts (1, 2), moderately calibrated (3, 4), overconfident/biased (5, 6)
    e1_s = [[0.48, 0.60, 0.75], [10.0, 15.0, 21.0], [0.22, 0.35, 0.50], [65.0, 82.0, 105.0],
            [2.0, 2.9, 3.8], [0.64, 0.77, 0.89], [30.0, 44.0, 58.0], [0.11, 0.20, 0.31]]
    e2_s = [[0.45, 0.63, 0.78], [9.5, 14.2, 20.5], [0.20, 0.33, 0.48], [68.0, 86.0, 108.0],
            [1.9, 2.7, 3.7], [0.66, 0.79, 0.90], [31.0, 41.0, 55.0], [0.12, 0.18, 0.29]]
    e3_s = [[0.35, 0.55, 0.82], [6.0, 13.0, 26.0], [0.15, 0.30, 0.60], [50.0, 78.0, 120.0],
            [1.2, 2.5, 4.6], [0.52, 0.72, 0.93], [20.0, 38.0, 68.0], [0.06, 0.17, 0.40]]
    e4_s = [[0.50, 0.66, 0.80], [11.0, 16.5, 23.0], [0.25, 0.40, 0.55], [70.0, 90.0, 112.0],
            [2.2, 3.1, 4.1], [0.68, 0.81, 0.91], [34.0, 46.0, 62.0], [0.14, 0.23, 0.34]]
    e5_s = [[0.70, 0.76, 0.82], [18.0, 21.0, 24.0], [0.45, 0.52, 0.59], [95.0, 104.0, 112.0],
            [3.4, 3.9, 4.4], [0.82, 0.87, 0.91], [50.0, 56.0, 62.0], [0.28, 0.33, 0.38]]
    e6_s = [[0.58, 0.61, 0.64], [13.5, 14.2, 15.0], [0.30, 0.32, 0.35], [80.0, 83.0, 86.0],
            [2.6, 2.75, 2.9], [0.74, 0.76, 0.79], [39.0, 41.0, 43.0], [0.16, 0.18, 0.20]]
    e1_t = [[0.22, 0.36, 0.52], [120.0, 165.0, 220.0]]
    e2_t = [[0.24, 0.38, 0.55], [115.0, 160.0, 215.0]]
    e3_t = [[0.10, 0.32, 0.65], [80.0, 150.0, 260.0]]
    e4_t = [[0.28, 0.42, 0.58], [130.0, 175.0, 235.0]]
    e5_t = [[0.55, 0.62, 0.70], [210.0, 235.0, 260.0]]
    e6_t = [[0.33, 0.35, 0.37], [155.0, 162.0, 169.0]]

    seed_q = np.array([e1_s, e2_s, e3_s, e4_s, e5_s, e6_s], dtype=float)
    target_q = np.array([e1_t, e2_t, e3_t, e4_t, e5_t, e6_t], dtype=float)

    res_global = run_cooke_reference(seed_reals, seed_q, target_q, probs3, 0.10, False)
    res_item = run_cooke_reference(seed_reals, seed_q, target_q, probs3, 0.10, True)

    # Also 5-quantile case (4 experts, 5 seeds)
    probs5 = [0.05, 0.25, 0.50, 0.75, 0.95]
    sr5 = [10.2, 0.55, 4.1, 28.0, 0.81]
    sq5 = np.array([
        [[6.0, 8.5, 10.0, 12.0, 15.0], [0.35, 0.48, 0.56, 0.65, 0.78],
         [2.5, 3.4, 4.2, 5.0, 6.2], [18.0, 24.0, 29.0, 34.0, 42.0],
         [0.62, 0.72, 0.80, 0.87, 0.94]],
        [[5.0, 8.0, 10.5, 13.0, 17.0], [0.30, 0.45, 0.54, 0.66, 0.82],
         [2.2, 3.2, 4.0, 5.1, 6.5], [16.0, 22.0, 27.5, 33.0, 44.0],
         [0.60, 0.71, 0.79, 0.88, 0.95]],
        [[8.5, 9.5, 10.1, 10.8, 11.5], [0.48, 0.52, 0.55, 0.58, 0.62],
         [3.5, 3.8, 4.0, 4.3, 4.6], [25.0, 27.0, 28.5, 30.0, 31.5],
         [0.75, 0.78, 0.81, 0.84, 0.87]],
        [[11.0, 13.0, 15.0, 17.0, 19.0], [0.60, 0.68, 0.75, 0.82, 0.89],
         [4.5, 5.2, 6.0, 6.8, 7.6], [32.0, 36.0, 40.0, 44.0, 48.0],
         [0.83, 0.87, 0.90, 0.93, 0.96]],
    ], dtype=float)
    tq5 = np.array([
        [[0.20, 0.35, 0.48, 0.62, 0.78]],
        [[0.18, 0.32, 0.45, 0.60, 0.76]],
        [[0.40, 0.44, 0.47, 0.50, 0.54]],
        [[0.55, 0.62, 0.68, 0.74, 0.82]],
    ], dtype=float)
    res_5q = run_cooke_reference(sr5, sq5, tq5, probs5, 0.10, False)

    return {
        "three_quantile": {
            "probs": probs3,
            "overshoot": 0.10,
            "seed_realizations": seed_reals,
            "expert_seed_quantiles": seed_q.tolist(),
            "expert_target_quantiles": target_q.tolist(),
            "global_weight": res_global,
            "item_weight": res_item,
        },
        "five_quantile": {
            "probs": probs5,
            "overshoot": 0.10,
            "seed_realizations": sr5,
            "expert_seed_quantiles": sq5.tolist(),
            "expert_target_quantiles": tq5.tolist(),
            "global_weight": res_5q,
        },
    }


def build_pert_cases():
    cases = []
    specs = [(0.0, 0.3, 1.0, 4.0), (10.0, 18.0, 40.0, 4.0), (5.0, 12.0, 25.0, 6.0),
             (0.0, 0.0, 10.0, 4.0)]
    for a, m, b, lam in specs:
        alpha = 1.0 + lam * (m - a) / (b - a)
        beta = 1.0 + lam * (b - m) / (b - a)
        rv = stats.beta(alpha, beta, loc=a, scale=b - a)
        xs = [a + 0.25 * (b - a), a + 0.5 * (b - a), a + 0.75 * (b - a)]
        qs = [0.1, 0.5, 0.9]
        cases.append({
            "min": a, "mode": m, "max": b, "lambda": lam,
            "shape1": alpha, "shape2": beta,
            "mean": float(rv.mean()), "variance": float(rv.var()),
            "x_eval": xs, "pdf": [float(rv.pdf(x)) for x in xs],
            "cdf": [float(rv.cdf(x)) for x in xs],
            "q_eval": qs, "quantile": [float(rv.ppf(q)) for q in qs],
        })
    return cases


def build_idea_cases():
    def logit(u):
        return math.log(u / (1.0 - u))

    def expit(z):
        return 1.0 / (1.0 + math.exp(-z))

    cases = []
    # Linear unbounded, linear clamped to [0, 1], and logit on (0, 1)
    lin_specs = [
        (0.20, 0.60, 0.35, 0.60, 0.80, -math.inf, math.inf),
        (0.10, 0.85, 0.25, 0.50, 0.90, 0.0, 1.0),
        (12.0, 28.0, 18.0, 0.90, 0.80, 0.0, math.inf),
    ]
    for lo, hi, best, conf, tgt, lb, ub in lin_specs:
        ratio = tgt / conf
        adj_lo = max(lb, best - (best - lo) * ratio)
        adj_hi = min(ub, best + (hi - best) * ratio)
        cases.append({
            "scale": "linear", "low": lo, "high": hi, "best": best,
            "confidence": conf, "target": tgt,
            "lower": None if math.isinf(lb) else lb,
            "upper": None if math.isinf(ub) else ub,
            "rescaled_low": adj_lo, "rescaled_best": best, "rescaled_high": adj_hi,
        })

    logit_specs = [
        (0.15, 0.55, 0.30, 0.50, 0.80, 0.0, 1.0),
        (0.60, 0.92, 0.80, 0.65, 0.90, 0.0, 1.0),
    ]
    for lo, hi, best, conf, tgt, lb, ub in logit_specs:
        ratio = tgt / conf
        zl, zb, zh = logit((lo - lb) / (ub - lb)), logit((best - lb) / (ub - lb)), logit((hi - lb) / (ub - lb))
        adj_lo = lb + (ub - lb) * expit(zb - (zb - zl) * ratio)
        adj_hi = lb + (ub - lb) * expit(zb + (zh - zb) * ratio)
        cases.append({
            "scale": "logit", "low": lo, "high": hi, "best": best,
            "confidence": conf, "target": tgt, "lower": lb, "upper": ub,
            "rescaled_low": adj_lo, "rescaled_best": best, "rescaled_high": adj_hi,
        })
    return cases


def build_pooling_and_divergences():
    # Heterogeneous log pool: Gamma(shape=4, scale=2) and LogNormal(mu=1.8, sigma=0.4) with w=[0.6, 0.4]
    d1 = stats.gamma(a=4.0, scale=2.0)
    d2 = stats.lognorm(s=0.4, scale=math.exp(1.8))
    w = [0.6, 0.4]

    def unnorm(x):
        return (d1.pdf(x) ** w[0]) * (d2.pdf(x) ** w[1])

    Z, _ = integrate.quad(unnorm, 0.0, np.inf, limit=200, epsabs=1e-13, epsrel=1e-12)
    mean_lp, _ = integrate.quad(lambda x: x * unnorm(x) / Z, 0.0, np.inf, limit=200, epsabs=1e-13, epsrel=1e-12)
    m2_lp, _ = integrate.quad(lambda x: (x - mean_lp) ** 2 * unnorm(x) / Z, 0.0, np.inf, limit=200, epsabs=1e-13, epsrel=1e-12)
    x_eval = [3.0, 5.0, 7.0, 10.0, 14.0]
    pdf_eval = [float(unnorm(x) / Z) for x in x_eval]
    cdf_eval = [float(integrate.quad(lambda t: unnorm(t) / Z, 0.0, x, limit=200)[0]) for x in x_eval]

    # Divergences between Normal(2.0, 1.0) and Normal(3.5, 1.5)
    n1 = stats.norm(loc=2.0, scale=1.0)
    n2 = stats.norm(loc=3.5, scale=1.5)
    kl_12 = math.log(1.5 / 1.0) + (1.0 ** 2 + (2.0 - 3.5) ** 2) / (2.0 * 1.5 ** 2) - 0.5
    tv_12, _ = integrate.quad(lambda x: 0.5 * abs(n1.pdf(x) - n2.pdf(x)), -20.0, 25.0, limit=200)
    js_12, _ = integrate.quad(
        lambda x: (
            0.5 * n1.pdf(x) * math.log(n1.pdf(x) / (0.5 * (n1.pdf(x) + n2.pdf(x))))
            + 0.5 * n2.pdf(x) * math.log(n2.pdf(x) / (0.5 * (n1.pdf(x) + n2.pdf(x))))
        ) if (n1.pdf(x) > 1e-300 and n2.pdf(x) > 1e-300) else 0.0,
        -15.0, 20.0, limit=200
    )
    # Exact analytical W1 for Normal(mu1, s1) vs Normal(mu2, s2): E[|(mu2-mu1) + (s2-s1)Z|]
    # Also verified against scipy.integrate.quad on the x-domain with crossing point at x = -1.0
    a_w, b_w = 3.5 - 2.0, 1.5 - 1.0
    w1_12, _ = integrate.quad(
        lambda x: abs(n1.cdf(x) - n2.cdf(x)), -20.0, 25.0, points=[-1.0], limit=200,
        epsabs=1e-13, epsrel=1e-12
    )
    w1_exact = b_w * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * (a_w / b_w) ** 2) + a_w * (
        1.0 - 2.0 * stats.norm.cdf(-a_w / b_w)
    )
    assert abs(w1_12 - w1_exact) < 1e-12

    # Divergences between Beta(2, 5) and Beta(4, 3)
    b1 = stats.beta(2.0, 5.0)
    b2 = stats.beta(4.0, 3.0)
    b_kl, _ = integrate.quad(lambda x: b1.pdf(x) * math.log(b1.pdf(x) / b2.pdf(x)), 0.0, 1.0, limit=200)
    b_tv, _ = integrate.quad(lambda x: 0.5 * abs(b1.pdf(x) - b2.pdf(x)), 0.0, 1.0, limit=200)
    b_js, _ = integrate.quad(
        lambda x: 0.5 * b1.pdf(x) * math.log(b1.pdf(x) / (0.5 * (b1.pdf(x) + b2.pdf(x))))
        + 0.5 * b2.pdf(x) * math.log(b2.pdf(x) / (0.5 * (b1.pdf(x) + b2.pdf(x)))),
        1e-12, 1.0 - 1e-12, limit=200
    )
    b_w1, _ = integrate.quad(lambda u: abs(b1.ppf(u) - b2.ppf(u)), 0.0, 1.0, limit=200)

    return {
        "heterogeneous_log_pool": {
            "logZ": math.log(Z), "mean": mean_lp, "variance": m2_lp,
            "x_eval": x_eval, "pdf": pdf_eval, "cdf": cdf_eval,
        },
        "normal_divergences": {"kl": kl_12, "js": js_12, "tv": tv_12, "wasserstein": w1_12},
        "beta_divergences": {"kl": b_kl, "js": b_js, "tv": b_tv, "wasserstein": b_w1},
    }


def build_cpt_cases():
    # 1. Noisy-OR (3 parents, inhibitors [0.2, 0.5, 0.7], leak=0.05)
    q = [0.2, 0.5, 0.7]
    leak = 0.05
    nor = np.zeros((2, 2, 2, 2))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                p0 = (1.0 - leak) * (q[0] if i == 1 else 1.0) * (q[1] if j == 1 else 1.0) * (q[2] if k == 1 else 1.0)
                nor[i, j, k, 0] = p0
                nor[i, j, k, 1] = 1.0 - p0

    # 2. Noisy-MAX (2 parents, 3 states each -> 3-state child, with leak)
    p1 = np.array([[1.0, 0.0, 0.0], [0.4, 0.5, 0.1], [0.1, 0.3, 0.6]])
    p2 = np.array([[1.0, 0.0, 0.0], [0.5, 0.4, 0.1], [0.2, 0.3, 0.5]])
    lk = np.array([0.85, 0.12, 0.03])
    F1, F2, Flk = np.cumsum(p1, axis=1), np.cumsum(p2, axis=1), np.cumsum(lk)
    nmax = np.zeros((3, 3, 3))
    for i in range(3):
        for j in range(3):
            F = Flk * F1[i] * F2[j]
            F[-1] = 1.0
            nmax[i, j, 0] = F[0]
            nmax[i, j, 1] = F[1] - F[0]
            nmax[i, j, 2] = F[2] - F[1]

    # 3. Ranked-node CPTs (Fenton, Neil & Caballero 2007) for all 4 function types
    w = [3.0, 1.0]
    ms = [3, 3]
    C = 3
    var = 0.04
    sigma = math.sqrt(var)
    ranked_tables = {}
    for ftype in ("wmean", "wmin", "wmax", "mixminmax"):
        tab = np.zeros((3, 3, 3))
        for i in range(3):
            for j in range(3):
                xs = [(i + 0.5) / 3.0, (j + 0.5) / 3.0]
                if ftype == "wmean":
                    mu = (w[0] * xs[0] + w[1] * xs[1]) / (w[0] + w[1])
                elif ftype == "wmin":
                    mu = min((w[0] * xs[0] + xs[1]) / (w[0] + 1.0),
                             (w[1] * xs[1] + xs[0]) / (w[1] + 1.0))
                elif ftype == "wmax":
                    mu = max((w[0] * xs[0] + xs[1]) / (w[0] + 1.0),
                             (w[1] * xs[1] + xs[0]) / (w[1] + 1.0))
                else:
                    mu = (2.0 * min(xs) + 1.0 * max(xs)) / 3.0
                a_t, b_t = (0.0 - mu) / sigma, (1.0 - mu) / sigma
                rv = stats.truncnorm(a_t, b_t, loc=mu, scale=sigma)
                edges = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
                for c in range(C):
                    tab[i, j, c] = float(rv.cdf(edges[c + 1]) - rv.cdf(edges[c]))
        ranked_tables[ftype] = tab.tolist()

    # 4. Cain (2001) exact additive 3-parent binary case (d1+d2+d3 == best-worst)
    # best = [0.9, 0.1], worst = [0.1, 0.9], single-worst drops d = [0.4, 0.25, 0.15] -> sum 0.8
    cain_additive_expected = np.zeros((2, 2, 2, 2))
    d = [0.40, 0.25, 0.15]
    for i in range(2):
        for j in range(2):
            for k in range(2):
                p_good = 0.90 - i * d[0] - j * d[1] - k * d[2]
                cain_additive_expected[i, j, k, 0] = p_good
                cain_additive_expected[i, j, k, 1] = 1.0 - p_good

    return {
        "noisy_or": {"inhibitor_probs": q, "leak": leak, "table": nor.tolist()},
        "noisy_max": {
            "parent_cpts": [p1.tolist(), p2.tolist()],
            "leak_dist": lk.tolist(),
            "table": nmax.tolist(),
        },
        "ranked_nodes": {
            "parent_weights": w, "parent_n_states": ms, "child_n_states": C,
            "variance": var, "w_min": 2.0, "w_max": 1.0,
            "tables": ranked_tables,
        },
        "cain_additive": {
            "anchor_best": [0.90, 0.10],
            "anchor_worst": [0.10, 0.90],
            "single_step_worst": [[0.50, 0.50], [0.65, 0.35], [0.75, 0.25]],
            "table": cain_additive_expected.tolist(),
        },
    }


def build_mcda_cases():
    swing_scores = [100.0, 75.0, 45.0, 20.0]
    swing_w = [s / sum(swing_scores) for s in swing_scores]

    def roc(K):
        return [sum(1.0 / j for j in range(k, K + 1)) / K for k in range(1, K + 1)]

    # Tied ranks: [1, 2, 2, 4] -> positions 2 and 3 share mean(roc4[1], roc4[2])
    r4 = roc(4)
    tied_w = [r4[0], 0.5 * (r4[1] + r4[2]), 0.5 * (r4[1] + r4[2]), r4[3]]

    return {
        "swing": {"scores": swing_scores, "weights": swing_w},
        "smarter_roc": {"k3": roc(3), "k4": r4, "k5": roc(5), "k6": roc(6)},
        "smarter_tied_1_2_2_4": tied_w,
    }


def main():
    out_dir = Path(__file__).resolve().parent.parent / "test" / "fixtures" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "provenance": {
            "python_version": ".".join(map(str, __import__("sys").version_info[:3])),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "script": "validation/scipy_elicitation_reference.py",
        },
        "cooke": build_cooke_cases(),
        "beta_pert": build_pert_cases(),
        "idea_four_step": build_idea_cases(),
        "pooling_and_divergences": build_pooling_and_divergences(),
        "cpts": build_cpt_cases(),
        "mcda": build_mcda_cases(),
    }
    out_path = out_dir / "scipy_elicitation_reference.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote Python validation fixture to {out_path}")


if __name__ == "__main__":
    main()
