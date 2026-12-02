@testset "Algebraic and categorical laws" begin
    # ------------------------------------------------------------------
    # Law 1: Exact External Bayesianity of LogarithmicPool vs Non-EB of LinearPool
    # ------------------------------------------------------------------
    # Homogeneous Beta panel + Binomial likelihood (y = 7 successes out of n = 10)
    betas = [Beta(2.0, 6.0), Beta(5.0, 3.0), Beta(3.5, 4.5)]
    w = [0.45, 0.35, 0.2]
    ll_binom = x -> 7.0 * log(x) + 3.0 * log(1.0 - x)

    # Path A: Pool first -> then Bayes update
    log_then_upd = bayesian_update(pool_experts(betas, w; method = :logarithmic), ll_binom)
    # Path B: Bayes update each expert -> then pool
    upd_experts = [bayesian_update(b, ll_binom) for b in betas]
    upd_then_log = pool_experts(upd_experts, w; method = :logarithmic)

    for x in (0.15, 0.3, 0.45, 0.6, 0.75, 0.85)
        @test isapprox(pdf(log_then_upd, x), pdf(upd_then_log, x); atol = 1.0e-8)
        @test isapprox(cdf(log_then_upd, x), cdf(upd_then_log, x); atol = 1.0e-8)
    end
    @test isapprox(mean(log_then_upd), mean(upd_then_log); atol = 1.0e-8)
    @test isapprox(var(log_then_upd), var(upd_then_log); atol = 1.0e-8)

    # Also verify exact external Bayesianity on a HETEROGENEOUS panel (Gamma + LogNormal)
    het_dists = [Gamma(4.0, 2.0), LogNormal(1.8, 0.45)]
    w_het = [0.6, 0.4]
    ll_pois = x -> 9.0 * log(x) - 1.2 * x
    het_pool_upd = bayesian_update(
        pool_experts(het_dists, w_het; method = :logarithmic),
        ll_pois
    )
    het_upd_pool = pool_experts(
        [bayesian_update(d, ll_pois) for d in het_dists], w_het;
        method = :logarithmic
    )
    @test isapprox(mean(het_pool_upd), mean(het_upd_pool); atol = 1.0e-7)
    @test isapprox(var(het_pool_upd), var(het_upd_pool); atol = 1.0e-6)
    @test distribution_divergence(het_pool_upd, het_upd_pool; metric = :tv) < 1.0e-7

    # LinearPool is strictly NOT externally Bayesian when experts disagree!
    lin_then_upd = bayesian_update(pool_experts(betas, w; method = :linear), ll_binom)
    upd_then_lin = pool_experts(upd_experts, w; method = :linear)
    @test abs(mean(lin_then_upd) - mean(upd_then_lin)) > 0.01
    @test distribution_divergence(lin_then_upd, upd_then_lin; metric = :tv) > 0.05

    # ------------------------------------------------------------------
    # Law 2: Convex Barycentre Laws & Between-Expert Variance Convexity
    # ------------------------------------------------------------------
    d_same = Gamma(4.0, 1.5)
    # Idempotence of all three pooling operators
    for m in (:linear, :logarithmic, :median)
        p_id = pool_experts([d_same, d_same, d_same], [0.2, 0.5, 0.3]; method = m)
        @test isapprox(mean(p_id), mean(d_same); atol = 1.0e-8)
        @test isapprox(var(p_id), var(d_same); atol = 1.0e-8)
        @test isapprox(quantile(p_id, 0.7), quantile(d_same, 0.7); atol = 1.0e-8)
    end
    # Zero-weight irrelevance
    p_drop = pool_experts(
        [Normal(1.0, 1.0), Normal(2.0, 1.0), Normal(100.0, 5.0)],
        [0.6, 0.4, 0.0]; method = :linear
    )
    p_two = pool_experts([Normal(1.0, 1.0), Normal(2.0, 1.0)], [0.6, 0.4]; method = :linear)
    @test isapprox(mean(p_drop), mean(p_two); atol = 1.0e-14)
    @test isapprox(var(p_drop), var(p_two); atol = 1.0e-14)
    # Monotonicity of between-expert variance under mean separation
    vd_close = variance_decomposition(LinearPool([Normal(0.0, 1.0), Normal(1.0, 1.0)]))
    vd_far = variance_decomposition(LinearPool([Normal(0.0, 1.0), Normal(4.0, 1.0)]))
    @test vd_far.between > vd_close.between > 0.0
    @test isapprox(vd_close.within, vd_far.within; atol = 1.0e-14)

    # ------------------------------------------------------------------
    # Law 3: AHP Reciprocal Groupoid & 1-Cocycle Homomorphism
    # ------------------------------------------------------------------
    rng = Xoshiro(2026)
    for n in (3, 4, 5, 6)
        # Positive 1-cocycle A_ij = w_i / w_j -> A_ij * A_jk == A_ik
        w_rand = rand(rng, n) .+ 0.1
        w_rand ./= sum(w_rand)
        A = [w_rand[i] / w_rand[j] for i in 1:n, j in 1:n]
        r_e = ahp_weights(A; method = :eigenvector)
        r_g = ahp_weights(A; method = :geometric)
        @test maximum(abs.(r_e.weights .- r_g.weights)) < 1.0e-13
        @test maximum(abs.(r_e.weights .- w_rand)) < 1.0e-13
        @test r_e.cr < 1.0e-13
    end
    # Perturbing one reciprocal entry breaks the 1-cocycle and gives strictly positive CR
    A_c = [1.0 2.0 4.0; 0.5 1.0 2.0; 0.25 0.5 1.0]
    A_p = copy(A_c)
    A_p[1, 3] = 7.0
    A_p[3, 1] = 1.0 / 7.0
    @test ahp_weights(A_c).cr < 1.0e-13
    @test ahp_weights(A_p).cr > 0.0

    # AIJ geometric mean preserves exact reciprocity A[i,j] * A[j,i] == 1
    A_list = [A_c, A_p]
    g = ahp_group_weights(A_list; aggregation = :aij, expert_weights = [0.3, 0.7])
    for i in 1:3, j in 1:3
        @test isapprox(
            g.aggregated_matrix[i, j] * g.aggregated_matrix[j, i], 1.0;
            atol = 1.0e-14
        )
    end

    # ------------------------------------------------------------------
    # Law 4: Noisy-OR & Noisy-MAX Commutative Monoid Homomorphism
    # ------------------------------------------------------------------
    q_vec = [0.15, 0.45, 0.75]
    perm = [3, 1, 2]
    nor1 = noisy_or_cpt(q_vec; leak = 0.08)
    nor2 = noisy_or_cpt(q_vec[perm]; leak = 0.08)
    # Permuting parents permutes CPT axes identically
    @test isapprox(permutedims(nor1.table, (3, 1, 2, 4)), nor2.table; atol = 1.0e-14)
    # Monoid identity: adding a dummy parent with inhibitor q = 1.0 changes nothing
    nor_id = noisy_or_cpt(vcat(q_vec, 1.0); leak = 0.08)
    @test isapprox(nor_id.table[:, :, :, 1, :], nor1.table; atol = 1.0e-14)
    @test isapprox(nor_id.table[:, :, :, 2, :], nor1.table; atol = 1.0e-14)

    # Noisy-MAX permutation invariance
    m1 = [1.0 0.0 0.0; 0.4 0.5 0.1; 0.1 0.3 0.6]
    m2 = [1.0 0.0 0.0; 0.6 0.3 0.1]
    nm1 = noisy_max_cpt([m1, m2]; leak_dist = [0.9, 0.07, 0.03])
    nm2 = noisy_max_cpt([m2, m1]; leak_dist = [0.9, 0.07, 0.03])
    @test isapprox(permutedims(nm1.table, (2, 1, 3)), nm2.table; atol = 1.0e-14)

    # Cain CPT parent permutation symmetry
    c1 = cain_cpt(
        [[:h, :l], [:h, :m, :l], [:h, :l]], [:good, :bad],
        [0.9, 0.1], [0.1, 0.9],
        [[0.55, 0.45], [[0.75, 0.25], [0.5, 0.5]], [0.7, 0.3]]
    )
    c2 = cain_cpt(
        [[:h, :l], [:h, :l], [:h, :m, :l]], [:good, :bad],
        [0.9, 0.1], [0.1, 0.9],
        [[0.7, 0.3], [0.55, 0.45], [[0.75, 0.25], [0.5, 0.5]]]
    )
    @test isapprox(permutedims(c1.table, (3, 1, 2, 4)), c2.table; atol = 1.0e-14)

    # ------------------------------------------------------------------
    # Law 5: Cooke Proper Scoring & Information Positivity
    # ------------------------------------------------------------------
    p_theor = [0.05, 0.45, 0.45, 0.05]
    for s_trial in (
            [0.05, 0.45, 0.45, 0.05], [0.1, 0.4, 0.4, 0.1],
            [0.25, 0.25, 0.25, 0.25], [0.0, 0.5, 0.5, 0.0],
        )
        c = cooke_calibration_score(s_trial, p_theor, 12)
        @test 0.0 <= c <= 1.0
    end
    @test isapprox(cooke_calibration_score(p_theor, p_theor, 12), 1.0; atol = 1.0e-15)
    # Relative information >= 0 with equality iff uniform on intrinsic range
    @test isapprox(
        cooke_information_score(
            [
                10.0 + 0.05 * 80.0, 10.0 + 0.5 * 80.0,
                10.0 + 0.95 * 80.0,
            ], 10.0, 90.0
        ), 0.0;
        atol = 1.0e-14
    )
    # Strictly nested credible intervals have strictly higher information
    i1 = cooke_information_score([25.0, 50.0, 75.0], 0.0, 100.0)
    i2 = cooke_information_score([35.0, 50.0, 65.0], 0.0, 100.0)
    i3 = cooke_information_score([45.0, 50.0, 55.0], 0.0, 100.0)
    @test 0.0 < i1 < i2 < i3

    # ------------------------------------------------------------------
    # Law 6: Divergence & Metric Axioms (TV, JS, Wasserstein-1)
    # ------------------------------------------------------------------
    da, db, dc = Normal(0.0, 1.0), Normal(1.0, 1.2), Normal(2.5, 0.9)
    for m in (:tv, :wasserstein)
        dab = distribution_divergence(da, db; metric = m)
        dbc = distribution_divergence(db, dc; metric = m)
        dac = distribution_divergence(da, dc; metric = m)
        @test distribution_divergence(da, da; metric = m) < 1.0e-12
        @test isapprox(dab, distribution_divergence(db, da; metric = m); atol = 1.0e-10)
        @test dac <= dab + dbc + 1.0e-8  # triangle inequality
    end
    js_ab = distribution_divergence(da, db; metric = :js)
    @test 0.0 < js_ab <= log(2.0) + 1.0e-12
    @test isapprox(js_ab, distribution_divergence(db, da; metric = :js); atol = 1.0e-10)
end
