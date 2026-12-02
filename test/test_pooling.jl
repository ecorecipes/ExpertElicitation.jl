@testset "Opinion pooling, variance decomposition, Bayesian updating, and divergences" begin
    d1 = Normal(2.0, 1.0)
    d2 = Normal(4.0, 1.5)
    d3 = Normal(3.0, 0.8)
    w = [0.5, 0.3, 0.2]

    # 1. LinearPool exact moments, CDF, quantile inversion, Law of Total Variance
    lp = pool_experts([d1, d2, d3], w; method = :linear, expert_names = [:e1, :e2, :e3])
    @test lp isa LinearPool
    vd = variance_decomposition(lp)
    exp_mean = 0.5 * 2.0 + 0.3 * 4.0 + 0.2 * 3.0
    exp_within = 0.5 * 1.0^2 + 0.3 * 1.5^2 + 0.2 * 0.8^2
    exp_between = 0.5 * (2.0 - exp_mean)^2 + 0.3 * (4.0 - exp_mean)^2 +
        0.2 * (3.0 - exp_mean)^2
    @test isapprox(mean(lp), exp_mean; atol = 1.0e-13)
    @test isapprox(vd.within, exp_within; atol = 1.0e-13)
    @test isapprox(vd.between, exp_between; atol = 1.0e-13)
    @test isapprox(var(lp), exp_within + exp_between; atol = 1.0e-13)
    @test isapprox(
        vd.disagreement_fraction, exp_between / (exp_within + exp_between);
        atol = 1.0e-13
    )
    for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        xq = quantile(lp, q)
        @test isapprox(cdf(lp, xq), q; atol = 1.0e-10)
    end
    @test isapprox(exp(logpdf(lp, 3.0)), pdf(lp, 3.0); atol = 1.0e-13)
    rng1 = Xoshiro(42)
    rng2 = Xoshiro(42)
    @test [rand(rng1, lp) for _ in 1:20] == [rand(rng2, lp) for _ in 1:20]

    # 2. LogarithmicPool exact closed forms for all 6 exponential families
    log_norm = pool_experts(
        [Normal(2.0, 1.0), Normal(4.0, 2.0)], [0.5, 0.5];
        method = :logarithmic
    )
    @test log_norm.closed_form isa Normal
    tau_expected = 0.5 / 1.0 + 0.5 / 4.0
    @test isapprox(var(log_norm), 1.0 / tau_expected; atol = 1.0e-14)
    @test isapprox(
        mean(log_norm), (0.5 * 2.0 / 1.0 + 0.5 * 4.0 / 4.0) / tau_expected;
        atol = 1.0e-14
    )

    log_gamma = pool_experts(
        [Gamma(3.0, 2.0), Gamma(5.0, 1.0)], [0.4, 0.6];
        method = :logarithmic
    )
    @test log_gamma.closed_form isa Gamma
    @test isapprox(shape(log_gamma.closed_form), 0.4 * 3.0 + 0.6 * 5.0; atol = 1.0e-14)
    @test isapprox(1.0 / scale(log_gamma.closed_form), 0.4 / 2.0 + 0.6 / 1.0; atol = 1.0e-14)

    log_beta = pool_experts(
        [Beta(2.0, 5.0), Beta(6.0, 3.0)], [0.5, 0.5];
        method = :logarithmic
    )
    @test log_beta.closed_form isa Beta
    @test isapprox(log_beta.closed_form.α, 4.0; atol = 1.0e-14)
    @test isapprox(log_beta.closed_form.β, 4.0; atol = 1.0e-14)

    log_sbeta = pool_experts(
        [
            10.0 + 5.0 * Beta(2.0, 4.0),
            10.0 + 5.0 * Beta(4.0, 2.0),
        ], [0.5, 0.5];
        method = :logarithmic
    )
    @test log_sbeta.closed_form isa LocationScale
    @test isapprox(mean(log_sbeta), 12.5; atol = 1.0e-13)

    log_ln = pool_experts(
        [LogNormal(1.0, 0.3), LogNormal(2.0, 0.6)], [0.5, 0.5];
        method = :logarithmic
    )
    @test log_ln.closed_form isa LogNormal

    log_exp = pool_experts(
        [Exponential(2.0), Exponential(4.0)], [0.5, 0.5];
        method = :logarithmic
    )
    @test log_exp.closed_form isa Exponential
    @test isapprox(scale(log_exp.closed_form), 1.0 / (0.5 / 2.0 + 0.5 / 4.0); atol = 1.0e-14)

    # Heterogeneous numerical LogarithmicPool (Gamma + LogNormal)
    log_het = pool_experts(
        [Gamma(4.0, 2.0), LogNormal(1.8, 0.4)], [0.6, 0.4];
        method = :logarithmic
    )
    @test log_het.closed_form === nothing
    for q in (0.1, 0.5, 0.9)
        xq = quantile(log_het, q)
        @test isapprox(cdf(log_het, xq), q; atol = 1.0e-8)
    end
    @test mean(log_het) > 0.0 && var(log_het) > 0.0
    @test isfinite(rand(Xoshiro(7), log_het))

    # Disjoint supports fail cleanly with ElicitationFitError
    @test_throws ElicitationFitError LogarithmicPool([Uniform(0.0, 1.0), Uniform(2.0, 3.0)])

    # 3. MedianPool (robust quantile-median)
    mp = pool_experts(
        [Normal(1.0, 0.5), Normal(1.2, 0.5), Normal(10.0, 0.5)];
        method = :median
    )
    @test mp isa MedianPool
    # Robust to outlier expert at 10.0!
    @test isapprox(quantile(mp, 0.5), 1.2; atol = 1.0e-12)
    @test isapprox(cdf(mp, quantile(mp, 0.75)), 0.75; atol = 1.0e-8)
    @test pdf(mp, 1.2) > 0.0

    # 4. Bayesian updating matches conjugate Beta-Binomial exactly
    prior_b = Beta(2.0, 5.0)
    ll_bin = x -> 4.0 * log(x) + 6.0 * log(1.0 - x)
    post_num = bayesian_update(prior_b, ll_bin)
    post_exact = Beta(6.0, 11.0)
    @test isapprox(mean(post_num), mean(post_exact); atol = 1.0e-10)
    @test isapprox(var(post_num), var(post_exact); atol = 1.0e-10)
    @test isapprox(cdf(post_num, 0.35), cdf(post_exact, 0.35); atol = 1.0e-10)
    @test isapprox(quantile(post_num, 0.5), quantile(post_exact, 0.5); atol = 1.0e-9)

    # 5. Disagreement matrix & Tables.jl
    dm = expert_disagreement_matrix([d1, d2, d3]; metric = :js, expert_names = [:e1, :e2, :e3])
    @test size(dm.matrix) == (3, 3)
    @test all(iszero, diag(dm.matrix))
    @test isapprox(dm.matrix, dm.matrix'; atol = 1.0e-14)
    @test dm.max_off_diagonal >= dm.mean_off_diagonal > 0.0
    @test Tables.istable(ExpertDisagreementMatrix)
    @test length(collect(Tables.rows(dm))) == 9

    for p in (lp, log_norm, mp)
        @test !isempty(sprint(show, MIME("text/plain"), p))
    end
end
