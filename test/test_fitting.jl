@testset "SHELF fitting, Beta-PERT, and IDEA 4-step protocol" begin
    # 1. QuantileJudgement validation & immutability
    probs = [0.25, 0.5, 0.75]
    vals = [20.0, 30.0, 45.0]
    qj = QuantileJudgement(
        probs, vals; expert = :alice, lower = 0.0, upper = 100.0,
        variable = :survival_pct
    )
    probs[1] = 0.99
    vals[1] = 99.0
    @test qj.probs == [0.25, 0.5, 0.75]
    @test qj.values == [20.0, 30.0, 45.0]

    @test_throws QuantileOrderError QuantileJudgement([0.5, 0.25], [10.0, 20.0])
    @test_throws QuantileOrderError QuantileJudgement([0.25, 0.75], [30.0, 20.0])
    @test_throws QuantileOrderError QuantileJudgement([0.0, 0.5], [10.0, 20.0])
    @test_throws QuantileOrderError QuantileJudgement([0.25, 0.75], [5.0, 20.0]; lower = 10.0)
    @test_throws QuantileOrderError QuantileJudgement(
        [0.25, 0.75], [20.0, 105.0];
        upper = 100.0
    )
    @test_throws ArgumentError QuantileJudgement([0.5], [10.0])

    # 2. Parametric fitting across all families
    for fam in (:normal, :t, :lognormal, :gamma, :beta, :pert, :triangular)
        fit = fit_elicited_distribution(qj; family = fam)
        @test fit isa FittedElicitation
        @test fit.family === fam
        @test fit.ssq >= 0.0 && isfinite(fit.ssq)
        @test fit.expert === :alice
        @test fit.variable === :survival_pct
        @test occursin(String(fam), sprint(show, MIME("text/plain"), fit))
    end

    fit_auto = fit_elicited_distribution(qj; family = :auto)
    @test length(fit_auto.all_ssq) == 7
    @test isapprox(fit_auto.ssq, minimum(values(fit_auto.all_ssq)); atol = 1.0e-14)
    # Right-skewed quartiles [20, 30, 45] fit lognormal with near-zero SSQ
    @test fit_auto.ssq < 1.0e-6

    # Unbounded quantiles disallow :beta / :pert / :triangular
    qj_unb = QuantileJudgement([0.25, 0.5, 0.75], [-5.0, 0.0, 5.0])
    @test_throws ElicitationFitError fit_elicited_distribution(qj_unb; family = :beta)
    @test_throws ElicitationFitError fit_elicited_distribution(qj_unb; family = :pert)
    @test_throws ElicitationFitError fit_elicited_distribution(qj_unb; family = :triangular)
    @test_throws ElicitationFitError fit_elicited_distribution(qj_unb; family = :gamma)
    @test_throws ElicitationFitError fit_elicited_distribution(qj_unb; family = :lognormal)

    fit_unb = fit_elicited_distribution(qj_unb; family = :auto)
    @test Set(keys(fit_unb.all_ssq)) == Set([:normal, :t])
    @test isapprox(mean(fit_unb.distribution), 0.0; atol = 1.0e-6)

    # 3. RouletteJudgement & conversion
    rj = RouletteJudgement(
        [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        [0, 2, 5, 8, 4, 1]; expert = :bob, variable = :biomass
    )
    q_from_r = roulette_to_quantiles(rj)
    @test q_from_r.probs == [0.1, 0.35, 0.75, 0.95]
    @test q_from_r.values == [20.0, 30.0, 40.0, 50.0]
    fit_r = fit_elicited_distribution(rj; family = :beta)
    @test fit_r.ssq < 0.01
    @test_throws QuantileOrderError RouletteJudgement([0.0, 20.0, 10.0], [3, 4])
    @test_throws ArgumentError RouletteJudgement([0.0, 10.0, 20.0], [0, 5])

    # 4. Closed-form Modified Beta-PERT
    pert = fit_beta_pert(10.0, 18.0, 40.0; lambda = 4.0, expert = :carol)
    @test pert.family === :pert
    @test isapprox(mean(pert.distribution), (10.0 + 4.0 * 18.0 + 40.0) / 6.0; atol = 1.0e-13)
    mu_p = mean(pert.distribution)
    @test isapprox(var(pert.distribution), (mu_p - 10.0) * (40.0 - mu_p) / 7.0; atol = 1.0e-13)
    # Mode check: pdf at mode exceeds neighbours
    @test pdf(pert.distribution, 18.0) > pdf(pert.distribution, 17.5)
    @test pdf(pert.distribution, 18.0) > pdf(pert.distribution, 18.5)
    @test_throws QuantileOrderError fit_beta_pert(20.0, 10.0, 30.0)
    @test_throws QuantileOrderError fit_beta_pert(10.0, 10.0, 10.0)

    # 5. IDEA four-step rescaling & multi-round aggregation (Hemming et al. 2018)
    r_lin = idea_four_step_rescale(
        0.2, 0.6, 0.35, 0.6; target = 0.8, scale = :linear,
        lower = 0.0, upper = 1.0
    )
    @test isapprox(r_lin.low, 0.35 - 0.15 * (0.8 / 0.6); atol = 1.0e-14)
    @test isapprox(r_lin.high, 0.35 + 0.25 * (0.8 / 0.6); atol = 1.0e-14)
    @test !r_lin.clamped

    # Linear clamping when wide rescaling hits bounds
    r_clamp = idea_four_step_rescale(
        0.1, 0.85, 0.25, 0.5; target = 0.9, scale = :linear,
        lower = 0.0, upper = 1.0
    )
    @test r_clamp.low == 0.0
    @test r_clamp.high == 1.0
    @test r_clamp.clamped

    # Log-odds rescaling stays strictly inside (0, 1)
    r_logit = idea_four_step_rescale(
        0.1, 0.85, 0.25, 0.5; target = 0.9, scale = :logit,
        lower = 0.0, upper = 1.0
    )
    @test 0.0 < r_logit.low < 0.1 < r_logit.best < 0.85 < r_logit.high < 1.0
    @test !r_logit.clamped

    # Conversion to QuantileJudgement & distribution fitting
    qj_idea = QuantileJudgement(r_logit)
    @test isapprox(qj_idea.probs, [0.05, 0.5, 0.95]; atol = 1.0e-14)
    @test fit_elicited_distribution(qj_idea; family = :beta).ssq < 0.01
    # Exact Beta quantiles are recovered to near-zero SSQ
    b_true = Beta(3.0, 5.0)
    qj_exact = QuantileJudgement(
        [0.1, 0.5, 0.9],
        [quantile(b_true, p) for p in (0.1, 0.5, 0.9)];
        lower = 0.0, upper = 1.0
    )
    @test fit_elicited_distribution(qj_exact; family = :beta).ssq < 1.0e-12

    # Two-round IDEA aggregation & convergence diagnostic
    r1 = [
        IDEAEstimate(0.15, 0.55, 0.3, 0.7; expert = :e1, lower = 0.0, upper = 1.0),
        IDEAEstimate(0.35, 0.8, 0.6, 0.8; expert = :e2, lower = 0.0, upper = 1.0),
        IDEAEstimate(0.2, 0.65, 0.4, 0.75; expert = :e3, lower = 0.0, upper = 1.0),
    ]
    r2 = [
        IDEAEstimate(0.22, 0.52, 0.36, 0.8; expert = :e1, round = 2, lower = 0.0, upper = 1.0),
        IDEAEstimate(0.3, 0.62, 0.45, 0.8; expert = :e2, round = 2, lower = 0.0, upper = 1.0),
        IDEAEstimate(0.25, 0.56, 0.4, 0.8; expert = :e3, round = 2, lower = 0.0, upper = 1.0),
    ]
    s1 = idea_aggregate(r1; target = 0.8, scale = :logit)
    s2 = idea_aggregate(r1; round2 = r2, target = 0.8, scale = :logit)
    @test s1.round2 === nothing
    @test s2.spread_reduction > 0.5
    @test s2.round2_best_sd < s2.round1_best_sd
    @test Tables.istable(typeof(s2))
    @test length(collect(Tables.rows(s2))) == 3
    @test occursin("IDEASummary", sprint(show, MIME("text/plain"), s2))
end
