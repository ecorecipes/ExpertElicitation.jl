# Comprehensive unit tests for ExpertElicitation.jl v0.1.3 capabilities:
# 1. IDEA Round-1 -> Round-2 behavioral convergence & herding diagnostics
# 2. Conditional-quantile elicitation (PCHIP & linear Wasserstein interpolation)
# 3. Asymmetric proxy-taxon transfer-bias shifts & credal-set bridge
# 4. One-call mc2d -> DecisionAnalysis VOI & guardrail pipelines

@testset "v0.1.3 IDEA behavioral convergence & herding diagnostics" begin
    qs = [
        ElicitationQuestion(
            :s1, "Seed 1 juvenile survival";
            lower = 0.0, upper = 1.0, target_confidence = 0.8,
            is_seed = true, realization = 0.5
        ),
        ElicitationQuestion(
            :s2, "Seed 2 nest success";
            lower = 0.0, upper = 1.0, target_confidence = 0.8,
            is_seed = true, realization = 0.4
        ),
        ElicitationQuestion(
            :t1, "Target 1 translocation survival";
            lower = 0.0, upper = 1.0, target_confidence = 0.8,
            is_seed = false
        ),
    ]
    exps = [ExpertProfile(:e1), ExpertProfile(:e2), ExpertProfile(:e3), ExpertProfile(:e4)]

    # ------------------------------------------------------------------
    # Scenario A: Constructive discussion (moderate tightening + better calibration)
    # ------------------------------------------------------------------
    ws_good = ElicitationWorkshop("Constructive IDEA", qs; experts = exps)
    # Round 1: moderate spreads, 2/4 cover s1=0.50, 2/4 cover s2=0.40
    r1_good = [
        IDEAEstimate(0.2, 0.45, 0.32, 0.8; expert = :e1, round = 1, variable = :s1),
        IDEAEstimate(0.35, 0.65, 0.5, 0.8; expert = :e2, round = 1, variable = :s1),
        IDEAEstimate(0.4, 0.7, 0.55, 0.8; expert = :e3, round = 1, variable = :s1),
        IDEAEstimate(0.55, 0.8, 0.68, 0.8; expert = :e4, round = 1, variable = :s1),
        IDEAEstimate(0.15, 0.35, 0.25, 0.8; expert = :e1, round = 1, variable = :s2),
        IDEAEstimate(0.3, 0.55, 0.42, 0.8; expert = :e2, round = 1, variable = :s2),
        IDEAEstimate(0.25, 0.55, 0.4, 0.8; expert = :e3, round = 1, variable = :s2),
        IDEAEstimate(0.5, 0.75, 0.62, 0.8; expert = :e4, round = 1, variable = :s2),
        IDEAEstimate(0.3, 0.7, 0.5, 0.8; expert = :e1, round = 1, variable = :t1),
        IDEAEstimate(0.35, 0.75, 0.55, 0.8; expert = :e2, round = 1, variable = :t1),
        IDEAEstimate(0.4, 0.8, 0.6, 0.8; expert = :e3, round = 1, variable = :t1),
        IDEAEstimate(0.45, 0.85, 0.65, 0.8; expert = :e4, round = 1, variable = :t1),
    ]
    # Round 2: ~15% narrower widths, 4/4 cover s1 & s2, Winkler drops sharply
    r2_good = [
        IDEAEstimate(0.36, 0.58, 0.47, 0.8; expert = :e1, round = 2, variable = :s1),
        IDEAEstimate(0.38, 0.62, 0.5, 0.8; expert = :e2, round = 2, variable = :s1),
        IDEAEstimate(0.4, 0.64, 0.52, 0.8; expert = :e3, round = 2, variable = :s1),
        IDEAEstimate(0.42, 0.64, 0.53, 0.8; expert = :e4, round = 2, variable = :s1),
        IDEAEstimate(0.28, 0.5, 0.39, 0.8; expert = :e1, round = 2, variable = :s2),
        IDEAEstimate(0.3, 0.52, 0.41, 0.8; expert = :e2, round = 2, variable = :s2),
        IDEAEstimate(0.29, 0.51, 0.4, 0.8; expert = :e3, round = 2, variable = :s2),
        IDEAEstimate(0.31, 0.53, 0.42, 0.8; expert = :e4, round = 2, variable = :s2),
        IDEAEstimate(0.34, 0.68, 0.51, 0.8; expert = :e1, round = 2, variable = :t1),
        IDEAEstimate(0.38, 0.72, 0.55, 0.8; expert = :e2, round = 2, variable = :t1),
        IDEAEstimate(0.42, 0.76, 0.59, 0.8; expert = :e3, round = 2, variable = :t1),
        IDEAEstimate(0.44, 0.78, 0.61, 0.8; expert = :e4, round = 2, variable = :t1),
    ]
    for est in vcat(r1_good, r2_good)
        record_response!(ws_good, est)
    end

    diag_good = idea_round_diagnostics(ws_good)
    @test diag_good isa IDEARoundDiagnostics
    @test diag_good.n_questions == 3
    @test diag_good.n_seed_questions == 2
    @test !diag_good.herding_flagged
    @test diag_good.n_flagged == 0
    @test isempty(diag_good.flagged_questions)
    @test 0.75 < diag_good.mean_width_ratio < 0.95
    @test diag_good.delta_coverage > 0.0
    @test isapprox(diag_good.panel_r1_coverage, 0.5; atol = 1.0e-12)
    @test isapprox(diag_good.panel_r2_coverage, 1.0; atol = 1.0e-12)
    @test diag_good.delta_winkler < 0.0
    @test diag_good.mean_iqr_narrowing > 0.0

    # Tables.jl interface & Base.show
    @test Tables.istable(diag_good)
    rows_d = Tables.rows(diag_good)
    @test length(rows_d) == 3
    ct_d = Tables.columntable(diag_good)
    @test ct_d.question_id == [:s1, :s2, :t1]
    @test occursin("IDEARoundDiagnostics", sprint(show, MIME("text/plain"), diag_good))
    @test occursin("QuestionRoundDiagnostic", sprint(show, MIME("text/plain"), diag_good.questions[1]))

    # ------------------------------------------------------------------
    # Scenario B: Sharp overconfident collapse without calibration improvement
    # ------------------------------------------------------------------
    ws_collapse = ElicitationWorkshop("Collapsed IDEA", qs; experts = exps)
    r1_col = [
        IDEAEstimate(0.25, 0.75, 0.5, 0.8; expert = :e1, round = 1, variable = :s1),
        IDEAEstimate(0.2, 0.7, 0.45, 0.8; expert = :e2, round = 1, variable = :s1),
        IDEAEstimate(0.3, 0.8, 0.55, 0.8; expert = :e3, round = 1, variable = :s1),
        IDEAEstimate(0.22, 0.72, 0.48, 0.8; expert = :e4, round = 1, variable = :s1),
        IDEAEstimate(0.2, 0.7, 0.45, 0.8; expert = :e1, round = 1, variable = :t1),
        IDEAEstimate(0.25, 0.75, 0.5, 0.8; expert = :e2, round = 1, variable = :t1),
        IDEAEstimate(0.3, 0.8, 0.55, 0.8; expert = :e3, round = 1, variable = :t1),
        IDEAEstimate(0.18, 0.68, 0.43, 0.8; expert = :e4, round = 1, variable = :t1),
    ]
    # Round 2 collapses to narrow intervals away from truth 0.50 -> coverage drops 1.0 -> 0.0!
    r2_col = [
        IDEAEstimate(0.62, 0.72, 0.67, 0.8; expert = :e1, round = 2, variable = :s1),
        IDEAEstimate(0.6, 0.7, 0.65, 0.8; expert = :e2, round = 2, variable = :s1),
        IDEAEstimate(0.64, 0.74, 0.69, 0.8; expert = :e3, round = 2, variable = :s1),
        IDEAEstimate(0.61, 0.71, 0.66, 0.8; expert = :e4, round = 2, variable = :s1),
        IDEAEstimate(0.58, 0.68, 0.63, 0.8; expert = :e1, round = 2, variable = :t1),
        IDEAEstimate(0.59, 0.69, 0.64, 0.8; expert = :e2, round = 2, variable = :t1),
        IDEAEstimate(0.6, 0.7, 0.65, 0.8; expert = :e3, round = 2, variable = :t1),
        IDEAEstimate(0.57, 0.67, 0.62, 0.8; expert = :e4, round = 2, variable = :t1),
    ]
    for est in vcat(r1_col, r2_col)
        record_response!(ws_collapse, est)
    end

    diag_col = idea_round_diagnostics(ws_collapse; herding_compression_threshold = 0.35)
    @test diag_col.herding_flagged
    @test :s1 in diag_col.flagged_questions
    @test :t1 in diag_col.flagged_questions
    q_s1 = diag_col.questions[1]
    @test q_s1.herding_flagged
    @test isapprox(q_s1.width_ratio, 0.2; atol = 1.0e-12)
    @test isapprox(q_s1.width_compression, 0.8; atol = 1.0e-12)
    @test isapprox(q_s1.delta_coverage, -1.0; atol = 1.0e-12)
    @test q_s1.delta_winkler > 0.0
    @test :sharp_interval_collapse in q_s1.herding_reasons
    @test :calibration_degradation in q_s1.herding_reasons

    # Post-hoc seed_truths override via Dict / NamedTuple / Vector{Pair}
    diag_override = idea_round_diagnostics(ws_collapse; seed_truths = Dict(:t1 => 0.45))
    @test diag_override.n_seed_questions == 2
    q_t1_ov = diag_override.questions[2]
    @test q_t1_ov.is_seed
    @test q_t1_ov.realization == 0.45
    @test isapprox(q_t1_ov.delta_coverage, -1.0; atol = 1.0e-12)
    @test idea_round_diagnostics(ws_collapse; seed_truths = (; t1 = 0.45)).n_seed_questions == 2
    @test idea_round_diagnostics(ws_collapse; seed_truths = [:t1 => 0.45]).n_seed_questions == 2

    # ------------------------------------------------------------------
    # Scenario C: Convergence toward an extreme Round-1 outlier (anchoring)
    # ------------------------------------------------------------------
    ws_anchor = ElicitationWorkshop("Outlier Anchoring IDEA", [qs[3]]; experts = exps)
    # e4 is an extreme high outlier (0.90) vs e1..e3 clustered around 0.25..0.31
    for est in [
            IDEAEstimate(0.15, 0.35, 0.25, 0.8; expert = :e1, round = 1, variable = :t1),
            IDEAEstimate(0.18, 0.38, 0.28, 0.8; expert = :e2, round = 1, variable = :t1),
            IDEAEstimate(0.21, 0.41, 0.31, 0.8; expert = :e3, round = 1, variable = :t1),
            IDEAEstimate(0.8, 0.96, 0.9, 0.8; expert = :e4, round = 1, variable = :t1),
            # Round 2: e1..e3 herd strongly toward e4 while e4 stays put (keeping widths moderate!)
            IDEAEstimate(0.65, 0.85, 0.76, 0.8; expert = :e1, round = 2, variable = :t1),
            IDEAEstimate(0.68, 0.88, 0.79, 0.8; expert = :e2, round = 2, variable = :t1),
            IDEAEstimate(0.7, 0.9, 0.81, 0.8; expert = :e3, round = 2, variable = :t1),
            IDEAEstimate(0.8, 0.96, 0.89, 0.8; expert = :e4, round = 2, variable = :t1),
        ]
        record_response!(ws_anchor, est)
    end
    diag_anc = idea_round_diagnostics(ws_anchor)
    @test diag_anc.herding_flagged
    q_anc = diag_anc.questions[1]
    @test q_anc.outlier_anchor_flagged
    @test q_anc.outlier_anchor_expert === :e4
    @test :outlier_anchoring in q_anc.herding_reasons

    # Healthy outlier self-correction should NOT trigger outlier_anchor_flagged
    ws_heal = ElicitationWorkshop("Healthy Outlier Correction", [qs[3]]; experts = exps)
    for est in [
            IDEAEstimate(0.15, 0.35, 0.25, 0.8; expert = :e1, round = 1, variable = :t1),
            IDEAEstimate(0.18, 0.38, 0.28, 0.8; expert = :e2, round = 1, variable = :t1),
            IDEAEstimate(0.21, 0.41, 0.31, 0.8; expert = :e3, round = 1, variable = :t1),
            IDEAEstimate(0.8, 0.96, 0.9, 0.8; expert = :e4, round = 1, variable = :t1),
            IDEAEstimate(0.17, 0.37, 0.27, 0.8; expert = :e1, round = 2, variable = :t1),
            IDEAEstimate(0.19, 0.39, 0.29, 0.8; expert = :e2, round = 2, variable = :t1),
            IDEAEstimate(0.21, 0.41, 0.31, 0.8; expert = :e3, round = 2, variable = :t1),
            IDEAEstimate(0.24, 0.44, 0.34, 0.8; expert = :e4, round = 2, variable = :t1),
        ]
        record_response!(ws_heal, est)
    end
    diag_heal = idea_round_diagnostics(ws_heal)
    @test !diag_heal.questions[1].outlier_anchor_flagged
    @test !diag_heal.herding_flagged

    # Validation errors
    @test_throws ArgumentError idea_round_diagnostics(ws_good; herding_compression_threshold = 0.0)
    @test_throws ArgumentError idea_round_diagnostics(ws_good; herding_compression_threshold = 1.0)
    @test_throws ArgumentError idea_round_diagnostics(ws_good; round1 = 1, round2 = 1)
    @test_throws ArgumentError idea_round_diagnostics(ws_good; seed_truths = Dict(:unknown => 0.5))
    @test_throws QuantileOrderError idea_round_diagnostics(ws_good; seed_truths = Dict(:t1 => 1.5))
    ws_r1_only = ElicitationWorkshop("R1 Only", [qs[3]]; experts = [exps[1]])
    record_response!(ws_r1_only, IDEAEstimate(0.2, 0.6, 0.4, 0.8; expert = :e1, round = 1, variable = :t1))
    @test_throws ArgumentError idea_round_diagnostics(ws_r1_only)
end

@testset "v0.1.3 Conditional-quantile elicitation" begin
    # Constructors for ConditionalQuantileJudgement
    cq1 = ConditionalQuantileJudgement(
        10.0, [0.1, 0.5, 0.9], [0.12, 0.25, 0.42];
        lower = 0.0, upper = 1.0, condition_variable = :temp_c, response_variable = :survival
    )
    cq2 = ConditionalQuantileJudgement(
        20.0, QuantileJudgement([0.1, 0.5, 0.9], [0.55, 0.78, 0.92]; lower = 0.0, upper = 1.0);
        condition_variable = :temp_c, response_variable = :survival
    )
    cq3 = ConditionalQuantileJudgement(
        30.0,
        IDEAEstimate(0.08, 0.36, 0.2, 0.8; lower = 0.0, upper = 1.0, variable = :survival);
        condition_variable = :temp_c
    )
    @test cq1 isa ConditionalQuantileJudgement
    @test occursin("ConditionalQuantileJudgement", sprint(show, MIME("text/plain"), cq1))

    # Fit from Vector{ConditionalQuantileJudgement} (deliberately unsorted to test sorting!)
    m_pchip = fit_conditional_quantiles([cq3, cq1, cq2]; family = :pert, bounds = (0.0, 1.0))
    @test m_pchip isa ConditionalElicitationModel
    @test m_pchip.cond_vals == [10.0, 20.0, 30.0]
    @test m_pchip.condition_variable === :temp_c
    @test m_pchip.response_variable === :survival
    @test occursin("ConditionalElicitationModel", sprint(show, MIME("text/plain"), m_pchip))

    # Exact anchor recovery to machine precision
    for (k, xk) in enumerate(m_pchip.cond_vals)
        for p in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
            @test isapprox(
                conditional_quantile(m_pchip, xk, p),
                quantile(m_pchip.distributions[k], p); atol = 1.0e-13
            )
        end
    end

    # ZERO quantile crossing and strict support bounds across interior & extrapolated x
    test_ps = collect(range(0.001, 0.999; length = 41))
    for x in range(5.0, 35.0; length = 61)
        qs_x = Float64[conditional_quantile(m_pchip, x, p) for p in test_ps]
        @test all(v -> 0.0 <= v <= 1.0, qs_x)
        @test all(i -> qs_x[i] <= qs_x[i + 1] + 1.0e-14, 1:(length(qs_x) - 1))
    end

    # Unimodal (non-monotone) thermal performance curve: peaks at 20 C!
    @test conditional_quantile(m_pchip, 20.0, 0.5) > conditional_quantile(m_pchip, 10.0, 0.5)
    @test conditional_quantile(m_pchip, 20.0, 0.5) > conditional_quantile(m_pchip, 30.0, 0.5)
    @test conditional_quantile(m_pchip, 15.0, 0.5) > conditional_quantile(m_pchip, 10.0, 0.5)
    @test conditional_quantile(m_pchip, 15.0, 0.5) < conditional_quantile(m_pchip, 20.0, 0.5)
    # Clamped extrapolation beyond anchors
    @test conditional_quantile(m_pchip, 2.0, 0.5) == conditional_quantile(m_pchip, 10.0, 0.5)
    @test conditional_quantile(m_pchip, 40.0, 0.5) == conditional_quantile(m_pchip, 30.0, 0.5)

    # Sample conditional draws and verify nonlinear unimodal response
    rng = Xoshiro(77)
    y_lo = sample_conditional(m_pchip, fill(10.0, 1500); rng = Xoshiro(77))
    y_mid = sample_conditional(m_pchip, fill(20.0, 1500); rng = Xoshiro(78))
    y_hi = sample_conditional(m_pchip, fill(30.0, 1500); rng = Xoshiro(79))
    @test all(v -> 0.0 <= v <= 1.0, y_lo)
    @test all(v -> 0.0 <= v <= 1.0, y_mid)
    @test all(v -> 0.0 <= v <= 1.0, y_hi)
    @test mean(y_mid) > mean(y_lo) + 0.35
    @test mean(y_mid) > mean(y_hi) + 0.35
    # Deterministic reproducibility
    @test sample_conditional(m_pchip, [12.0, 18.0, 26.0]; rng = Xoshiro(5)) ==
        sample_conditional(m_pchip, [12.0, 18.0, 26.0]; rng = Xoshiro(5))

    # 2-arg form with multiple families (:metalog, :normal) & :linear interpolation
    j_unb = [
        QuantileJudgement([0.1, 0.5, 0.9], [1.0, 2.0, 3.5]),
        QuantileJudgement([0.1, 0.5, 0.9], [3.0, 5.0, 8.0]),
        QuantileJudgement([0.1, 0.5, 0.9], [6.0, 10.0, 16.0]),
    ]
    m_met = fit_conditional_quantiles([0.0, 5.0, 10.0], j_unb; family = :metalog)
    m_lin = fit_conditional_quantiles(
        [0.0, 5.0, 10.0], j_unb; family = :normal, interpolation = :linear
    )
    @test isapprox(
        conditional_quantile(m_lin, 2.5, 0.5),
        0.5 * (conditional_quantile(m_lin, 0.0, 0.5) + conditional_quantile(m_lin, 5.0, 0.5));
        atol = 1.0e-12
    )
    @test conditional_quantile(m_met, 5.0, 0.9) > conditional_quantile(m_met, 5.0, 0.1)

    # Extreme skew-shift stress test (classic counterexample to naive independent PCHIP)
    m_stress = fit_conditional_quantiles(
        [0.0, 1.0, 2.0],
        [
            QuantileJudgement([0.1, 0.5, 0.9], [0.001, 0.005, 0.01]),
            QuantileJudgement([0.1, 0.5, 0.9], [0.99, 1.0, 1.01]),
            QuantileJudgement([0.1, 0.5, 0.9], [1.001, 20.0, 100.0]),
        ];
        family = :pert
    )
    for x in range(0.0, 2.0; length = 41)
        qs_s = Float64[conditional_quantile(m_stress, x, p) for p in (0.05, 0.25, 0.5, 0.75, 0.95)]
        @test all(i -> qs_s[i] <= qs_s[i + 1] + 1.0e-13, 1:(length(qs_s) - 1))
    end

    # MCNode sampling preserves mc_type and shape
    x_mc = mc_stoc(PERT(10.0, 20.0, 30.0), :VU; nsv = 20, nsu = 10, rng = Xoshiro(9))
    y_mc = sample_conditional(m_pchip, x_mc; rng = Xoshiro(10))
    @test y_mc isa MCNode{Float64}
    @test mc_type(y_mc) === :VU
    @test mc_dims(y_mc) == (20, 10, 1)
    @test all(v -> 0.0 <= v <= 1.0, y_mc.data)

    # Validation errors
    @test_throws ArgumentError fit_conditional_quantiles([1.0], [cq1])
    @test_throws ArgumentError fit_conditional_quantiles([1.0, 1.0], [cq1, cq2])
    @test_throws ArgumentError fit_conditional_quantiles([1.0, 2.0], [cq1])
    @test_throws ArgumentError fit_conditional_quantiles([1.0, 2.0], [cq1, cq2]; interpolation = :cubic)
    @test_throws DomainError conditional_quantile(m_pchip, 15.0, 1.5)
end

@testset "v0.1.3 Asymmetric proxy-taxon transfer-bias shifts & credal bridge" begin
    # Unbounded exact mean shift and variance inflation
    d_norm = Normal(10.0, 2.0)
    sh_unb = ProxyTransferShift(-3.0, 1.0; variance_inflation = 2.25, note = "Sister taxon")
    @test occursin("ProxyTransferShift", sprint(show, MIME("text/plain"), sh_unb))
    env_unb = apply_transfer_bias(d_norm, sh_unb; n_grid = 5)
    @test env_unb isa TransferBiasEnvelope
    @test length(env_unb.shifts) == 5
    @test env_unb.shifts == [-3.0, -2.0, -1.0, 0.0, 1.0]
    @test isapprox(mean(env_unb.lower), 7.0; atol = 1.0e-12)
    @test isapprox(mean(env_unb.central), 9.0; atol = 1.0e-12)
    @test isapprox(mean(env_unb.upper), 11.0; atol = 1.0e-12)
    for d in env_unb.distributions
        @test isapprox(var(d), 2.25 * 4.0; atol = 1.0e-12)
    end

    # Unconstrained PERT preserves exact PERT family, shifted mean, and inflated variance
    d_pert = PERT(2.0, 5.0, 10.0)
    env_pert = apply_transfer_bias(d_pert, ProxyTransferShift(-1.5, 0.5; variance_inflation = 1.44); n_grid = 4)
    @test env_pert.lower isa PERT
    @test isapprox(mean(env_pert.lower), mean(d_pert) - 1.5; atol = 1.0e-12)
    @test isapprox(mean(env_pert.central), mean(d_pert) - 0.5; atol = 1.0e-12)
    @test isapprox(mean(env_pert.upper), mean(d_pert) + 0.5; atol = 1.0e-12)
    @test isapprox(var(env_pert.lower), 1.44 * var(d_pert); atol = 1.0e-12)

    # Bounded [0, 1] transfer bias: respects bounds even when affine shift overflows 0
    d_prob = PERT(0.15, 0.35, 0.65)
    sh_prob = ProxyTransferShift(-0.2, 0.08; variance_inflation = 1.6, bounds = (0.0, 1.0))
    env_prob = apply_transfer_bias(d_prob, sh_prob; n_grid = 5)
    for d in env_prob.distributions
        @test minimum(d) >= 0.0 - 1.0e-12
        @test maximum(d) <= 1.0 + 1.0e-12
    end
    @test mean(env_prob.lower) < mean(env_prob.central) < mean(env_prob.upper)

    # Lower-bounded [0, Inf) and upper-bounded (-Inf, 10]
    env_lo = apply_transfer_bias(
        Normal(1.0, 0.8),
        ProxyTransferShift(-0.8, 0.4; variance_inflation = 1.5, bounds = (0.0, Inf))
    )
    @test all(d -> minimum(d) >= 0.0, env_lo.distributions)
    env_hi = apply_transfer_bias(
        Normal(9.5, 1.0),
        ProxyTransferShift(-1.0, 0.8; variance_inflation = 1.5, bounds = (-Inf, 10.0))
    )
    @test all(d -> maximum(d) <= 10.0, env_hi.distributions)

    # Works on FittedElicitation, LinearPool, Metalog, and EmpiricalDiscrete
    fe = fit_beta_pert(0.2, 0.5, 0.8)
    lp = LinearPool([Normal(0.4, 0.08), Normal(0.6, 0.08)])
    ed = EmpiricalDiscrete([1.0, 2.0, 3.0], [0.2, 0.5, 0.3])
    @test apply_transfer_bias(fe, sh_prob).lower isa Distributions.UnivariateDistribution
    @test apply_transfer_bias(lp, ProxyTransferShift(-0.1, 0.1; variance_inflation = 1.2)).lower isa
        Distributions.UnivariateDistribution
    env_ed = apply_transfer_bias(ed, ProxyTransferShift(-0.5, 0.5; variance_inflation = 2.0))
    @test isapprox(mean(env_ed.lower), mean(ed) - 0.5; atol = 1.0e-12)
    @test isapprox(var(env_ed.lower), 2.0 * var(ed); atol = 1.0e-12)

    # sample_transfer_draws modes & determinism
    draws_mix = sample_transfer_draws(env_prob, 500; mode = :mixture, rng = Xoshiro(11))
    @test length(draws_mix) == 500
    @test all(v -> 0.0 <= v <= 1.0, draws_mix)
    @test draws_mix == sample_transfer_draws(env_prob; n = 500, mode = :mixture, rng = Xoshiro(11))
    draws_bnd = sample_transfer_draws(env_prob, 400; mode = :bounds, rng = Xoshiro(12))
    @test mean(draws_bnd.lower) < mean(draws_bnd.central) < mean(draws_bnd.upper)
    draws_grid = sample_transfer_draws(env_prob, 200; mode = :grid, rng = Xoshiro(13))
    @test size(draws_grid) == (200, 5)

    # Tables.jl & Base.show
    @test Tables.istable(env_prob)
    @test length(Tables.rows(env_prob)) == 5
    @test occursin("TransferBiasEnvelope", sprint(show, MIME("text/plain"), env_prob))

    # transfer_to_credal_set -> DecisionAnalysis CredalSet & robust decision rules
    cs_tb = transfer_to_credal_set(
        env_prob, [0.0, 0.25, 0.5, 0.75, 1.0];
        state_labels = [:very_low, :low, :moderate, :high]
    )
    @test cs_tb isa DecisionAnalysis.CredalSet
    @test length(DecisionAnalysis.extreme_points(cs_tb)) == 5
    @test cs_tb == transfer_to_credal_set(
        d_prob, sh_prob, [0.0, 0.25, 0.5, 0.75, 1.0];
        n_grid = 5, state_labels = [:very_low, :low, :moderate, :high]
    )
    pt = DecisionAnalysis.PayoffTable(
        [:wait, :hedge, :commit],
        [:very_low, :low, :moderate, :high],
        [
            0.0 10.0 25.0 50.0;
            12.0 20.0 26.0 30.0;
            -25.0 5.0 35.0 75.0
        ]
    )
    dp_tb = DecisionAnalysis.DecisionProblem(pt, cs_tb)
    @test DecisionAnalysis.decide(dp_tb, DecisionAnalysis.GammaMaximin()) isa
        DecisionAnalysis.DecisionResult
    @test !isempty(DecisionAnalysis.decide(dp_tb, DecisionAnalysis.EAdmissible()).chosen)
    r_evpi = DecisionAnalysis.robust_evpi(dp_tb)
    @test r_evpi.lower <= r_evpi.upper + 1.0e-12

    # Validation errors
    @test_throws QuantileOrderError ProxyTransferShift(0.2, -0.1)
    @test_throws ArgumentError ProxyTransferShift(-0.1, 0.1; variance_inflation = 0.8)
    @test_throws QuantileOrderError ProxyTransferShift(-0.1, 0.1; bounds = (1.0, 0.0))
    @test_throws ArgumentError apply_transfer_bias(d_norm, sh_unb; n_grid = 1)
    @test_throws ArgumentError sample_transfer_draws(env_prob, 10; mode = :unknown)
end

@testset "v0.1.3 One-call mc2d -> DecisionAnalysis VOI & guardrail pipelines" begin
    # ------------------------------------------------------------------
    # 1. mc_decision_problem
    # ------------------------------------------------------------------
    nsv = 40
    nsu = 120
    p_u = mc_stoc(Beta(4.0, 6.0), :U; nsu, rng = Xoshiro(1001))
    r_u = mc_stoc(Normal(0.5, 0.2), :U; nsu, rng = Xoshiro(1002))
    v_noise = mc_stoc(Normal(0.0, 0.5), :V; nsv, rng = Xoshiro(1003))

    mc_outcomes = (;
        status_quo = 10.0 * p_u + 2.0 * r_u + v_noise,
        moderate = 22.0 * p_u + 3.0 * r_u - 5.2 + v_noise,
        intensive = 34.0 * p_u + 1.0 * r_u - 10.8 + v_noise,
    )
    u_nodes = (; p_estab = p_u, rate = r_u)

    dp_res = mc_decision_problem(mc_outcomes, u_nodes; baseline = :status_quo)
    @test dp_res.problem isa DecisionAnalysis.DecisionProblem
    @test dp_res.belief isa DecisionAnalysis.SampleBelief
    @test dp_res.expected_utilities_by_u isa Matrix{Float64}
    @test size(dp_res.expected_utilities_by_u) == (3, nsu)
    @test dp_res.problem.baseline === :status_quo
    # Exact V-averaging identity
    for u in 1:nsu
        @test isapprox(
            dp_res.expected_utilities_by_u[1, u],
            mean(mc_outcomes.status_quo.data[:, u, 1]); atol = 1.0e-13
        )
        @test isapprox(
            dp_res.expected_utilities_by_u[2, u],
            mean(mc_outcomes.moderate.data[:, u, 1]); atol = 1.0e-13
        )
    end
    @test dp_res.problem.payoff.standard_errors !== nothing
    vc = DecisionAnalysis.variance_components(dp_res.problem)
    @test length(vc) == 3

    # ------------------------------------------------------------------
    # 2. mc_guardrail_audit (coerced resilience / active baseline erosion)
    # ------------------------------------------------------------------
    u_res = mc_stoc(PERT(0.4, 0.7, 0.95), :U; nsu = 80, rng = Xoshiro(2001))
    v_shock = mc_stoc(Normal(0.0, 0.08), :V; nsv = 50, rng = Xoshiro(2002))

    # Observable yield: intensify wins naively, restore is moderate, status_quo lowest
    mc_obs = (;
        status_quo = 40.0 + 5.0 * u_res + v_shock,
        intensify = 75.0 + 4.0 * u_res + v_shock,
        restore = 60.0 + 6.0 * u_res + v_shock,
    )
    # Latent ecological resilience: intensify erodes resilience below status_quo and breaches threshold 0.55!
    mc_res_nested = (;
        biodiversity = (;
            status_quo = 0.65 * u_res + 0.15 + v_shock,
            intensify = 0.35 * u_res + 0.05 + v_shock,
            restore = 0.85 * u_res + 0.2 + v_shock,
        ),
        soil_carbon = (;
            status_quo = 0.7 * u_res + 0.1 + v_shock,
            intensify = 0.45 * u_res + 0.05 + v_shock,
            restore = 0.8 * u_res + 0.18 + v_shock,
        ),
    )
    ga = mc_guardrail_audit(
        mc_obs, mc_res_nested,
        (; biodiversity = 0.55, soil_carbon = 0.5),
        (; biodiversity = 0.85, soil_carbon = 0.8);
        baseline = :status_quo
    )
    @test ga.audit isa DecisionAnalysis.GuardrailAudit
    @test ga.audit.naive_action === :intensify
    @test ga.audit.guardrail_breach_detected
    @test ga.audit.baseline_erosion_detected
    @test ga.audit.divergence_class === :active_erosion
    @test ga.audit.coerced_detected
    @test ga.audit.feasible
    @test ga.audit.pure_action === :restore
    @test ga.audit.shadow_cost_pure >= ga.audit.shadow_cost_mixed >= 0.0
    @test all(>=(0.0), ga.audit.dual_y)
    # Failure envelopes match mc_prob(direction = :lt) exactly
    env_int = ga.failure_envelopes.biodiversity.intensify
    ref_int = mc_prob(mc_res_nested.biodiversity.intensify, 0.55; direction = :lt)
    @test isapprox(env_int.lower, ref_int.lower; atol = 1.0e-13)
    @test isapprox(env_int.median, ref_int.median; atol = 1.0e-13)
    @test isapprox(env_int.upper, ref_int.upper; atol = 1.0e-13)
    @test env_int.median > ga.failure_envelopes.biodiversity.restore.median

    # Flat single-guardrail form also works identically
    ga_flat = mc_guardrail_audit(
        mc_obs, mc_res_nested.biodiversity,
        (; biodiversity = 0.55), (; biodiversity = 0.85);
        baseline = :status_quo
    )
    @test ga_flat.audit.naive_action === :intensify
    @test ga_flat.audit.pure_action === :restore
    @test haskey(ga_flat.failure_envelopes, :biodiversity)

    # ------------------------------------------------------------------
    # 3. mc_evsi (ImportanceSampling & SummaryStatistics + ENBS)
    # ------------------------------------------------------------------
    des_bin_lo = DecisionAnalysis.BinomialStudy(:p_estab; n = 10)
    des_bin_hi = DecisionAnalysis.BinomialStudy(:p_estab; n = 60)
    ev_is_lo = mc_evsi(
        mc_outcomes, u_nodes, des_bin_lo;
        method = :importance_sampling, baseline = :status_quo,
        rng = Xoshiro(2026), cost = 0.2, population = 2.0
    )
    ev_is_hi = mc_evsi(
        mc_outcomes, u_nodes, des_bin_hi;
        method = :importance_sampling, baseline = :status_quo,
        rng = Xoshiro(2026), cost = 0.2, population = 2.0
    )
    @test ev_is_lo.evsi isa DecisionAnalysis.VOIEstimate
    @test ev_is_lo.evsi.quantity === :evsi
    @test ev_is_lo.evsi.method === :ImportanceSampling
    @test ev_is_lo.evsi.value >= 0.0
    @test ev_is_hi.evsi.value > ev_is_lo.evsi.value
    @test ev_is_hi.evsi.value <= ev_is_hi.evpi.value + 3.0 * ev_is_hi.evsi.standard_error
    @test isapprox(
        ev_is_lo.enbs.value, 2.0 * ev_is_lo.evsi.value - 0.2; atol = 1.0e-12
    )
    # Deterministic reproducibility with default rng
    ev_is_repeat = mc_evsi(mc_outcomes, u_nodes, des_bin_lo; baseline = :status_quo)
    @test ev_is_repeat.evsi.value ==
        mc_evsi(mc_outcomes, u_nodes, des_bin_lo; baseline = :status_quo).evsi.value

    # SummaryStatistics & custom regression methods
    ev_ss = mc_evsi(
        mc_outcomes, u_nodes, DecisionAnalysis.NormalStudy(:rate; n = 20, sd = 0.2);
        method = :summary_statistics, rng = Xoshiro(2026)
    )
    @test ev_ss.evsi.method === :SplineRegression
    @test ev_ss.evsi.value >= 0.0
    ev_reg = mc_evsi(
        mc_outcomes, u_nodes, des_bin_hi;
        method = DecisionAnalysis.SplineRegression(; knots = 2), rng = Xoshiro(2026)
    )
    @test ev_reg.evsi.method === :SplineRegression

    # ------------------------------------------------------------------
    # 4. mc_sensitivity_vs_voi (aleatory & epistemic priority inversions)
    # ------------------------------------------------------------------
    nsv_sv = 60
    nsu_sv = 200
    v_storm = mc_stoc(Normal(0.0, 12.0), :V; nsv = nsv_sv, rng = Xoshiro(3001))
    u_common = mc_stoc(Normal(0.0, 8.0), :U; nsu = nsu_sv, rng = Xoshiro(3002))
    u_effect = mc_stoc(Normal(0.0, 2.0), :U; nsu = nsu_sv, rng = Xoshiro(3003))

    # u_common shifts BOTH actions equally -> high Spearman |r|, ~0 EVPPI!
    # v_storm drives huge V variability -> high V Spearman |r|, exact 0.0 EVPPI!
    # u_effect only affects :intervene -> modest Spearman |r| on :intervene, HUGE EVPPI!
    sv_outcomes = (;
        intervene = 10.0 + u_common + 3.0 * u_effect + v_storm,
        status_quo = 10.0 + u_common + v_storm,
    )
    sv = mc_sensitivity_vs_voi(
        sv_outcomes,
        (; v_storm = v_storm),
        (; u_common = u_common, u_effect = u_effect);
        focal_action = :intervene,
        method = DecisionAnalysis.StrongOakley(; blocks = 10),
        baseline = :status_quo
    )
    @test sv isa MCSensitivityVOI
    @test Tables.istable(sv)
    @test length(Tables.rows(sv)) == 3
    ct_sv = Tables.columntable(sv)
    @test Set(ct_sv.parameter) == Set([:v_storm, :u_common, :u_effect])
    @test occursin("MCSensitivityVOI", sprint(show, MIME("text/plain"), sv))

    row_v = first(r for r in sv.rows if r.parameter === :v_storm)
    row_uc = first(r for r in sv.rows if r.parameter === :u_common)
    row_ue = first(r for r in sv.rows if r.parameter === :u_effect)

    @test row_v.dimension === :V
    @test row_v.evppi == 0.0
    @test row_v.evppi_share == 0.0
    @test abs(row_v.spearman_r) > 0.7

    @test row_uc.dimension === :U
    @test abs(row_uc.spearman_r) > abs(row_ue.spearman_r)
    @test row_ue.evppi > row_uc.evppi + 0.5
    @test row_ue.voi_rank == 1

    @test sv.has_priority_inversion
    kinds = Set(inv.kind for inv in sv.priority_inversions)
    @test :aleatory_vs_epistemic in kinds
    @test :epistemic_rank_reversal in kinds

    # Empty v_nodes works cleanly too
    sv_u_only = mc_sensitivity_vs_voi(
        sv_outcomes, (;), (; u_common = u_common, u_effect = u_effect);
        focal_action = :intervene,
        method = DecisionAnalysis.StrongOakley(; blocks = 10)
    )
    @test sv_u_only.tornado_v === nothing
    @test length(sv_u_only.rows) == 2

    # Validation errors
    @test_throws ArgumentError mc_decision_problem((;), u_nodes)
    @test_throws ArgumentError mc_sensitivity_vs_voi(
        sv_outcomes, (; u_common = v_storm), (; u_common = u_common)
    )
    @test_throws ArgumentError mc_sensitivity_vs_voi(
        sv_outcomes, (; v_storm = v_storm), (; u_common = u_common);
        focal_action = :nonexistent
    )
end
