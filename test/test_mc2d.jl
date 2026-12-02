# Comprehensive unit tests for the CRAN mc2d-compatible two-dimensional (second-order)
# Monte Carlo engine: MCNode, mc_data, mc_stoc (LHS & truncation), mc_probtree, mc_apply,
# Iman-Conover cor_nodes, MCModel, mc_summary, mc_ecdf_envelope, mc_prob,
# tornado_variability, tornado_uncertainty, and DecisionAnalysis EVPI/EVPPI bridge.

@testset "Two-dimensional (second-order) Monte Carlo engine (mc2d)" begin
    # ------------------------------------------------------------------
    # 1. MCNode, accessors, mc_data & arithmetic type/shape promotion
    # ------------------------------------------------------------------
    @testset "MCNode construction, mc_data & arithmetic promotion" begin
        n0 = mc_data(2.5; type = :zero)
        nv = mc_data([1.0, 2.0, 3.0, 4.0]; type = :V)
        nu = mc_data([10.0, 20.0, 30.0]; type = :U)
        nvu = mc_data([1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0; 10.0 11.0 12.0]; type = :VU)

        @test mc_type(n0) === :zero && mc_dims(n0) == (1, 1, 1)
        @test mc_type(nv) === :V && ndvar(nv) == 4 && ndunc(nv) == 1 && nvariates(nv) == 1
        @test mc_type(nu) === :U && ndvar(nu) == 1 && ndunc(nu) == 3
        @test mc_type(nvu) === :VU && size(nvu) == (4, 3, 1) && eltype(nvu) === Float64
        @test nvu[2, 3, 1] == 6.0

        # Exact mc2d type promotion rules
        @test mc_type(n0 + nv) === :V && mc_dims(n0 + nv) == (4, 1, 1)
        @test mc_type(n0 * nu) === :U && mc_dims(n0 * nu) == (1, 3, 1)
        sum_vu = nv + nu
        @test mc_type(sum_vu) === :VU && mc_dims(sum_vu) == (4, 3, 1)
        @test sum_vu[3, 2, 1] == 3.0 + 20.0
        @test mc_type(nv * nvu) === :VU && (nv * nvu)[2, 3, 1] == 2.0 * 6.0
        @test mc_type(nu / nvu) === :VU && isapprox((nu / nvu)[2, 3, 1], 30.0 / 6.0)
        @test mc_type(2.0 * nv - 1.0) === :V && (2.0 * nv - 1.0)[4, 1, 1] == 7.0
        @test mc_type(-nu) === :U && (-nu)[1, 2, 1] == -20.0
        @test mc_type(exp(log(nv))) === :V && isapprox(exp(log(nv))[3, 1, 1], 3.0)
        @test isapprox(sqrt(nv^2)[3, 1, 1], 3.0; atol = 1.0e-14)
        @test abs(-nv) == nv
        @test clamp(nv, 2.0, 3.0)[:, 1, 1] == [2.0, 2.0, 3.0, 3.0]
        @test min(nv, 2.5)[:, 1, 1] == [1.0, 2.0, 2.5, 2.5]
        @test max(nv, 2.5)[:, 1, 1] == [2.5, 2.5, 3.0, 4.0]
        @test mc_apply((a, b) -> a + 2 * b, nv, nu)[2, 3, 1] == 2.0 + 60.0

        # Validation & dimension mismatch errors
        @test_throws ArgumentError MCNode(ones(2, 2, 1), :V)
        @test_throws ArgumentError MCNode(ones(2, 2, 1), :U)
        @test_throws ArgumentError MCNode(ones(2, 1, 1), :zero)
        @test_throws DimensionMismatch nv + mc_data([1.0, 2.0]; type = :V)
    end

    # ------------------------------------------------------------------
    # 2. mc_stoc: distributions, FittedElicitation, pools, hierarchical, LHS & truncation
    # ------------------------------------------------------------------
    @testset "mc_stoc, LHS variance reduction & truncation" begin
        # Direct distributions, FittedElicitation, LinearPool, EmpiricalContinuous/Discrete
        d_pert = fit_beta_pert(0.1, 0.4, 0.9)
        lp = LinearPool([PERT(0.1, 0.3, 0.7), PERT(0.2, 0.6, 0.9)], [0.5, 0.5])
        n_pert = mc_stoc(d_pert, :U; nsu = 200, rng = Xoshiro(10))
        n_lp = mc_stoc(lp, :V; nsv = 300, rng = Xoshiro(11))
        n_emp = mc_stoc(
            EmpiricalDiscrete([1, 2, 3], [0.2, 0.5, 0.3]), :V; nsv = 200,
            rng = Xoshiro(12)
        )
        @test mc_type(n_pert) === :U && ndunc(n_pert) == 200
        @test mc_type(n_lp) === :V && ndvar(n_lp) == 300
        @test all(x -> x in (1.0, 2.0, 3.0), n_emp.data)

        # Deterministic reproducibility
        @test mc_stoc(Normal(5.0, 2.0), :V; nsv = 100, rng = Xoshiro(99)) ==
            mc_stoc(Normal(5.0, 2.0), :V; nsv = 100, rng = Xoshiro(99))

        # Hierarchical constructor inferring nsu from :U arguments
        mu_u = mc_stoc(Normal(10.0, 2.0), :U; nsu = 80, rng = Xoshiro(1))
        sd_u = mc_stoc(Uniform(0.5, 1.5), :U; nsu = 80, rng = Xoshiro(2))
        x_vu = mc_stoc(Normal, :VU, mu_u, sd_u; nsv = 400, rng = Xoshiro(3))
        @test mc_type(x_vu) === :VU && mc_dims(x_vu) == (400, 80, 1)
        # Slice means track mu_u closely across U
        slice_means = [mean(x_vu[:, u, 1]) for u in 1:80]
        @test cor(slice_means, vec(mu_u.data)) > 0.98

        # Hierarchical PERT constructor
        m_u = mc_stoc(Uniform(0.3, 0.6), :U; nsu = 50, rng = Xoshiro(4))
        p_vu = mc_stoc(PERT, :VU, 0.1, m_u, 0.9; nsv = 200, rng = Xoshiro(5))
        @test mc_dims(p_vu) == (200, 50, 1)
        @test all(x -> 0.1 <= x <= 0.9, p_vu.data)

        # LHS variance reduction vs crude Monte Carlo across 40 trials
        mc_means = [
            mean(
                mc_stoc(
                    Normal(0.0, 1.0), :V; nsv = 200, lhs = false,
                    rng = Xoshiro(100 + s)
                ).data
            ) for s in 1:40
        ]
        lhs_means = [
            mean(
                mc_stoc(
                    Normal(0.0, 1.0), :V; nsv = 200, lhs = true,
                    rng = Xoshiro(200 + s)
                ).data
            ) for s in 1:40
        ]
        @test var(lhs_means) < 0.05 * var(mc_means)

        # Exact inverse-CDF truncation (continuous Half-Normal mean = sqrt(2/pi) & discrete)
        hn = mc_stoc(
            Normal(0.0, 1.0), :V; nsv = 5000, lhs = true, rtrunc = true, linf = 0.0,
            lsup = Inf, rng = Xoshiro(7)
        )
        @test all(>=(0.0), hn.data)
        @test isapprox(mean(hn.data), sqrt(2.0 / π); atol = 0.01)

        tr_box = mc_stoc(
            Normal(0.0, 1.0), :V; nsv = 1000, rtrunc = true, linf = -1.0, lsup = 1.5,
            rng = Xoshiro(8)
        )
        @test all(x -> -1.0 <= x <= 1.5, tr_box.data)

        tr_disc = mc_stoc(
            Binomial(10, 0.5), :V; nsv = 1000, rtrunc = true, linf = 3, lsup = 7,
            rng = Xoshiro(9)
        )
        @test all(x -> 3.0 <= x <= 7.0, tr_disc.data)

        @test_throws ArgumentError mc_stoc(
            Normal(0.0, 1.0), :V; rtrunc = true, linf = 5.0,
            lsup = 2.0
        )
        @test_throws ArgumentError mc_stoc(Normal, :U, n_lp)  # :U cannot depend on :V
    end

    # ------------------------------------------------------------------
    # 3. mc_probtree (fixed & uncertain branch probabilities)
    # ------------------------------------------------------------------
    @testset "mc_probtree" begin
        b1 = mc_stoc(Normal(0.0, 0.5), :V; nsv = 2000, rng = Xoshiro(11))
        b2 = mc_stoc(Normal(10.0, 0.5), :V; nsv = 2000, rng = Xoshiro(12))
        mix_v = mc_probtree([0.3, 0.7], [b1, b2]; rng = Xoshiro(13))
        @test mc_type(mix_v) === :V && ndvar(mix_v) == 2000
        @test isapprox(mean(mix_v.data), 7.0; atol = 0.25)

        p_u = mc_stoc(Uniform(0.1, 0.9), :U; nsu = 60, rng = Xoshiro(14))
        mix_vu = mc_probtree([1.0 - p_u, p_u], [b1, b2]; rng = Xoshiro(15))
        @test mc_type(mix_vu) === :VU && mc_dims(mix_vu) == (2000, 60, 1)
        mix_means = [mean(mix_vu[:, u, 1]) for u in 1:60]
        @test cor(mix_means, vec(p_u.data)) > 0.99
    end

    # ------------------------------------------------------------------
    # 4. Iman & Conover (1982) cor_nodes (exact marginal preservation & target accuracy)
    # ------------------------------------------------------------------
    @testset "Iman-Conover cor_nodes" begin
        x1 = mc_stoc(LogNormal(0.0, 0.6), :V; nsv = 1000, rng = Xoshiro(21))
        x2 = mc_stoc(PERT(1.0, 3.0, 10.0), :V; nsv = 1000, rng = Xoshiro(22))
        x3 = mc_stoc(Gamma(3.0, 2.0), :V; nsv = 1000, rng = Xoshiro(23))

        # 2-node scalar positive and negative rank correlations
        c1, c2 = cor_nodes(x1, x2; target = 0.85, method = :spearman, rng = Xoshiro(24))
        @test sort(vec(c1.data)) == sort(vec(x1.data))  # exact bit-for-bit marginal multiset!
        @test sort(vec(c2.data)) == sort(vec(x2.data))
        rho_pos = ExpertElicitation._cor_pair(vec(c1.data), vec(c2.data), :spearman)
        @test isapprox(rho_pos, 0.85; atol = 0.03)

        n1, n2 = cor_nodes(x1, x2; target = -0.75, method = :spearman, rng = Xoshiro(25))
        @test sort(vec(n1.data)) == sort(vec(x1.data))
        rho_neg = ExpertElicitation._cor_pair(vec(n1.data), vec(n2.data), :spearman)
        @test isapprox(rho_neg, -0.75; atol = 0.03)

        # 3-node PD correlation matrix
        C3 = [1.0 0.7 -0.4; 0.7 1.0 -0.2; -0.4 -0.2 1.0]
        y1, y2, y3 = cor_nodes(x1, x2, x3; target = C3, method = :spearman, rng = Xoshiro(26))
        @test sort(vec(y1.data)) == sort(vec(x1.data))
        @test sort(vec(y2.data)) == sort(vec(x2.data))
        @test sort(vec(y3.data)) == sort(vec(x3.data))
        @test isapprox(
            ExpertElicitation._cor_pair(vec(y1.data), vec(y2.data), :spearman),
            0.7; atol = 0.03
        )
        @test isapprox(
            ExpertElicitation._cor_pair(vec(y1.data), vec(y3.data), :spearman),
            -0.4; atol = 0.03
        )
        @test isapprox(
            ExpertElicitation._cor_pair(vec(y2.data), vec(y3.data), :spearman),
            -0.2; atol = 0.03
        )

        # :U and :VU nodes (independent per-uncertainty-slice reordering)
        u1 = mc_stoc(Normal(0.0, 1.0), :U; nsu = 200, rng = Xoshiro(27))
        u2 = mc_stoc(Normal(0.0, 1.0), :U; nsu = 200, rng = Xoshiro(28))
        cu1, cu2 = cor_nodes(u1, u2; target = 0.8, rng = Xoshiro(29))
        @test sort(vec(cu1.data)) == sort(vec(u1.data))
        @test isapprox(
            ExpertElicitation._cor_pair(vec(cu1.data), vec(cu2.data), :spearman),
            0.8; atol = 0.05
        )

        vu1 = mc_stoc(Normal(0.0, 1.0), :VU; nsv = 200, nsu = 15, rng = Xoshiro(30))
        vu2 = mc_stoc(Exponential(1.0), :VU; nsv = 200, nsu = 15, rng = Xoshiro(31))
        cvu1, cvu2 = cor_nodes(vu1, vu2; target = 0.75, rng = Xoshiro(32))
        for u in 1:15
            @test sort(cvu1[:, u, 1]) == sort(vu1[:, u, 1])
            @test sort(cvu2[:, u, 1]) == sort(vu2[:, u, 1])
            @test isapprox(
                ExpertElicitation._cor_pair(
                    cvu1[:, u, 1], cvu2[:, u, 1],
                    :spearman
                ), 0.75; atol = 0.06
            )
        end

        @test_throws ArgumentError cor_nodes(mc_data(1.0), mc_data(2.0); target = 0.5)
        @test_throws ArgumentError cor_nodes(x1, x2; target = [1.0 1.2; 1.2 1.0])
    end

    # ------------------------------------------------------------------
    # 5. Pouillot & Delignette-Muller (2010) Dose-Response 2D-MC Risk Model
    # ------------------------------------------------------------------
    @testset "Pouillot & Delignette-Muller (2010) 2D-MC QMRA risk model" begin
        nsv = 400
        nsu = 80
        # Epistemic uncertainty in log10 pathogen concentration mean & SD, plus infectivity r
        conc_mean_u = mc_stoc(PERT(-2.5, -1.5, -0.5), :U; nsu, lhs = true, rng = Xoshiro(101))
        conc_sd_u = mc_stoc(Uniform(0.4, 0.9), :U; nsu, lhs = true, rng = Xoshiro(102))
        r_u = mc_stoc(LogNormal(log(0.015), 0.7), :U; nsu, lhs = true, rng = Xoshiro(103))
        # Aleatory variability in serving mass (g) and per-serving concentration (CFU/g)
        serving_v = mc_stoc(
            LogNormal(log(100.0), 0.35), :V; nsv, lhs = true,
            rng = Xoshiro(104)
        )
        log_conc_vu = mc_stoc(
            Normal, :VU, conc_mean_u, conc_sd_u; nsv, lhs = true,
            rng = Xoshiro(105)
        )
        conc_vu = 10.0^log_conc_vu
        dose_vu = conc_vu * serving_v
        risk_vu = 1.0 - exp(-r_u * dose_vu)

        qmra = MCModel(
            :conc_mean => conc_mean_u, :conc_sd => conc_sd_u, :r => r_u,
            :serving => serving_v, :dose => dose_vu, :risk => risk_vu
        )
        @test keys(qmra) == [:conc_mean, :conc_sd, :r, :serving, :dose, :risk]
        @test ndvar(qmra) == nsv && ndunc(qmra) == nsu
        @test haskey(qmra, :risk) && qmra[:risk] == risk_vu
        @test MCModel(; conc_mean = conc_mean_u, risk = risk_vu)[:risk] == risk_vu

        # 2D summaries across all node types (:VU, :V, :U, :zero)
        sum_all = mc_summary(qmra)
        @test length(sum_all) == 6
        s_risk = mc_summary(risk_vu; name = :risk)
        @test s_risk isa MCSummary
        @test all(s_risk.lower .<= s_risk.median .<= s_risk.upper)
        @test s_risk.upper[1] > s_risk.lower[1]  # genuine epistemic uncertainty
        s_serv = mc_summary(serving_v; name = :serving)
        @test s_serv.lower == s_serv.median == s_serv.upper  # pure :V has no U spread
        s_zero = mc_summary(mc_data(3.0; type = :zero); name = :c)
        @test s_zero.median[1] == 3.0 && s_zero.median[2] == 0.0

        # 2D ECDF quantile envelope
        env = mc_ecdf_envelope(risk_vu; probs = [0.05, 0.25, 0.5, 0.75, 0.95])
        @test all(env.lower .<= env.median .<= env.upper)
        @test issorted(env.median) && issorted(env.lower) && issorted(env.upper)

        # Exceedance probability mc_prob
        pr_gt = mc_prob(risk_vu, 0.05; direction = :gt)
        pr_le = mc_prob(risk_vu, 0.05; direction = :le)
        @test length(pr_gt.draws) == nsu
        @test pr_gt.lower <= pr_gt.median <= pr_gt.upper
        @test isapprox(pr_gt.draws .+ pr_le.draws, ones(nsu); atol = 1.0e-14)
        @test isapprox(pr_gt.mean + pr_le.mean, 1.0; atol = 1.0e-14)

        # Tables.jl interfaces & plain-text show
        @test Tables.istable(typeof(qmra))
        @test length(collect(Tables.rows(MCModel(:serving => serving_v, :r => r_u)))) ==
            nsv * nsu
        @test Tables.istable(typeof(s_risk))
        @test length(collect(Tables.rows(s_risk))) == length(s_risk.stat_names)
        for obj in (risk_vu, qmra, s_risk)
            @test !isempty(sprint(show, MIME("text/plain"), obj))
        end
    end

    # ------------------------------------------------------------------
    # 6. Tornado Variability vs Uncertainty Driver Separation & DecisionAnalysis VOI Bridge
    # ------------------------------------------------------------------
    @testset "tornado_variability, tornado_uncertainty & mc_to_sample_belief -> EVPI/EVPPI" begin
        nsv = 300
        nsu = 150
        # Construct clear separation of V and U drivers:
        # y = (5 * v_big + 0.3 * v_small) + (4 * u_big + 0.25 * u_small)
        v_big = mc_stoc(Normal(0.0, 1.0), :V; nsv, lhs = true, rng = Xoshiro(301))
        v_small = mc_stoc(Normal(0.0, 1.0), :V; nsv, lhs = true, rng = Xoshiro(302))
        u_big = mc_stoc(Normal(0.0, 1.0), :U; nsu, lhs = true, rng = Xoshiro(303))
        u_small = mc_stoc(Normal(0.0, 1.0), :U; nsu, lhs = true, rng = Xoshiro(304))
        y_vu = (5.0 * v_big + 0.3 * v_small) + (4.0 * u_big + 0.25 * u_small)

        model = MCModel(
            :v_big => v_big, :v_small => v_small, :u_big => u_big,
            :u_small => u_small, :y => y_vu
        )

        # Variability tornado identifies v_big >> v_small across Spearman, Kendall, Pearson
        for meth in (:spearman, :kendall, :pearson)
            tv = tornado_variability(model, :y; method = meth)
            @test tv isa TornadoResult
            @test tv.inputs == [:v_big, :v_small]
            @test tv.median[1] > 0.85
            @test abs(tv.median[2]) < 0.25
            @test Tables.istable(typeof(tv))
            @test length(collect(Tables.rows(tv))) == 2
            @test !isempty(sprint(show, MIME("text/plain"), tv))
        end

        # Uncertainty tornado identifies u_big >> u_small across mean, q50, q95
        tu = tornado_uncertainty(
            model, :y; probs = [0.5, 0.95], include_mean = true,
            method = :spearman
        )
        @test tu isa TornadoUncertaintyResult
        @test tu.inputs == [:u_big, :u_small]
        @test tu.stat_names == [:mean, :q50, :q95]
        @test all(tu.correlations[1, :] .> 0.95)
        @test all(abs.(tu.correlations[2, :]) .< 0.3)
        @test Tables.istable(typeof(tu))
        @test length(collect(Tables.rows(tu))) == 6
        @test !isempty(sprint(show, MIME("text/plain"), tu))

        # Live DecisionAnalysis.jl 2D-MC bridge: mc_to_sample_belief -> evpi & evppi!
        sb = mc_to_sample_belief(model; inputs = [:u_big, :u_small, :y], stat = :mean)
        @test sb isa DecisionAnalysis.SampleBelief
        @test length(sb) == nsu
        @test keys(sb.draws) == (:u_big, :u_small, :y)

        # Also test prob=0.95, threshold=..., and single-node mc_to_sample_belief
        sb_q95 = mc_to_sample_belief(model; inputs = [:u_big, :y], prob = 0.95)
        @test mean(sb_q95.draws.y) > mean(sb.draws.y)
        sb_thr = mc_to_sample_belief(model; inputs = [:u_big, :y], threshold = 2.0)
        @test all(p -> 0.0 <= p <= 1.0, sb_thr.draws.y)
        @test sb_thr.draws.u_big == vec(u_big.data)  # :U draws preserved intact!
        sb_node = mc_to_sample_belief(y_vu; name = :exceed, threshold = 2.0)
        @test sb_node.draws.exceed == sb_thr.draws.y

        # Decision problem: :status_quo pays -max(0, y_mean), :mitigate costs 1.8 to halve damage
        y_draws = sb.draws.y
        Q = Matrix{Float64}(undef, 2, nsu)
        for u in 1:nsu
            dmg = max(0.0, y_draws[u])
            Q[1, u] = -dmg
            Q[2, u] = -1.8 - 0.4 * dmg
        end
        pt = DecisionAnalysis.PayoffTable([:status_quo, :mitigate], sb.states, Q)
        dp = DecisionAnalysis.DecisionProblem(pt, sb)

        val_evpi = DecisionAnalysis.evpi(dp)
        est_evppi_big = DecisionAnalysis.evppi(dp, :u_big)
        est_evppi_small = DecisionAnalysis.evppi(dp, :u_small)
        @test est_evppi_big isa DecisionAnalysis.VOIEstimate
        @test val_evpi > 0.1
        @test est_evppi_big.value > 0.5 * val_evpi
        @test est_evppi_big.value > est_evppi_small.value
        @test est_evppi_small.value >= -1.0e-6
    end
end
