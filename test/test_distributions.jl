# Comprehensive unit tests for PERT/ModifiedPERT, Metalog, Kumaraswamy, Trapezoidal,
# LogitNormal, SplitNormal, quantile fitting, and ecosystem interop.

function _simpson_integrate(f, a::Float64, b::Float64; n::Int = 2000)
    iseven(n) || (n += 1)
    h = (b - a) / n
    s = f(a) + f(b)
    for i in 1:(n - 1)
        s += (isodd(i) ? 4.0 : 2.0) * f(a + i * h)
    end
    return s * h / 3.0
end

function _quantile_simpson_integrate(
        d::Distributions.ContinuousUnivariateDistribution, f;
        n_per_panel::Int = 200
    )
    if d isa EmpiricalContinuous
        tot = 0.0
        for k in 1:(length(d.knots) - 1)
            a = Float64(d.knots[k])
            b = Float64(d.knots[k + 1])
            eps_k = 1.0e-12 * (b - a)
            tot += _simpson_integrate(f, a + eps_k, b - eps_k; n = n_per_panel)
        end
        return tot
    end
    ps = (
        1.0e-13, 1.0e-11, 1.0e-9, 1.0e-7, 1.0e-5, 1.0e-3, 1.0e-2, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99,
        1.0 - 1.0e-3, 1.0 - 1.0e-5, 1.0 - 1.0e-7, 1.0 - 1.0e-9, 1.0 - 1.0e-11, 1.0 - 1.0e-13,
    )
    qs = Float64[Float64(quantile(d, p)) for p in ps]
    tot = 0.0
    for k in 1:(length(qs) - 1)
        a = qs[k]
        b = qs[k + 1]
        (isfinite(a) && isfinite(b) && b > a) || continue
        tot += _simpson_integrate(f, a, b; n = n_per_panel)
    end
    return tot
end

function _check_dist_invariants(
        d::Distributions.ContinuousUnivariateDistribution;
        cdf_tol::Float64 = 1.0e-12,
        moment_tol::Float64 = 1.0e-4,
        check_moments::Bool = true,
        rng_seed::Int = 2026
    )
    # 1. PDF integrates to 1 via quantile-panelled Simpson quadrature in x-space
    mass = _quantile_simpson_integrate(d, x -> pdf(d, x))
    @test isapprox(mass, 1.0; atol = 1.0e-5)

    # 2. CDF <-> quantile round-trip & pdf == exp(logpdf)
    for p in (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
        x = quantile(d, p)
        @test isfinite(x)
        @test insupport(d, x)
        @test isapprox(cdf(d, x), p; atol = cdf_tol)
        @test isapprox(quantile(d, cdf(d, x)), x; rtol = 1.0e-10, atol = 1.0e-11)
        px = pdf(d, x)
        lpx = logpdf(d, x)
        @test px >= 0.0 && isfinite(px)
        @test isapprox(exp(lpx), px; rtol = 1.0e-11, atol = 1.0e-13)
    end

    # Endpoint quantiles and out-of-support checks
    @test quantile(d, 0.0) == minimum(d)
    @test quantile(d, 1.0) == maximum(d)
    @test_throws DomainError quantile(d, -0.01)
    @test_throws DomainError quantile(d, 1.01)
    if isfinite(minimum(d))
        @test !insupport(d, minimum(d) - 1.0)
        @test pdf(d, minimum(d) - 1.0) == 0.0
        @test logpdf(d, minimum(d) - 1.0) == -Inf
        @test cdf(d, minimum(d) - 1.0) == 0.0
    end
    if isfinite(maximum(d))
        @test !insupport(d, maximum(d) + 1.0)
        @test pdf(d, maximum(d) + 1.0) == 0.0
        @test logpdf(d, maximum(d) + 1.0) == -Inf
        @test cdf(d, maximum(d) + 1.0) == 1.0
    end

    # 3. Deterministic seeded sampling & moment parity
    rng1 = Xoshiro(rng_seed)
    rng2 = Xoshiro(rng_seed)
    draws1 = [rand(rng1, d) for _ in 1:40]
    draws2 = [rand(rng2, d) for _ in 1:40]
    @test draws1 == draws2
    @test all(x -> insupport(d, x), draws1)

    if check_moments
        q_mean = _quantile_simpson_integrate(d, x -> x * pdf(d, x))
        q_var = _quantile_simpson_integrate(d, x -> (x - q_mean)^2 * pdf(d, x))
        @test isapprox(mean(d), q_mean; rtol = moment_tol, atol = moment_tol)
        @test isapprox(var(d), q_var; rtol = moment_tol, atol = moment_tol)
    end
    return nothing
end

@testset "First-class elicitation distributions (PERT, Metalog, BoundedKumaraswamy, Trapezoidal, BoundedLogitNormal, SplitNormal, Empirical)" begin
    # ------------------------------------------------------------------
    # 0. Zero export clash with Distributions.jl
    # ------------------------------------------------------------------
    @testset "Zero export clash with Distributions.jl" begin
        clash = intersect(Set(names(Distributions)), Set(names(ExpertElicitation)))
        @test isempty(clash)
        # Unqualified bindings resolve cleanly when both packages are `using`-ed
        @test PERT === ExpertElicitation.PERT
        @test ModifiedPERT === ExpertElicitation.ModifiedPERT
        @test Metalog === ExpertElicitation.Metalog
        @test BoundedKumaraswamy === ExpertElicitation.BoundedKumaraswamy
        @test Trapezoidal === ExpertElicitation.Trapezoidal
        @test BoundedLogitNormal === ExpertElicitation.BoundedLogitNormal
        @test SplitNormal === ExpertElicitation.SplitNormal
        @test EmpiricalContinuous === ExpertElicitation.EmpiricalContinuous
        @test EmpiricalDiscrete === ExpertElicitation.EmpiricalDiscrete
    end
    # ------------------------------------------------------------------
    # 1. PERT / ModifiedPERT & fit_pert_quantiles
    # ------------------------------------------------------------------
    @testset "PERT & ModifiedPERT" begin
        for lam in (2.0, 4.0, 6.0)
            a, m, b = 10.0, 18.0, 40.0
            d = PERT(a, m, b, lam)
            @test d isa PERT{Float64}
            @test ModifiedPERT(a, m, b, lam) == d
            @test params(d) == (a, m, b, lam)
            @test Distributions.partype(d) === Float64
            @test mode(d) == m
            expected_mean = (a + lam * m + b) / (lam + 2.0)
            expected_var = (expected_mean - a) * (b - expected_mean) / (lam + 3.0)
            @test isapprox(mean(d), expected_mean; atol = 1.0e-14)
            @test isapprox(var(d), expected_var; atol = 1.0e-14)
            alpha = 1.0 + lam * (m - a) / (b - a)
            beta = 1.0 + lam * (b - m) / (b - a)
            @test isapprox(skewness(d), skewness(Beta(alpha, beta)); atol = 1.0e-14)
            @test isapprox(kurtosis(d), kurtosis(Beta(alpha, beta)); atol = 1.0e-14)
            _check_dist_invariants(d; moment_tol = 1.0e-5)
        end

        # Default lambda = 4.0 and Float32 promotion
        d_def = PERT(0, 2, 10)
        @test d_def == PERT(0.0, 2.0, 10.0, 4.0)
        d_f32 = PERT(0.0f0, 0.3f0, 1.0f0)
        @test d_f32 isa PERT{Float32}
        @test d_f32.λ === 4.0f0

        # Boundary modes (m == a and m == b)
        d_left = PERT(0.0, 0.0, 5.0, 4.0)
        d_right = PERT(0.0, 5.0, 5.0, 4.0)
        @test isapprox(pdf(d_left, 0.0), 5.0 / 5.0; atol = 1.0e-14)
        @test isapprox(pdf(d_right, 5.0), 5.0 / 5.0; atol = 1.0e-14)
        _check_dist_invariants(d_left; moment_tol = 1.0e-4)
        _check_dist_invariants(d_right; moment_tol = 1.0e-4)

        # fit_beta_pert returns PERT directly
        fbp = fit_beta_pert(10.0, 18.0, 40.0; lambda = 4.0)
        @test fbp.distribution isa PERT{Float64}
        @test fbp.distribution == PERT(10.0, 18.0, 40.0, 4.0)

        # Validation errors
        @test_throws QuantileOrderError PERT(20.0, 10.0, 30.0)
        @test_throws QuantileOrderError PERT(10.0, 10.0, 10.0)
        @test_throws ArgumentError PERT(0.0, 0.5, 1.0, 0.0)
        @test_throws ArgumentError PERT(0.0, 0.5, 1.0, -2.0)

        # fit_pert_quantiles: exact unconstrained recovery (< 1e-10) for :mode and :median
        for (l, c, h, conf, lam) in (
                (0.2, 0.35, 0.7, 0.8, 4.0),
                (10.0, 22.0, 28.0, 0.9, 4.0),
                (5.0, 12.0, 30.0, 0.8, 6.0),
                (1.0, 5.0, 9.0, 0.5, 2.0),
            )
            p_lo = 0.5 * (1.0 - conf)
            p_hi = 0.5 * (1.0 + conf)
            fm = fit_pert_quantiles(l, c, h; confidence = conf, lambda = lam, center = :mode)
            @test fm.distribution isa PERT
            @test isapprox(mode(fm.distribution), c; atol = 1.0e-12)
            @test isapprox(quantile(fm.distribution, p_lo), l; atol = 1.0e-10)
            @test isapprox(quantile(fm.distribution, p_hi), h; atol = 1.0e-10)
            @test fm.ssq < 1.0e-20
        end

        fmed = fit_pert_quantiles(
            10.0, 18.0, 30.0; confidence = 0.8, lambda = 4.0,
            center = :median
        )
        @test isapprox(quantile(fmed.distribution, 0.1), 10.0; atol = 1.0e-10)
        @test isapprox(quantile(fmed.distribution, 0.5), 18.0; atol = 1.0e-10)
        @test isapprox(quantile(fmed.distribution, 0.9), 30.0; atol = 1.0e-10)

        # Constrained physical bounds [0.0, 1.0] respected cleanly
        f_bnd = fit_pert_quantiles(0.05, 0.12, 0.55; confidence = 0.8, lower = 0.0, upper = 1.0)
        @test minimum(f_bnd.distribution) >= 0.0
        @test maximum(f_bnd.distribution) <= 1.0
        @test mode(f_bnd.distribution) == 0.12

        # IDEAEstimate & RescaledIDEAEstimate overloads
        ie = IDEAEstimate(
            0.2, 0.7, 0.4, 0.8; expert = :alice, variable = :surv, lower = 0.0,
            upper = 1.0
        )
        fe_ie = fit_pert_quantiles(ie)
        @test fe_ie.expert === :alice && fe_ie.variable === :surv
        @test minimum(fe_ie.distribution) >= 0.0 && maximum(fe_ie.distribution) <= 1.0
        re = idea_four_step_rescale(ie; target = 0.9, scale = :logit)
        fe_re = fit_pert_quantiles(re)
        @test fe_re.expert === :alice && fe_re.params.confidence == 0.9
    end

    # ------------------------------------------------------------------
    # 2. Metalog (all 4 boundedness variants, feasibility, fitting)
    # ------------------------------------------------------------------
    @testset "Metalog (Keelin 2016)" begin
        # 2a. Unbounded k = 2, 3, 4: analytic mean & var match Gauss-Legendre & quadrature
        m2 = Metalog([10.0, 2.0])
        m3 = Metalog([10.0, 2.5, 1.2])
        m4 = Metalog([10.0, 2.5, 1.0, 0.8])
        for dm in (m2, m3, m4)
            @test is_feasible_metalog(dm)
            @test isapprox(median(dm), dm.a[1]; atol = 1.0e-14)
            # Cross-check analytical vs GL quadrature moments
            gl_m, gl_v = ExpertElicitation._metalog_moments_gl(dm)
            @test isapprox(mean(dm), gl_m; rtol = 1.0e-10, atol = 1.0e-10)
            @test isapprox(var(dm), gl_v; rtol = 1.0e-9, atol = 1.0e-9)
            _check_dist_invariants(dm; cdf_tol = 1.0e-13, moment_tol = 1.0e-4)
        end

        # 2b. Lower-bounded, upper-bounded, and doubly bounded variants
        m_lo = Metalog([1.0, 0.25, 0.08]; lower = 0.0)
        m_hi = Metalog([0.5, 0.22, -0.05]; upper = 100.0)
        m_bd = Metalog([0.2, 0.8, 0.25, 0.15]; lower = 0.0, upper = 1.0)
        m_bd_shifted = Metalog([-0.3, 0.6, 0.15, 0.2, -0.1]; lower = 10.0, upper = 50.0)
        for dm in (m_lo, m_hi, m_bd, m_bd_shifted)
            @test is_feasible_metalog(dm)
            _check_dist_invariants(dm; cdf_tol = 1.0e-13, moment_tol = 1.0e-4)
        end

        # Heavy-tailed semi-bounded moment existence checks
        m_heavy_lo = Metalog([0.0, 1.2]; lower = 0.0)
        @test mean(m_heavy_lo) == Inf
        @test var(m_heavy_lo) == Inf
        m_med_lo = Metalog([0.0, 0.6]; lower = 0.0)
        @test isfinite(mean(m_med_lo))
        @test var(m_med_lo) == Inf

        # 2c. Feasibility checks: exact k=2, k=3 boundary, and k >= 4 infeasible detection
        @test is_feasible_metalog([0.0, 1.0])
        @test !is_feasible_metalog([0.0, -0.5])
        @test is_feasible_metalog([0.0, 1.0, 1.66])
        @test !is_feasible_metalog([0.0, 1.0, 1.67])
        @test_throws ElicitationFitError Metalog([0.0, 1.0, 1.7])
        m_infeas = Metalog([0.0, 1.0, 1.7]; check_feasible = false)
        @test !is_feasible_metalog(m_infeas)
        @test !is_feasible_metalog([0.0, 1.0, 0.0, -5.0])  # dips negative in interior

        # 2d. fit_metalog exact quantile interpolation across all 4 boundedness types
        p5 = [0.05, 0.25, 0.5, 0.75, 0.95]
        # Unbounded (Normal quantiles)
        v_unb = [quantile(Normal(12.0, 3.0), p) for p in p5]
        fm_unb = fit_metalog(p5, v_unb)
        @test fm_unb.distribution isa Metalog
        @test length(fm_unb.distribution.a) == 5
        @test fm_unb.ssq < 1.0e-24
        for (p, v) in zip(p5, v_unb)
            @test isapprox(quantile(fm_unb.distribution, p), v; atol = 1.0e-11)
        end

        # Lower-bounded (LogNormal quantiles)
        v_lo = [quantile(LogNormal(1.0, 0.4), p) for p in p5]
        fm_lo = fit_metalog(p5, v_lo; lower = 0.0)
        @test minimum(fm_lo.distribution) == 0.0 && maximum(fm_lo.distribution) == Inf
        @test fm_lo.ssq < 1.0e-24
        for (p, v) in zip(p5, v_lo)
            @test isapprox(quantile(fm_lo.distribution, p), v; atol = 1.0e-11)
        end

        # Upper-bounded
        v_hi = [100.0 - quantile(LogNormal(1.0, 0.4), 1.0 - p) for p in p5]
        fm_hi = fit_metalog(p5, v_hi; upper = 100.0)
        @test minimum(fm_hi.distribution) == -Inf && maximum(fm_hi.distribution) == 100.0
        @test fm_hi.ssq < 1.0e-24

        # Doubly bounded (Beta quantiles)
        v_bd = [quantile(Beta(3.0, 5.0), p) for p in p5]
        fm_bd = fit_metalog(p5, v_bd; lower = 0.0, upper = 1.0)
        @test minimum(fm_bd.distribution) == 0.0 && maximum(fm_bd.distribution) == 1.0
        @test fm_bd.ssq < 1.0e-24

        # Infeasible high-order quantiles: auto_feasible steps down vs auto_feasible=false throws
        p_kink = [0.1, 0.2, 0.3, 0.8, 0.9]
        v_kink = [1.0, 1.01, 1.02, 50.0, 50.01]
        @test_throws ElicitationFitError fit_metalog(p_kink, v_kink; auto_feasible = false)
        fm_auto = fit_metalog(p_kink, v_kink; auto_feasible = true)
        @test is_feasible_metalog(fm_auto.distribution)
        @test length(fm_auto.distribution.a) < 5

        # Shift invariance of regularized metalog
        fm_r1 = fit_metalog(p5, v_unb; regularization = 0.1)
        fm_r2 = fit_metalog(p5, v_unb .+ 50.0; regularization = 0.1)
        @test isapprox(fm_r2.distribution.a[1] - fm_r1.distribution.a[1], 50.0; atol = 1.0e-12)
        @test isapprox(fm_r2.distribution.a[2:end], fm_r1.distribution.a[2:end]; atol = 1.0e-12)

        # Overloads: QuantileJudgement, RouletteJudgement, IDEAEstimate, RescaledIDEAEstimate
        qj = QuantileJudgement(
            [0.1, 0.5, 0.9], [0.15, 0.4, 0.72]; lower = 0.0, upper = 1.0,
            expert = :e1, variable = :p
        )
        @test fit_metalog(qj).ssq < 1.0e-24
        rj = RouletteJudgement(
            [0.0, 10.0, 20.0, 30.0, 40.0, 50.0], [1, 4, 8, 5, 2];
            expert = :e2, variable = :x
        )
        fm_rj = fit_metalog(rj)
        @test is_feasible_metalog(fm_rj.distribution)
        ie_m = IDEAEstimate(0.15, 0.72, 0.4, 0.8; expert = :e3, lower = 0.0, upper = 1.0)
        @test fit_metalog(ie_m).ssq < 1.0e-24
        @test fit_metalog(idea_four_step_rescale(ie_m; target = 0.9, scale = :logit)).ssq <
            1.0e-24
    end

    # ------------------------------------------------------------------
    # 3. BoundedKumaraswamy
    # ------------------------------------------------------------------
    @testset "BoundedKumaraswamy" begin
        k_unit = BoundedKumaraswamy(2.5, 4.0)
        k_shift = BoundedKumaraswamy(3.0, 2.0, 10.0, 30.0)
        @test params(k_unit) == (2.5, 4.0, 0.0, 1.0)
        @test minimum(k_shift) == 10.0 && maximum(k_shift) == 30.0
        _check_dist_invariants(k_unit; moment_tol = 1.0e-5)
        _check_dist_invariants(k_shift; moment_tol = 1.0e-5)

        # Cross-check unit BoundedKumaraswamy against Distributions.Kumaraswamy
        dk_ref = Distributions.Kumaraswamy(2.5, 4.0)
        @test isapprox(mean(k_unit), mean(dk_ref); atol = 1.0e-13)
        @test isapprox(var(k_unit), var(dk_ref); atol = 1.0e-13)
        for x in (0.1, 0.35, 0.65, 0.9)
            @test isapprox(pdf(k_unit, x), pdf(dk_ref, x); atol = 1.0e-13)
            @test isapprox(cdf(k_unit, x), cdf(dk_ref, x); atol = 1.0e-13)
        end

        # Mode check (peak exceeds immediate neighbours)
        mk = mode(k_shift)
        @test pdf(k_shift, mk) > pdf(k_shift, mk - 0.1)
        @test pdf(k_shift, mk) > pdf(k_shift, mk + 0.1)
        @test_throws DomainError mode(BoundedKumaraswamy(0.5, 2.0))

        # Exact reduction: BoundedKumaraswamy(1, b) == Beta(1, b)
        k_b1 = BoundedKumaraswamy(1.0, 3.5)
        b_ref = Beta(1.0, 3.5)
        @test isapprox(mean(k_b1), mean(b_ref); atol = 1.0e-14)
        @test isapprox(var(k_b1), var(b_ref); atol = 1.0e-14)
        for x in (0.0, 0.2, 0.5, 0.8, 1.0)
            @test isapprox(pdf(k_b1, x), pdf(b_ref, x); atol = 1.0e-13)
            @test isapprox(cdf(k_b1, x), cdf(b_ref, x); atol = 1.0e-13)
        end

        @test_throws ArgumentError BoundedKumaraswamy(0.0, 2.0)
        @test_throws QuantileOrderError BoundedKumaraswamy(2.0, 2.0, 5.0, 5.0)
    end

    # ------------------------------------------------------------------
    # 4. Trapezoidal (including exact Uniform & Triangular reductions)
    # ------------------------------------------------------------------
    @testset "Trapezoidal" begin
        t = Trapezoidal(2.0, 5.0, 9.0, 15.0)
        @test params(t) == (2.0, 5.0, 9.0, 15.0)
        @test mode(t) == 7.0
        _check_dist_invariants(t; cdf_tol = 1.0e-13, moment_tol = 1.0e-5)

        # Exact reduction to Uniform(a, d) when a == b && c == d
        tu = Trapezoidal(3.0, 3.0, 11.0, 11.0)
        u_ref = Uniform(3.0, 11.0)
        @test isapprox(mean(tu), mean(u_ref); atol = 1.0e-14)
        @test isapprox(var(tu), var(u_ref); atol = 1.0e-14)
        for x in (3.0, 5.0, 7.0, 11.0)
            @test isapprox(pdf(tu, x), pdf(u_ref, x); atol = 1.0e-14)
            @test isapprox(cdf(tu, x), cdf(u_ref, x); atol = 1.0e-14)
        end
        for p in (0.1, 0.5, 0.9)
            @test isapprox(quantile(tu, p), quantile(u_ref, p); atol = 1.0e-14)
        end

        # Exact reduction to TriangularDist(a, d, b) when b == c
        tt = Trapezoidal(1.0, 4.0, 4.0, 10.0)
        tri_ref = TriangularDist(1.0, 10.0, 4.0)
        @test isapprox(mean(tt), mean(tri_ref); atol = 1.0e-14)
        @test isapprox(var(tt), var(tri_ref); atol = 1.0e-14)
        @test mode(tt) == mode(tri_ref)
        for x in (1.0, 2.5, 4.0, 7.0, 10.0)
            @test isapprox(pdf(tt, x), pdf(tri_ref, x); atol = 1.0e-14)
            @test isapprox(cdf(tt, x), cdf(tri_ref, x); atol = 1.0e-14)
        end
        for p in (0.05, 0.3, 0.5, 0.8, 0.95)
            @test isapprox(quantile(tt, p), quantile(tri_ref, p); atol = 1.0e-13)
        end

        # Large-offset shift invariance (no floating-point cancellation)
        t_big = Trapezoidal(1.0e7 + 2.0, 1.0e7 + 5.0, 1.0e7 + 9.0, 1.0e7 + 15.0)
        @test isapprox(mean(t_big) - 1.0e7, mean(t); atol = 1.0e-9)
        @test isapprox(var(t_big), var(t); atol = 1.0e-9)

        @test_throws QuantileOrderError Trapezoidal(1.0, 5.0, 3.0, 6.0)
        @test_throws QuantileOrderError Trapezoidal(2.0, 2.0, 2.0, 2.0)
    end

    # ------------------------------------------------------------------
    # 5. BoundedLogitNormal
    # ------------------------------------------------------------------
    @testset "BoundedLogitNormal" begin
        ln1 = BoundedLogitNormal(0.4, 0.9)
        ln2 = BoundedLogitNormal(-0.8, 1.4, 10.0, 50.0)
        ln_sharp = BoundedLogitNormal(1.5, 8.0)
        for d in (ln1, ln2)
            _check_dist_invariants(d; cdf_tol = 1.0e-13, moment_tol = 1.0e-5)
        end
        @test isapprox(median(ln1), 1.0 / (1.0 + exp(-0.4)); atol = 1.0e-14)
        @test isapprox(median(ln2), 10.0 + 40.0 / (1.0 + exp(0.8)); atol = 1.0e-14)

        # Cross-check unit BoundedLogitNormal against Distributions.LogitNormal
        dln_ref = Distributions.LogitNormal(0.4, 0.9)
        for x in (0.1, 0.35, 0.65, 0.9)
            @test isapprox(pdf(ln1, x), pdf(dln_ref, x); atol = 1.0e-13)
            @test isapprox(cdf(ln1, x), cdf(dln_ref, x); atol = 1.0e-13)
        end

        # Monte Carlo parity for high-sigma (bimodal) BoundedLogitNormal
        rng = Xoshiro(77)
        mc = [rand(rng, ln_sharp) for _ in 1:40_000]
        @test isapprox(mean(ln_sharp), mean(mc); atol = 0.01)
        @test isapprox(var(ln_sharp), var(mc); atol = 0.01)

        @test_throws ArgumentError BoundedLogitNormal(0.0, 0.0)
        @test_throws QuantileOrderError BoundedLogitNormal(0.0, 1.0, 2.0, 1.0)
    end

    # ------------------------------------------------------------------
    # 6. SplitNormal & fit_split_normal
    # ------------------------------------------------------------------
    @testset "SplitNormal & fit_split_normal" begin
        # Exact reduction to Normal when σ_low == σ_high
        sn_sym = SplitNormal(5.0, 2.5, 2.5)
        n_ref = Normal(5.0, 2.5)
        @test isapprox(mean(sn_sym), mean(n_ref); atol = 1.0e-14)
        @test isapprox(var(sn_sym), var(n_ref); atol = 1.0e-14)
        @test isapprox(skewness(sn_sym), 0.0; atol = 1.0e-14)
        for x in (-2.0, 2.0, 5.0, 8.0, 12.0)
            @test isapprox(pdf(sn_sym, x), pdf(n_ref, x); atol = 1.0e-14)
            @test isapprox(logpdf(sn_sym, x), logpdf(n_ref, x); atol = 1.0e-14)
            @test isapprox(cdf(sn_sym, x), cdf(n_ref, x); atol = 1.0e-14)
        end
        for p in (0.05, 0.25, 0.5, 0.75, 0.95)
            @test isapprox(quantile(sn_sym, p), quantile(n_ref, p); atol = 1.0e-13)
        end

        # Asymmetric SplitNormal moments & Half-Normal skewness limit
        sn_asym = SplitNormal(10.0, 1.5, 4.0)
        _check_dist_invariants(sn_asym; cdf_tol = 1.0e-13, moment_tol = 1.0e-5)
        @test mode(sn_asym) == 10.0
        @test mean(sn_asym) > 10.0
        @test skewness(sn_asym) > 0.0
        # Quadrature check on skewness
        mu_sn = mean(sn_asym)
        sd_sn = std(sn_asym)
        q_skew = _simpson_integrate(
            x -> ((x - mu_sn) / sd_sn)^3 * pdf(sn_asym, x), -2.0,
            35.0; n = 4000
        )
        @test isapprox(skewness(sn_asym), q_skew; atol = 1.0e-5)

        sn_half = SplitNormal(0.0, 1.0e-9, 1.0)
        half_norm_skew = sqrt(2.0) * (4.0 - π) / (π - 2.0)^1.5
        @test isapprox(skewness(sn_half), half_norm_skew; atol = 1.0e-7)

        # fit_split_normal exact quantile recovery across symmetric, right- and left-skewed
        for (l, b, h, c) in (
                (10.0, 20.0, 30.0, 0.8),
                (10.0, 15.0, 35.0, 0.8),
                (5.0, 28.0, 32.0, 0.9),
                (-4.0, -1.0, 12.0, 0.95),
            )
            alpha = 0.5 * (1.0 - c)
            fs = fit_split_normal(l, b, h; confidence = c)
            d = fs.distribution
            @test d isa SplitNormal
            @test mode(d) == b
            @test isapprox(quantile(d, alpha), l; atol = 1.0e-11)
            @test isapprox(quantile(d, 1.0 - alpha), h; atol = 1.0e-11)
            @test isapprox(cdf(d, l), alpha; atol = 1.0e-12)
            @test isapprox(cdf(d, h), 1.0 - alpha; atol = 1.0e-12)
            @test fs.ssq < 1.0e-22
        end

        ie_sn = IDEAEstimate(10.0, 35.0, 16.0, 0.8; expert = :dana, variable = :yield)
        fs_ie = fit_split_normal(ie_sn)
        @test fs_ie.expert === :dana && fs_ie.ssq < 1.0e-22
        fs_re = fit_split_normal(idea_four_step_rescale(ie_sn; target = 0.9))
        @test fs_re.params.confidence == 0.9 && fs_re.ssq < 1.0e-22

        @test_throws QuantileOrderError fit_split_normal(10.0, 10.0, 20.0)
        @test_throws ArgumentError SplitNormal(0.0, -1.0, 1.0)
    end

    # ------------------------------------------------------------------
    # 7. EmpiricalContinuous & EmpiricalDiscrete (CRAN mc2d)
    # ------------------------------------------------------------------
    @testset "EmpiricalContinuous & EmpiricalDiscrete (mc2d)" begin
        # 7a. EmpiricalContinuous with explicit cumprobs
        ec = EmpiricalContinuous(0.0, 10.0, [2.0, 5.0, 8.0], [0.2, 0.65, 0.9])
        @test minimum(ec) == 0.0 && maximum(ec) == 10.0
        @test params(ec) == ([0.0, 2.0, 5.0, 8.0, 10.0], [0.0, 0.2, 0.65, 0.9, 1.0])
        @test isapprox(pdf(ec, 1.0), 0.2 / 2.0; atol = 1.0e-14)
        @test isapprox(pdf(ec, 3.5), 0.45 / 3.0; atol = 1.0e-14)
        @test isapprox(pdf(ec, 9.0), 0.1 / 2.0; atol = 1.0e-14)
        _check_dist_invariants(ec; cdf_tol = 1.0e-14, moment_tol = 1.0e-5)

        # Sample constructors (with and without explicit bounds, duplicates, Uniform reduction)
        ec_s = EmpiricalContinuous([5.0, 1.0, 3.0, 2.0, 4.0])
        @test minimum(ec_s) == 1.0 && maximum(ec_s) == 5.0
        @test isapprox(mean(ec_s), 3.0; atol = 1.0e-14)
        @test isapprox(var(ec_s), 16.0 / 12.0; atol = 1.0e-14)
        ec_u = EmpiricalContinuous([2.0, 10.0])
        @test isapprox(mean(ec_u), 6.0; atol = 1.0e-14)
        @test isapprox(var(ec_u), 64.0 / 12.0; atol = 1.0e-14)
        ec_dup = EmpiricalContinuous(0.0, 10.0, [2.0, 2.0, 5.0, 8.0])
        @test isapprox(cdf(ec_dup, 2.0), 0.4; atol = 1.0e-14)
        @test isapprox(cdf(ec_dup, 5.0), 0.6; atol = 1.0e-14)
        _check_dist_invariants(ec_dup; cdf_tol = 1.0e-14, moment_tol = 1.0e-5)

        # Flat zero-density interior segment handled cleanly
        ec_flat = EmpiricalContinuous(0.0, 10.0, [2.0, 6.0], [0.5, 0.5])
        @test pdf(ec_flat, 4.0) == 0.0 && logpdf(ec_flat, 4.0) == -Inf
        @test isapprox(cdf(ec_flat, 4.0), 0.5; atol = 1.0e-14)
        @test isapprox(quantile(ec_flat, 0.5), 2.0; atol = 1.0e-14)
        @test isapprox(quantile(ec_flat, 0.75), 8.0; atol = 1.0e-14)

        @test_throws QuantileOrderError EmpiricalContinuous(
            0.0, 10.0, [0.0, 5.0],
            [0.2, 0.8]
        )
        @test_throws QuantileOrderError EmpiricalContinuous(10.0, 0.0, [2.0, 5.0])

        # fit_elicited_distribution(..., family=:empirical) for QuantileJudgement & RouletteJudgement
        qj_emp = QuantileJudgement(
            [0.1, 0.5, 0.9], [0.18, 0.42, 0.72]; lower = 0.0,
            upper = 1.0
        )
        fe_q = fit_elicited_distribution(qj_emp; family = :empirical)
        @test fe_q.distribution isa EmpiricalContinuous
        @test fe_q.ssq < 1.0e-28
        rj_emp = RouletteJudgement([0.0, 10.0, 20.0, 30.0, 40.0], [0, 3, 5, 2])
        fe_r = fit_elicited_distribution(rj_emp; family = :empirical)
        @test fe_r.distribution isa EmpiricalContinuous
        @test fe_r.ssq < 1.0e-28
        @test pdf(fe_r.distribution, 5.0) == 0.0  # empty leading bin preserved
        @test isapprox(pdf(fe_r.distribution, 25.0), 0.5 / 10.0; atol = 1.0e-14)

        # 7b. EmpiricalDiscrete (duplicate collapsing, normalisation, Int & Float64)
        ed = EmpiricalDiscrete([3.0, 1.0, 3.0, 2.0, 5.0], [2.0, 1.0, 3.0, 4.0, 0.0])
        @test eltype(ed) === Float64
        @test support(ed) == [1.0, 2.0, 3.0]  # 0-weight 5.0 dropped; duplicates collapsed
        @test minimum(ed) == 1.0 && maximum(ed) == 3.0
        @test isapprox(pdf(ed, 1.0), 0.1; atol = 1.0e-14)
        @test isapprox(pdf(ed, 2.0), 0.4; atol = 1.0e-14)
        @test isapprox(pdf(ed, 3.0), 0.5; atol = 1.0e-14)
        @test pdf(ed, 2.5) == 0.0 && logpdf(ed, 2.5) == -Inf
        @test insupport(ed, 2.0) && !insupport(ed, 2.5)
        @test mode(ed) == 3.0
        @test isapprox(cdf(ed, 0.5), 0.0; atol = 1.0e-14)
        @test isapprox(cdf(ed, 1.0), 0.1; atol = 1.0e-14)
        @test isapprox(cdf(ed, 2.0), 0.5; atol = 1.0e-14)
        @test isapprox(cdf(ed, 3.0), 1.0; atol = 1.0e-14)
        @test quantile(ed, 0.0) == 1.0
        @test quantile(ed, 0.1) == 1.0
        @test quantile(ed, 0.11) == 2.0
        @test quantile(ed, 0.51) == 3.0
        @test quantile(ed, 1.0) == 3.0
        exp_m = 0.1 * 1.0 + 0.4 * 2.0 + 0.5 * 3.0
        exp_v = 0.1 * (1.0 - exp_m)^2 + 0.4 * (2.0 - exp_m)^2 + 0.5 * (3.0 - exp_m)^2
        @test isapprox(mean(ed), exp_m; atol = 1.0e-14)
        @test isapprox(var(ed), exp_v; atol = 1.0e-14)
        @test params(ed) == ([1.0, 2.0, 3.0], [0.1, 0.4, 0.5])

        # Frequency constructor with Int support + Monte Carlo parity
        ed_int = EmpiricalDiscrete([1, 2, 2, 3, 3, 3])
        @test eltype(ed_int) === Int
        @test typeof(rand(Xoshiro(1), ed_int)) === Int
        @test isapprox(pdf(ed_int, 3), 0.5; atol = 1.0e-14)
        rng_ed = Xoshiro(42)
        draws_ed = [rand(rng_ed, ed) for _ in 1:20_000]
        @test isapprox(mean(draws_ed), exp_m; atol = 0.02)
        @test isapprox(var(draws_ed), exp_v; atol = 0.02)

        @test_throws ArgumentError EmpiricalDiscrete(Float64[])
        @test_throws ArgumentError EmpiricalDiscrete([1.0, 2.0], [0.0, 0.0])
        @test_throws ArgumentError EmpiricalDiscrete([1.0, 2.0], [-1.0, 2.0])
    end

    # ------------------------------------------------------------------
    # 8. Integration with fit_elicited_distribution, pooling, ElicitedPrior & DecisionAnalysis
    # ------------------------------------------------------------------
    @testset "fit_elicited_distribution & ecosystem interop" begin
        qj_bd = QuantileJudgement(
            [0.1, 0.5, 0.9], [0.18, 0.42, 0.72]; lower = 0.0,
            upper = 1.0, expert = :e1, variable = :p
        )
        for fam in (
                :metalog, :kumaraswamy, :trapezoidal, :logitnormal, :splitnormal,
                :empirical,
            )
            f = fit_elicited_distribution(qj_bd; family = fam)
            @test f.family === fam
            @test isfinite(f.ssq) && f.ssq >= 0.0
            @test f.ssq < 0.02
        end
        # Unbounded quantiles reject bounded-only families
        qj_u = QuantileJudgement([0.1, 0.5, 0.9], [-5.0, 0.0, 8.0])
        @test_throws ElicitationFitError fit_elicited_distribution(
            qj_u;
            family = :kumaraswamy
        )
        @test_throws ElicitationFitError fit_elicited_distribution(
            qj_u;
            family = :trapezoidal
        )
        @test_throws ElicitationFitError fit_elicited_distribution(
            qj_u;
            family = :logitnormal
        )
        @test_throws ElicitationFitError fit_elicited_distribution(qj_u; family = :empirical)
        @test fit_elicited_distribution(qj_u; family = :metalog).ssq < 1.0e-22
        @test fit_elicited_distribution(qj_u; family = :splitnormal).ssq < 1.0e-10

        # Roulette fitting with new families
        rj = RouletteJudgement([0.0, 10.0, 20.0, 30.0, 40.0, 50.0], [1, 4, 9, 4, 2])
        for fam in (
                :metalog, :kumaraswamy, :trapezoidal, :logitnormal, :splitnormal,
                :empirical,
            )
            f = fit_elicited_distribution(rj; family = fam)
            @test f.family === fam && isfinite(f.ssq)
        end

        # Exact closed-form LogarithmicPool for homogeneous PERT and BoundedLogitNormal
        p1 = PERT(0.0, 0.3, 1.0, 4.0)
        p2 = PERT(0.0, 0.7, 1.0, 6.0)
        lp_pert = LogarithmicPool([p1, p2], [0.5, 0.5])
        @test lp_pert.closed_form isa PERT
        # Verify density matches unnormalised product p1^0.5 * p2^0.5 normalised numerically
        Z_pert = _simpson_integrate(
            x -> pdf(p1, x)^0.5 * pdf(p2, x)^0.5, 1.0e-6, 1.0 - 1.0e-6;
            n = 2000
        )
        for x in (0.15, 0.35, 0.55, 0.75)
            @test isapprox(
                pdf(lp_pert, x), (pdf(p1, x)^0.5 * pdf(p2, x)^0.5) / Z_pert;
                atol = 1.0e-6
            )
        end

        ln_a = BoundedLogitNormal(-0.5, 0.8, 0.0, 1.0)
        ln_b = BoundedLogitNormal(0.7, 1.2, 0.0, 1.0)
        lp_ln = LogarithmicPool([ln_a, ln_b], [0.4, 0.6])
        @test lp_ln.closed_form isa BoundedLogitNormal
        Z_ln = _simpson_integrate(
            x -> pdf(ln_a, x)^0.4 * pdf(ln_b, x)^0.6, 1.0e-6,
            1.0 - 1.0e-6; n = 2000
        )
        for x in (0.15, 0.4, 0.65, 0.85)
            @test isapprox(
                pdf(lp_ln, x), (pdf(ln_a, x)^0.4 * pdf(ln_b, x)^0.6) / Z_ln;
                atol = 1.0e-6
            )
        end

        # ElicitedPrior, LinearPool, MedianPool, DecisionAnalysis CredalSet & SampleBelief
        panel = [
            PERT(0.0, 0.35, 1.0),
            fit_metalog([0.1, 0.5, 0.9], [0.2, 0.45, 0.75]; lower = 0.0, upper = 1.0),
            BoundedKumaraswamy(2.5, 3.0),
            Trapezoidal(0.1, 0.3, 0.5, 0.9),
            BoundedLogitNormal(-0.2, 0.7),
            SplitNormal(0.45, 0.12, 0.18),
            EmpiricalContinuous(0.0, 1.0, [0.2, 0.5, 0.8], [0.2, 0.6, 0.9]),
        ]
        lin = pool_experts(panel; method = :linear)
        med = pool_experts(panel; method = :median)
        @test isfinite(mean(lin)) && isfinite(var(lin))
        @test isfinite(mean(med)) && isfinite(var(med))

        prior = ElicitedPrior(
            :pert => panel[1], :metalog => panel[2], :kuma => panel[3],
            :trap => panel[4], :logitn => panel[5], :splitn => panel[6],
            :empc => panel[7]
        )
        draws = parameter_draws(prior; n_draws = 100, rng = Xoshiro(123))
        @test length(draws.pert) == 100 && all(isfinite, draws.metalog)

        cs = experts_to_credal_set(panel, [0.2, 0.4, 0.6, 0.8])
        @test cs isa DecisionAnalysis.CredalSet
        @test length(DecisionAnalysis.extreme_points(cs)) == 7
        sb = elicited_sample_belief(prior; n_draws = 50, rng = Xoshiro(123))
        @test sb isa DecisionAnalysis.SampleBelief
    end
end
