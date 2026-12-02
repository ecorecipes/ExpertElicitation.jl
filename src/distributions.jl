# First-class three-point, bounded, empirical, and flexible quantile-parameterised
# elicitation distributions: PERT / ModifiedPERT (Clark 1962; Vose 2008), Metalog
# (Keelin 2016), BoundedKumaraswamy (Kumaraswamy 1980), Trapezoidal (van Dorp & Kotz 2003),
# BoundedLogitNormal, SplitNormal (Fechner / Two-Piece Normal), and CRAN mc2d-compatible
# EmpiricalContinuous & EmpiricalDiscrete.

# ==============================================================================
# 0. Shared Gauss-Legendre Quadrature & Logistic Utilities
# ==============================================================================

function _gauss_legendre(n::Int)
    n == 1 && return Float64[0.0], Float64[2.0]
    b = Float64[k / sqrt(4.0 * k * k - 1.0) for k in 1:(n - 1)]
    F = eigen(SymTridiagonal(zeros(Float64, n), b))
    xs = Float64.(F.values)
    ws = Float64[2.0 * F.vectors[1, i]^2 for i in 1:n]
    return xs, ws
end

const _GL16_NODES, _GL16_WEIGHTS = _gauss_legendre(16)
const _GL32_NODES, _GL32_WEIGHTS = _gauss_legendre(32)

function _panel_integral(
        f, panels::Vector{Float64};
        nodes::Vector{Float64} = _GL16_NODES,
        weights::Vector{Float64} = _GL16_WEIGHTS
    )
    total = 0.0
    for k in 1:(length(panels) - 1)
        a = panels[k]
        b = panels[k + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        sub = 0.0
        @inbounds for i in eachindex(nodes)
            v = f(mid + half * nodes[i])
            isfinite(v) && (sub += weights[i] * v)
        end
        total += half * sub
    end
    return total
end

_log_expit(t::Float64) = t >= 0.0 ? -log1p(exp(-t)) : t - log1p(exp(t))

function _bisect_monotone(
        f, lo::Float64, hi::Float64, target::Float64;
        tol::Float64 = 1.0e-14, maxiter::Int = 100
    )
    a = lo
    b = hi
    for _ in 1:maxiter
        mid = 0.5 * (a + b)
        if f(mid) < target
            a = mid
        else
            b = mid
        end
        if (b - a) <= tol * max(1.0, abs(a), abs(b))
            break
        end
    end
    return 0.5 * (a + b)
end

# ==============================================================================
# 1. PERT / ModifiedPERT (Clark 1962; Vose 2008)
# ==============================================================================

"""
    PERT(a, m, b, λ=4.0) <: Distributions.ContinuousUnivariateDistribution

Standard and Modified Beta-PERT distribution (Clark 1962; Vose 2008) supported on `[a, b]`
with mode `m ∈ [a, b]` (`a < b`) and shape concentration `λ > 0` (standard PERT uses
`λ = 4.0`).

Defined as an affine transformation of `Beta(α, β)` with exact closed-form parameters

```math
\\alpha = 1 + \\lambda \\frac{m - a}{b - a}, \\qquad
\\beta = 1 + \\lambda \\frac{b - m}{b - a}, \\qquad
\\mu = \\frac{a + \\lambda m + b}{\\lambda + 2}, \\qquad
\\sigma^2 = \\frac{(\\mu - a)(b - \\mu)}{\\lambda + 3}.
```

See also [`ModifiedPERT`](@ref), [`fit_beta_pert`](@ref), and [`fit_pert_quantiles`](@ref).
"""
struct PERT{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    a::T
    m::T
    b::T
    λ::T

    function PERT{T}(a::T, m::T, b::T, λ::T) where {T <: Real}
        (isfinite(a) && isfinite(m) && isfinite(b)) ||
            throw(
            QuantileOrderError(
                :pert, [Float64(a), Float64(m), Float64(b)],
                "PERT bounds a, m, b must be finite, got [$a, $m, $b]"
            )
        )
        (a <= m <= b && a < b) ||
            throw(
            QuantileOrderError(
                :pert, [Float64(a), Float64(m), Float64(b)],
                "PERT parameters must satisfy a <= m <= b and a < b, got [$a, $m, $b]"
            )
        )
        (isfinite(λ) && λ > zero(T)) ||
            throw(ArgumentError("PERT shape parameter λ must be finite and > 0, got $λ"))
        return new{T}(a, m, b, λ)
    end
end

function PERT(a::Real, m::Real, b::Real, λ::Real)
    T = float(promote_type(typeof(a), typeof(m), typeof(b), typeof(λ)))
    return PERT{T}(T(a), T(m), T(b), T(λ))
end

function PERT(a::Real, m::Real, b::Real)
    T = float(promote_type(typeof(a), typeof(m), typeof(b)))
    return PERT{T}(T(a), T(m), T(b), T(4))
end

"""
    ModifiedPERT(a, m, b, λ=4.0) -> PERT

Convenience constructor alias for [`PERT`](@ref) emphasising a custom shape concentration
`λ > 0` (Vose 2008).
"""
ModifiedPERT(a::Real, m::Real, b::Real, λ::Real) = PERT(a, m, b, λ)
ModifiedPERT(a::Real, m::Real, b::Real) = PERT(a, m, b)

function _pert_beta_params(d::PERT)
    a = Float64(d.a)
    m = Float64(d.m)
    b = Float64(d.b)
    λ = Float64(d.λ)
    span = b - a
    α = 1.0 + λ * (m - a) / span
    β = 1.0 + λ * (b - m) / span
    return α, β
end

Distributions.params(d::PERT) = (d.a, d.m, d.b, d.λ)
Distributions.partype(::PERT{T}) where {T} = T
Distributions.minimum(d::PERT) = d.a
Distributions.maximum(d::PERT) = d.b
Distributions.insupport(d::PERT, x::Real) = d.a <= x <= d.b
Distributions.mode(d::PERT) = d.m

function Statistics.mean(d::PERT)
    return (d.a + d.λ * d.m + d.b) / (d.λ + 2)
end

function Statistics.var(d::PERT)
    μ = Statistics.mean(d)
    return (μ - d.a) * (d.b - μ) / (d.λ + 3)
end

function Distributions.skewness(d::PERT)
    α, β = _pert_beta_params(d)
    return Distributions.skewness(Beta(α, β))
end

function Distributions.kurtosis(d::PERT)
    α, β = _pert_beta_params(d)
    return Distributions.kurtosis(Beta(α, β))
end

function Distributions.logpdf(d::PERT, x::Real)
    xf = Float64(x)
    (Float64(d.a) <= xf <= Float64(d.b)) || return -Inf
    span = Float64(d.b) - Float64(d.a)
    u = clamp((xf - Float64(d.a)) / span, 0.0, 1.0)
    α, β = _pert_beta_params(d)
    return Float64(Distributions.logpdf(Beta(α, β), u)) - log(span)
end

function Distributions.pdf(d::PERT, x::Real)
    xf = Float64(x)
    (Float64(d.a) <= xf <= Float64(d.b)) || return 0.0
    span = Float64(d.b) - Float64(d.a)
    u = clamp((xf - Float64(d.a)) / span, 0.0, 1.0)
    α, β = _pert_beta_params(d)
    return Float64(Distributions.pdf(Beta(α, β), u)) / span
end

function Distributions.cdf(d::PERT, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    xf <= Float64(d.a) && return 0.0
    xf >= Float64(d.b) && return 1.0
    u = (xf - Float64(d.a)) / (Float64(d.b) - Float64(d.a))
    α, β = _pert_beta_params(d)
    return Float64(Distributions.cdf(Beta(α, β), u))
end

function Distributions.quantile(d::PERT, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return Float64(d.a)
    pf == 1.0 && return Float64(d.b)
    α, β = _pert_beta_params(d)
    return Float64(d.a) +
        (Float64(d.b) - Float64(d.a)) * Float64(Distributions.quantile(Beta(α, β), pf))
end

function Base.rand(rng::AbstractRNG, d::PERT)
    α, β = _pert_beta_params(d)
    return Float64(d.a) + (Float64(d.b) - Float64(d.a)) * Float64(rand(rng, Beta(α, β)))
end

function _map_box_param(u::Float64, lo::Float64, hi::Float64)
    lo == hi && return lo
    if isfinite(lo) && isfinite(hi)
        return lo + (hi - lo) * _expit(u)
    elseif isfinite(lo)
        return lo + exp(clamp(u, -40.0, 40.0))
    elseif isfinite(hi)
        return hi - exp(clamp(u, -40.0, 40.0))
    else
        return u
    end
end

function _inv_map_box_param(x::Float64, lo::Float64, hi::Float64)
    lo == hi && return 0.0
    if isfinite(lo) && isfinite(hi)
        u = clamp((x - lo) / (hi - lo), 1.0e-6, 1.0 - 1.0e-6)
        return _logit(u)
    elseif isfinite(lo)
        return log(max(x - lo, 1.0e-6))
    elseif isfinite(hi)
        return log(max(hi - x, 1.0e-6))
    else
        return x
    end
end

function _solve_pert_mode_unconstrained(
        low::Float64, m::Float64, high::Float64,
        p_lo::Float64, p_hi::Float64, lam::Float64
    )
    r_target = (m - low) / (high - low)
    r_fn = let p_lo = p_lo, p_hi = p_hi, lam = lam
        θ -> begin
            local bd = Beta(1.0 + lam * θ, 1.0 + lam * (1.0 - θ))
            local q1 = Float64(Distributions.quantile(bd, p_lo))
            local q2 = Float64(Distributions.quantile(bd, p_hi))
            return (θ - q1) / (q2 - q1)
        end
    end
    θ_star = _bisect_monotone(r_fn, 0.0, 1.0, r_target; tol = 1.0e-15, maxiter = 120)
    b_d = Beta(1.0 + lam * θ_star, 1.0 + lam * (1.0 - θ_star))
    ql = Float64(Distributions.quantile(b_d, p_lo))
    qh = Float64(Distributions.quantile(b_d, p_hi))
    span = (high - low) / (qh - ql)
    a = low - span * ql
    b = a + span
    return a, m, b
end

function _solve_pert_median_unconstrained(
        low::Float64, med::Float64, high::Float64,
        p_lo::Float64, p_hi::Float64, lam::Float64
    )
    r_target = (med - low) / (high - low)
    r_fn = let p_lo = p_lo, p_hi = p_hi, lam = lam
        θ -> begin
            local bd = Beta(1.0 + lam * θ, 1.0 + lam * (1.0 - θ))
            local q1 = Float64(Distributions.quantile(bd, p_lo))
            local qm = Float64(Distributions.quantile(bd, 0.5))
            local q2 = Float64(Distributions.quantile(bd, p_hi))
            return (qm - q1) / (q2 - q1)
        end
    end
    r0 = r_fn(0.0)
    r1 = r_fn(1.0)
    if r0 <= r_target <= r1
        θ_star = _bisect_monotone(r_fn, 0.0, 1.0, r_target; tol = 1.0e-15, maxiter = 120)
        b_d = Beta(1.0 + lam * θ_star, 1.0 + lam * (1.0 - θ_star))
        ql = Float64(Distributions.quantile(b_d, p_lo))
        qh = Float64(Distributions.quantile(b_d, p_hi))
        span = (high - low) / (qh - ql)
        a = low - span * ql
        b = a + span
        m = a + θ_star * span
        return a, m, b, true
    end
    θ_edge = r_target < r0 ? 0.0 : 1.0
    b_d = Beta(1.0 + lam * θ_edge, 1.0 + lam * (1.0 - θ_edge))
    ql = Float64(Distributions.quantile(b_d, p_lo))
    qh = Float64(Distributions.quantile(b_d, p_hi))
    span = (high - low) / (qh - ql)
    a = low - span * ql
    b = a + span
    m = a + θ_edge * span
    return a, m, b, false
end

function _fit_pert_constrained_mode(
        low::Float64, m::Float64, high::Float64,
        p_lo::Float64, p_hi::Float64, lam::Float64,
        lower::Float64, upper::Float64,
        a_init::Float64, b_init::Float64
    )
    probs = Float64[p_lo, p_hi]
    vals = Float64[low, high]
    w = Float64[1.0, 1.0]
    a_hi = min(low, m)
    b_lo = max(high, m)
    best_a = clamp(a_init, lower, a_hi)
    best_b = clamp(b_init, b_lo, upper)
    if !(best_a < best_b)
        best_a = isfinite(lower) ? lower : low - (high - low)
        best_b = isfinite(upper) ? upper : high + (high - low)
    end
    best_ssq = _cdf_ssq(PERT(best_a, m, best_b, lam), probs, vals, w)

    # Candidate 1: both endpoints at physical bounds (if finite)
    if isfinite(lower) && isfinite(upper) && lower <= m <= upper && lower < upper
        s = _cdf_ssq(PERT(lower, m, upper, lam), probs, vals, w)
        if s < best_ssq
            best_ssq = s
            best_a = lower
            best_b = upper
        end
    end

    # Candidate 2: a fixed at lower, optimise b
    if isfinite(lower) && lower <= m && b_lo < upper
        b_span = max(high - low, 1.0e-6)
        b_obj = let a_fix = lower, m = m, lam = lam, b_lo = b_lo, upper = upper,
                probs = probs, vals = vals, w = w

            u -> begin
                local b_try = _map_box_param(u, b_lo, upper)
                (isfinite(b_try) && b_try > a_fix && b_try >= m) || return 1.0e12
                return _cdf_ssq(PERT(a_fix, m, b_try, lam), probs, vals, w)
            end
        end
        u0 = _inv_map_box_param(
            clamp(
                b_init, b_lo + 1.0e-6 * b_span,
                isfinite(upper) ? upper - 1.0e-6 * b_span :
                    b_lo + b_span
            ), b_lo, upper
        )
        res = Optim.optimize(b_obj, u0 - 12.0, u0 + 12.0, Optim.Brent(); abs_tol = 1.0e-12)
        bc = _map_box_param(Optim.minimizer(res), b_lo, upper)
        if isfinite(bc) && lower <= m <= bc && lower < bc
            s = _cdf_ssq(PERT(lower, m, bc, lam), probs, vals, w)
            if s < best_ssq
                best_ssq = s
                best_a = lower
                best_b = bc
            end
        end
    end

    # Candidate 3: b fixed at upper, optimise a
    if isfinite(upper) && m <= upper && lower < a_hi
        a_span = max(high - low, 1.0e-6)
        a_obj = let b_fix = upper, m = m, lam = lam, lower = lower, a_hi = a_hi,
                probs = probs, vals = vals, w = w

            u -> begin
                local a_try = _map_box_param(u, lower, a_hi)
                (isfinite(a_try) && a_try < b_fix && a_try <= m) || return 1.0e12
                return _cdf_ssq(PERT(a_try, m, b_fix, lam), probs, vals, w)
            end
        end
        u0 = _inv_map_box_param(
            clamp(
                a_init,
                isfinite(lower) ? lower + 1.0e-6 * a_span :
                    a_hi - a_span, a_hi - 1.0e-6 * a_span
            ), lower, a_hi
        )
        res = Optim.optimize(a_obj, u0 - 12.0, u0 + 12.0, Optim.Brent(); abs_tol = 1.0e-12)
        ac = _map_box_param(Optim.minimizer(res), lower, a_hi)
        if isfinite(ac) && ac <= m <= upper && ac < upper
            s = _cdf_ssq(PERT(ac, m, upper, lam), probs, vals, w)
            if s < best_ssq
                best_ssq = s
                best_a = ac
                best_b = upper
            end
        end
    end

    # Candidate 4: interior 2D search over (a, b)
    if lower < a_hi && b_lo < upper
        obj2 = let m = m, lam = lam, lower = lower, a_hi = a_hi, b_lo = b_lo, upper = upper,
                probs = probs, vals = vals, w = w

            theta -> begin
                local a_try = _map_box_param(theta[1], lower, a_hi)
                local b_try = _map_box_param(theta[2], b_lo, upper)
                (
                    isfinite(a_try) && isfinite(b_try) && a_try <= m <= b_try &&
                        a_try < b_try
                ) || return 1.0e12
                return _cdf_ssq(PERT(a_try, m, b_try, lam), probs, vals, w)
            end
        end
        span = max(high - low, 1.0e-6)
        a_s0 = clamp(
            a_init, isfinite(lower) ? lower + 1.0e-4 * span : a_hi - span,
            a_hi - 1.0e-4 * span
        )
        b_s0 = clamp(
            b_init, b_lo + 1.0e-4 * span,
            isfinite(upper) ? upper - 1.0e-4 * span : b_lo + span
        )
        u_a0 = _inv_map_box_param(a_s0, lower, a_hi)
        u_b0 = _inv_map_box_param(b_s0, b_lo, upper)
        starts = [
            Float64[u_a0, u_b0], Float64[u_a0 - 1.0, u_b0 + 1.0],
            Float64[u_a0 + 1.0, u_b0 - 1.0],
        ]
        sol, s2 = _optimise_2d(obj2, starts)
        if isfinite(s2) && s2 < best_ssq
            ac2 = _map_box_param(sol[1], lower, a_hi)
            bc2 = _map_box_param(sol[2], b_lo, upper)
            if isfinite(ac2) && isfinite(bc2) && ac2 <= m <= bc2 && ac2 < bc2
                best_ssq = s2
                best_a = ac2
                best_b = bc2
            end
        end
    end

    return best_a, m, best_b, best_ssq
end

function _fit_pert_constrained_median(
        low::Float64, med::Float64, high::Float64,
        p_lo::Float64, p_hi::Float64, lam::Float64,
        lower::Float64, upper::Float64,
        a_init::Float64, m_init::Float64, b_init::Float64
    )
    probs = Float64[p_lo, 0.5, p_hi]
    vals = Float64[low, med, high]
    w = Float64[1.0, 1.0, 1.0]
    span = max(high - low, 1.0e-6)
    best_a = clamp(a_init, lower, low)
    best_b = clamp(b_init, high, upper)
    if !(best_a < best_b)
        best_a = isfinite(lower) ? lower : low - span
        best_b = isfinite(upper) ? upper : high + span
    end
    best_m = clamp(m_init, best_a, best_b)
    best_ssq = _cdf_ssq(PERT(best_a, best_m, best_b, lam), probs, vals, w)

    # Candidate 1: both endpoints at physical bounds, optimise mode via Brent
    if isfinite(lower) && isfinite(upper) && lower < upper
        m_obj = let lo = lower, hi = upper, lam = lam, probs = probs, vals = vals, w = w
            m_try -> _cdf_ssq(PERT(lo, m_try, hi, lam), probs, vals, w)
        end
        res = Optim.optimize(m_obj, lower, upper, Optim.Brent(); abs_tol = 1.0e-12)
        if isfinite(Optim.minimum(res)) && Optim.minimum(res) < best_ssq
            best_ssq = Optim.minimum(res)
            best_a = lower
            best_m = Optim.minimizer(res)
            best_b = upper
        end
    end

    # Candidate 2: a = lower, optimise (b, θ)
    if isfinite(lower) && high < upper
        obj_lo = let a_fix = lower, high = high, upper = upper, lam = lam, probs = probs,
                vals = vals, w = w

            theta -> begin
                local b_try = _map_box_param(theta[1], high, upper)
                local m_try = a_fix + (b_try - a_fix) * _expit(theta[2])
                (
                    isfinite(b_try) && isfinite(m_try) && a_fix <= m_try <= b_try &&
                        a_fix < b_try
                ) || return 1.0e12
                return _cdf_ssq(PERT(a_fix, m_try, b_try, lam), probs, vals, w)
            end
        end
        u_b0 = _inv_map_box_param(
            clamp(
                best_b, high + 1.0e-4 * span,
                isfinite(upper) ? upper - 1.0e-4 * span :
                    high + span
            ), high, upper
        )
        u_t0 = _logit(clamp((best_m - lower) / max(best_b - lower, 1.0e-9), 0.05, 0.95))
        sol, s = _optimise_2d(obj_lo, [Float64[u_b0, u_t0], Float64[u_b0, 0.0]])
        if isfinite(s) && s < best_ssq
            bc = _map_box_param(sol[1], high, upper)
            mc = lower + (bc - lower) * _expit(sol[2])
            if isfinite(bc) && isfinite(mc) && lower <= mc <= bc && lower < bc
                best_ssq = s
                best_a = lower
                best_m = mc
                best_b = bc
            end
        end
    end

    # Candidate 3: b = upper, optimise (a, θ)
    if isfinite(upper) && lower < low
        obj_hi = let b_fix = upper, lower = lower, low = low, lam = lam, probs = probs,
                vals = vals, w = w

            theta -> begin
                local a_try = _map_box_param(theta[1], lower, low)
                local m_try = a_try + (b_fix - a_try) * _expit(theta[2])
                (
                    isfinite(a_try) && isfinite(m_try) && a_try <= m_try <= b_fix &&
                        a_try < b_fix
                ) || return 1.0e12
                return _cdf_ssq(PERT(a_try, m_try, b_fix, lam), probs, vals, w)
            end
        end
        u_a0 = _inv_map_box_param(
            clamp(
                best_a,
                isfinite(lower) ? lower + 1.0e-4 * span : low - span,
                low - 1.0e-4 * span
            ), lower, low
        )
        u_t0 = _logit(clamp((best_m - best_a) / max(upper - best_a, 1.0e-9), 0.05, 0.95))
        sol, s = _optimise_2d(obj_hi, [Float64[u_a0, u_t0], Float64[u_a0, 0.0]])
        if isfinite(s) && s < best_ssq
            ac = _map_box_param(sol[1], lower, low)
            mc = ac + (upper - ac) * _expit(sol[2])
            if isfinite(ac) && isfinite(mc) && ac <= mc <= upper && ac < upper
                best_ssq = s
                best_a = ac
                best_m = mc
                best_b = upper
            end
        end
    end

    # Candidate 4: full 3D Nelder-Mead over (a, θ, b)
    if lower < low && high < upper
        obj3 = let lower = lower, low = low, high = high, upper = upper, lam = lam,
                probs = probs, vals = vals, w = w

            theta -> begin
                local a_try = _map_box_param(theta[1], lower, low)
                local b_try = _map_box_param(theta[2], high, upper)
                local m_try = a_try + (b_try - a_try) * _expit(theta[3])
                (
                    isfinite(a_try) && isfinite(b_try) && isfinite(m_try) &&
                        a_try <= m_try <= b_try && a_try < b_try
                ) || return 1.0e12
                return _cdf_ssq(PERT(a_try, m_try, b_try, lam), probs, vals, w)
            end
        end
        u_a0 = _inv_map_box_param(
            clamp(
                best_a,
                isfinite(lower) ? lower + 1.0e-4 * span : low - span,
                low - 1.0e-4 * span
            ), lower, low
        )
        u_b0 = _inv_map_box_param(
            clamp(
                best_b, high + 1.0e-4 * span,
                isfinite(upper) ? upper - 1.0e-4 * span :
                    high + span
            ), high, upper
        )
        u_t0 = _logit(clamp((best_m - best_a) / max(best_b - best_a, 1.0e-9), 0.05, 0.95))
        nm_opts = Optim.Options(; iterations = 4000, f_abstol = 1.0e-15, x_abstol = 1.0e-12)
        res3 = Optim.optimize(obj3, Float64[u_a0, u_b0, u_t0], Optim.NelderMead(), nm_opts)
        if isfinite(Optim.minimum(res3)) && Optim.minimum(res3) < best_ssq
            sol = Optim.minimizer(res3)
            ac3 = _map_box_param(sol[1], lower, low)
            bc3 = _map_box_param(sol[2], high, upper)
            mc3 = ac3 + (bc3 - ac3) * _expit(sol[3])
            if isfinite(ac3) && isfinite(bc3) && isfinite(mc3) && ac3 <= mc3 <= bc3 &&
                    ac3 < bc3
                best_ssq = Optim.minimum(res3)
                best_a = ac3
                best_m = mc3
                best_b = bc3
            end
        end
    end

    return best_a, best_m, best_b, best_ssq
end

"""
    fit_pert_quantiles(low, center_val, high; confidence=0.80, lambda=4.0, center=:mode,
                       lower=-Inf, upper=Inf, expert=:expert_1,
                       variable=:parameter) -> FittedElicitation
    fit_pert_quantiles(est::IDEAEstimate; lambda=4.0, center=:mode) -> FittedElicitation
    fit_pert_quantiles(est::RescaledIDEAEstimate; lambda=4.0, center=:mode) -> FittedElicitation

Fit a [`PERT`](@ref) distribution `PERT(a, m, b, lambda)` whose central `confidence`
credible interval `[Q((1 - C)/2), Q((1 + C)/2)]` matches `[low, high]` with `center_val`
interpreted as the distribution `:mode` (default) or `:median`.

When unconstrained (or when the exact unconstrained support `[a, b]` lies within optional
physical bounds `[lower, upper]`), solves the monotone one-dimensional root equation to
recover the elicited quantiles to `< 1e-12`. When physical bounds `[lower, upper]` are
active, minimises the CDF sum of squared errors subject to `lower <= a <= m <= b <= upper`.
"""
function fit_pert_quantiles(
        low::Real, center_val::Real, high::Real;
        confidence::Real = 0.8,
        lambda::Real = 4.0,
        center::Symbol = :mode,
        lower::Real = -Inf,
        upper::Real = Inf,
        expert::Union{Symbol, AbstractString} = :expert_1,
        variable::Union{Symbol, AbstractString} = :parameter
    )
    l = Float64(low)
    c = Float64(center_val)
    h = Float64(high)
    conf = Float64(confidence)
    lam = Float64(lambda)
    lo = Float64(lower)
    hi = Float64(upper)
    center in (:mode, :median) ||
        throw(ArgumentError("center must be :mode or :median, got :$center"))
    (isfinite(l) && isfinite(c) && isfinite(h)) ||
        throw(
        QuantileOrderError(
            :pert, [l, c, h],
            "low, center_val, and high must be finite, got [$l, $c, $h]"
        )
    )
    if center === :median
        (l < c < h) ||
            throw(
            QuantileOrderError(
                :pert, [l, c, h],
                "center=:median requires strictly ordered low < center_val < high, got [$l, $c, $h]"
            )
        )
    else
        (l <= c <= h && l < h) ||
            throw(
            QuantileOrderError(
                :pert, [l, c, h],
                "quantiles must satisfy low <= center_val <= high and low < high, got [$l, $c, $h]"
            )
        )
    end
    (isfinite(conf) && 0.0 < conf < 1.0) ||
        throw(ArgumentError("confidence must lie strictly in (0, 1), got $confidence"))
    (isfinite(lam) && lam > 0.0) ||
        throw(ArgumentError("lambda must be finite and > 0, got $lambda"))
    (!isnan(lo) && !isnan(hi) && lo <= l && h <= hi && lo < hi) ||
        throw(
        QuantileOrderError(
            :bounds, [lo, hi],
            "physical bounds [$lo, $hi] must enclose [$l, $h]"
        )
    )

    p_lo = 0.5 * (1.0 - conf)
    p_hi = 0.5 * (1.0 + conf)

    if center === :mode
        a_u, m_u, b_u = _solve_pert_mode_unconstrained(l, c, h, p_lo, p_hi, lam)
        if a_u >= lo && b_u <= hi
            a, m, b = a_u, m_u, b_u
            d = PERT(a, m, b, lam)
            ssq = _cdf_ssq(d, Float64[p_lo, p_hi], Float64[l, h], Float64[1.0, 1.0])
        else
            a, m, b, ssq = _fit_pert_constrained_mode(
                l, c, h, p_lo, p_hi, lam, lo, hi,
                a_u, b_u
            )
            d = PERT(a, m, b, lam)
        end
    else
        a_u, m_u, b_u, exact = _solve_pert_median_unconstrained(l, c, h, p_lo, p_hi, lam)
        if exact && a_u >= lo && b_u <= hi
            a, m, b = a_u, m_u, b_u
            d = PERT(a, m, b, lam)
            ssq = _cdf_ssq(
                d, Float64[p_lo, 0.5, p_hi], Float64[l, c, h],
                Float64[1.0, 1.0, 1.0]
            )
        else
            a, m, b, ssq = _fit_pert_constrained_median(
                l, c, h, p_lo, p_hi, lam, lo, hi,
                a_u, m_u, b_u
            )
            d = PERT(a, m, b, lam)
        end
    end

    α, β = _pert_beta_params(d)
    params = (;
        min = a, mode = m, max = b, lambda = lam, shape1 = α, shape2 = β,
        mean = Statistics.mean(d), variance = Statistics.var(d), confidence = conf,
        center = center,
    )
    return FittedElicitation(
        Symbol(expert), Symbol(variable), :pert, d, ssq, a, b, params,
        Dict{Symbol, Float64}(:pert => ssq), nothing
    )
end

function fit_pert_quantiles(est::IDEAEstimate; lambda::Real = 4.0, center::Symbol = :mode)
    return fit_pert_quantiles(
        est.low, est.best, est.high; confidence = est.confidence,
        lambda, center, lower = est.lower, upper = est.upper,
        expert = est.expert, variable = est.variable
    )
end

function fit_pert_quantiles(
        est::RescaledIDEAEstimate; lambda::Real = 4.0,
        center::Symbol = :mode
    )
    return fit_pert_quantiles(
        est.low, est.best, est.high;
        confidence = est.target_confidence, lambda, center,
        lower = est.lower, upper = est.upper, expert = est.expert,
        variable = est.variable
    )
end

# ==============================================================================
# 2. Metalog Distribution (Keelin 2016, Decision Analysis 13(4):243-277)
# ==============================================================================

# Exact k = 3 feasibility constant: -1 / min_{y in (0,1)} (y - 0.5 + y(1-y)log(y/(1-y)))
const _METALOG_K3_LIMIT = 1.6671131192019295

function _metalog_basis(k::Int, y::Float64, t::Float64)
    # Evaluates M_k(y) basis vector g_1..g_k given y = expit(t) and t = logit(y)
    g = Vector{Float64}(undef, k)
    u = y - 0.5
    g[1] = 1.0
    g[2] = t
    if k >= 3
        g[3] = u * t
    end
    if k >= 4
        g[4] = u
    end
    for j in 5:k
        if isodd(j)
            m = (j - 1) >>> 1
            g[j] = u^m
        else
            m = (j >>> 1) - 1
            g[j] = (u^m) * t
        end
    end
    return g
end

function _metalog_eval_M_and_dMdt(a::AbstractVector{<:Real}, t::Float64)
    # Computes M_k(y) and d/dt M_k(expit(t)) = M_k'(y) * y * (1 - y) without overflow
    y = _expit(t)
    my = _expit(-t)
    y1my = y * my
    u = y - 0.5
    k = length(a)
    val = Float64(a[1]) + Float64(a[2]) * t
    dval = Float64(a[2])
    if k >= 3
        a3 = Float64(a[3])
        val += a3 * u * t
        dval += a3 * (u + y1my * t)
    end
    if k >= 4
        a4 = Float64(a[4])
        val += a4 * u
        dval += a4 * y1my
    end
    for j in 5:k
        aj = Float64(a[j])
        if isodd(j)
            m = (j - 1) >>> 1
            um1 = u^(m - 1)
            val += aj * (um1 * u)
            dval += aj * m * um1 * y1my
        else
            m = (j >>> 1) - 1
            um1 = u^(m - 1)
            um = um1 * u
            val += aj * um * t
            dval += aj * (um + m * um1 * y1my * t)
        end
    end
    return val, dval
end

function _metalog_tail_coeffs(a::AbstractVector{<:Real})
    k = length(a)
    c0 = Float64(a[2])
    c1 = Float64(a[2])
    if k >= 3
        c0 += Float64(a[3]) * (-0.5)
        c1 += Float64(a[3]) * 0.5
    end
    for j in 6:2:k
        m = (j >>> 1) - 1
        aj = Float64(a[j])
        c0 += aj * ((-0.5)^m)
        c1 += aj * (0.5^m)
    end
    return c0, c1
end

function _metalog_inv_transform(z::Float64, lower::Float64, upper::Float64)
    lo_f = isfinite(lower)
    hi_f = isfinite(upper)
    if !lo_f && !hi_f
        return z
    elseif lo_f && !hi_f
        return lower + exp(z)
    elseif !lo_f && hi_f
        return upper - exp(-z)
    else
        return lower + (upper - lower) * _expit(z)
    end
end

function _metalog_forward_transform(x::Float64, lower::Float64, upper::Float64)
    lo_f = isfinite(lower)
    hi_f = isfinite(upper)
    if !lo_f && !hi_f
        return x
    elseif lo_f && !hi_f
        return log(x - lower)
    elseif !lo_f && hi_f
        return -log(upper - x)
    else
        return log(x - lower) - log(upper - x)
    end
end

function _metalog_log_dTdx(x::Float64, lower::Float64, upper::Float64)
    lo_f = isfinite(lower)
    hi_f = isfinite(upper)
    if !lo_f && !hi_f
        return 0.0
    elseif lo_f && !hi_f
        return -log(x - lower)
    elseif !lo_f && hi_f
        return -log(upper - x)
    else
        return log(upper - lower) - log(x - lower) - log(upper - x)
    end
end

"""
    Metalog(a; lower=-Inf, upper=Inf, check_feasible=true) <: Distributions.ContinuousUnivariateDistribution
    Metalog(a, lower, upper; check_feasible=true)

Metalog probability distribution (Keelin 2016, *Decision Analysis* 13(4):243–277) defined
by `k >= 2` quantile-basis coefficients `a = [a_1, ..., a_k]` and optional support bounds
`[lower, upper]`, covering all four Keelin boundedness variants:

- **Unbounded** (`lower = -Inf, upper = Inf`): `Q(y) = M_k(y)`
- **Lower-bounded** (`isfinite(lower), isinf(upper)`): `Q(y) = lower + exp(M_k(y))`
- **Upper-bounded** (`isinf(lower), isfinite(upper)`): `Q(y) = upper - exp(-M_k(y))`
- **Doubly bounded** (`isfinite(lower), isfinite(upper)`):
  `Q(y) = (lower + upper * exp(M_k(y))) / (1 + exp(M_k(y)))`

By default `check_feasible = true` verifies strict quantile monotonicity (`Q'(y) > 0` for
all `y ∈ (0, 1)`) via [`is_feasible_metalog`](@ref) and throws [`ElicitationFitError`](@ref)
if infeasible. See also [`fit_metalog`](@ref).
"""
struct Metalog{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    a::Vector{T}
    lower::T
    upper::T

    function Metalog{T}(
            a::AbstractVector{<:Real}, lower::Real, upper::Real;
            check_feasible::Bool = true
        ) where {T <: Real}
        av = T[T(x) for x in a]
        lo = T(lower)
        hi = T(upper)
        length(av) >= 2 ||
            throw(ArgumentError("Metalog requires at least 2 coefficients, got $(length(av))"))
        all(isfinite, av) ||
            throw(ArgumentError("Metalog coefficients must all be finite"))
        (!isnan(lo) && !isnan(hi) && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [Float64(lo), Float64(hi)],
                "Metalog support bounds must satisfy lower < upper, got [$lo, $hi]"
            )
        )
        if check_feasible && !is_feasible_metalog(av)
            throw(
                ElicitationFitError(
                    :metalog,
                    "Metalog coefficients $av do not define a strictly increasing (feasible) quantile function"
                )
            )
        end
        return new{T}(av, lo, hi)
    end
end

function Metalog(
        a::AbstractVector{<:Real}, lower::Real, upper::Real;
        check_feasible::Bool = true
    )
    T = float(promote_type(eltype(a), typeof(lower), typeof(upper)))
    return Metalog{T}(a, lower, upper; check_feasible)
end

function Metalog(
        a::AbstractVector{<:Real};
        lower::Real = -Inf,
        upper::Real = Inf,
        check_feasible::Bool = true
    )
    return Metalog(a, lower, upper; check_feasible)
end

"""
    is_feasible_metalog(d::Metalog; n_grid=501) -> Bool
    is_feasible_metalog(a::AbstractVector{<:Real}; n_grid=501) -> Bool

Check whether a [`Metalog`](@ref) distribution (or raw coefficient vector `a`) defines a
strictly increasing quantile function `Q'(y) > 0` for all `y ∈ (0, 1)` (Keelin 2016).

Uses exact analytic feasibility criteria for `k = 2` (`a_2 > 0`) and `k = 3`
(`a_2 > 0` and `|a_3| < 1.667113... * a_2`), and combines asymptotic tail positivity checks
with dense interior (`n_grid` points) and geometric tail checks for `k >= 4`.
"""
function is_feasible_metalog(a::AbstractVector{<:Real}; n_grid::Int = 501)
    n_grid >= 11 || throw(ArgumentError("n_grid must be >= 11, got $n_grid"))
    k = length(a)
    k >= 2 || return false
    all(isfinite, a) || return false
    a2 = Float64(a[2])
    if k == 2
        return a2 > 0.0
    elseif k == 3
        a3 = Float64(a[3])
        return a2 > 0.0 && abs(a3) < _METALOG_K3_LIMIT * a2
    end

    c0, c1 = _metalog_tail_coeffs(a)
    (c0 >= 0.0 && c1 >= 0.0) || return false

    # Geometric tail points approaching 0 and 1
    for p in (1.0e-14, 1.0e-12, 1.0e-10, 1.0e-9, 1.0e-8, 1.0e-7)
        t_lo = log(p) - log1p(-p)
        _, d_lo = _metalog_eval_M_and_dMdt(a, t_lo)
        (isfinite(d_lo) && d_lo > 0.0) || return false
        _, d_hi = _metalog_eval_M_and_dMdt(a, -t_lo)
        (isfinite(d_hi) && d_hi > 0.0) || return false
    end

    # Dense interior grid on [1e-6, 1 - 1e-6]
    y_min = 1.0e-6
    y_max = 1.0 - 1.0e-6
    step = (y_max - y_min) / (n_grid - 1)
    for i in 0:(n_grid - 1)
        y = y_min + i * step
        t = _logit(y)
        _, dval = _metalog_eval_M_and_dMdt(a, t)
        (isfinite(dval) && dval > 0.0) || return false
    end
    return true
end

function is_feasible_metalog(d::Metalog; n_grid::Int = 501)
    return is_feasible_metalog(d.a; n_grid)
end

Distributions.params(d::Metalog) = (copy(d.a), d.lower, d.upper)
Distributions.partype(::Metalog{T}) where {T} = T
Distributions.minimum(d::Metalog) = d.lower
Distributions.maximum(d::Metalog) = d.upper
Distributions.insupport(d::Metalog, x::Real) = d.lower <= x <= d.upper

function Statistics.median(d::Metalog)
    return _metalog_inv_transform(Float64(d.a[1]), Float64(d.lower), Float64(d.upper))
end

function Distributions.quantile(d::Metalog, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return Float64(d.lower)
    pf == 1.0 && return Float64(d.upper)
    t = _logit(pf)
    z, _ = _metalog_eval_M_and_dMdt(d.a, t)
    return _metalog_inv_transform(z, Float64(d.lower), Float64(d.upper))
end

function _metalog_solve_logit_cdf(a::AbstractVector{<:Real}, z_target::Float64)
    # Solve M_k(expit(t)) = z_target via safeguarded Newton-bisection in logit space t
    if length(a) == 2
        return (z_target - Float64(a[1])) / Float64(a[2])
    end

    # Check extreme tails (expit(-36) ~ 2.3e-16, 1 - expit(36) < eps)
    t_min_lim = -36.5
    t_max_lim = 36.5
    z_min, _ = _metalog_eval_M_and_dMdt(a, t_min_lim)
    z_target <= z_min && return -Inf
    z_max, _ = _metalog_eval_M_and_dMdt(a, t_max_lim)
    z_target >= z_max && return Inf

    # Initial guess from 2-term logistic linearisation
    t_init = Float64(a[2]) > 0.0 ?
        clamp(
            (z_target - Float64(a[1])) / Float64(a[2]),
            -30.0, 30.0
        ) : 0.0
    z0, _ = _metalog_eval_M_and_dMdt(a, t_init)

    # Expand bracket around t_init
    if z0 < z_target
        t_lo = t_init
        step = 1.0
        t_hi = min(t_max_lim, t_init + step)
        while true
            z_hi, _ = _metalog_eval_M_and_dMdt(a, t_hi)
            z_hi >= z_target && break
            t_lo = t_hi
            step *= 2.0
            t_hi = min(t_max_lim, t_lo + step)
            t_hi == t_max_lim && break
        end
    else
        t_hi = t_init
        step = 1.0
        t_lo = max(t_min_lim, t_init - step)
        while true
            z_lo, _ = _metalog_eval_M_and_dMdt(a, t_lo)
            z_lo <= z_target && break
            t_hi = t_lo
            step *= 2.0
            t_lo = max(t_min_lim, t_hi - step)
            t_lo == t_min_lim && break
        end
    end

    # Safeguarded Newton-bisection
    t = 0.5 * (t_lo + t_hi)
    for _ in 1:80
        z, dz = _metalog_eval_M_and_dMdt(a, t)
        err = z - z_target
        if abs(err) <= 1.0e-14 * max(1.0, abs(z_target)) ||
                (t_hi - t_lo) <= 1.0e-14 * max(1.0, abs(t_lo), abs(t_hi))
            return t
        end
        if err < 0.0
            t_lo = t
        else
            t_hi = t
        end
        if isfinite(dz) && dz > 0.0
            t_new = t - err / dz
            t = (t_lo < t_new < t_hi) ? t_new : 0.5 * (t_lo + t_hi)
        else
            t = 0.5 * (t_lo + t_hi)
        end
    end
    return 0.5 * (t_lo + t_hi)
end

function Distributions.cdf(d::Metalog, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    xf <= lo && return 0.0
    xf >= hi && return 1.0
    z_target = _metalog_forward_transform(xf, lo, hi)
    t = _metalog_solve_logit_cdf(d.a, z_target)
    isinf(t) && return t < 0.0 ? 0.0 : 1.0
    return _expit(t)
end

function Distributions.logpdf(d::Metalog, x::Real)
    xf = Float64(x)
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    (isfinite(xf) && lo < xf < hi) || return -Inf
    z_target = _metalog_forward_transform(xf, lo, hi)
    t = _metalog_solve_logit_cdf(d.a, z_target)
    isinf(t) && return -Inf
    _, dt = _metalog_eval_M_and_dMdt(d.a, t)
    (isfinite(dt) && dt > 0.0) || return -Inf
    return _log_expit(t) + _log_expit(-t) - log(dt) + _metalog_log_dTdx(xf, lo, hi)
end

function Distributions.pdf(d::Metalog, x::Real)
    lp = Distributions.logpdf(d, x)
    return isfinite(lp) ? exp(lp) : 0.0
end

function _metalog_moments_gl(d::Metalog)
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    lo_f = isfinite(lo)
    hi_f = isfinite(hi)
    a = d.a
    # Analytic moment existence check for semi-bounded variants
    c0, c1 = _metalog_tail_coeffs(a)
    if lo_f && !hi_f && c1 >= 1.0
        return Inf, Inf
    elseif !lo_f && hi_f && c0 >= 1.0
        return -Inf, Inf
    end

    t_panels = collect(range(-40.0, 40.0; length = 41))
    m1_fn = let a = a, lo = lo, hi = hi
        t -> begin
            y = _expit(t)
            w_jac = y * _expit(-t)
            w_jac > 0.0 || return 0.0
            z, _ = _metalog_eval_M_and_dMdt(a, t)
            q = _metalog_inv_transform(z, lo, hi)
            return isfinite(q) ? q * w_jac : 0.0
        end
    end
    m1 = _panel_integral(m1_fn, t_panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS)

    if (lo_f && !hi_f && c1 >= 0.5) || (!lo_f && hi_f && c0 >= 0.5)
        return m1, Inf
    end

    m2_fn = let a = a, lo = lo, hi = hi, m1 = m1
        t -> begin
            y = _expit(t)
            w_jac = y * _expit(-t)
            w_jac > 0.0 || return 0.0
            z, _ = _metalog_eval_M_and_dMdt(a, t)
            q = _metalog_inv_transform(z, lo, hi)
            return isfinite(q) ? (q - m1)^2 * w_jac : 0.0
        end
    end
    v = max(0.0, _panel_integral(m2_fn, t_panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS))
    return m1, v
end

function Statistics.mean(d::Metalog)
    if !isfinite(d.lower) && !isfinite(d.upper) && length(d.a) <= 4
        a1 = Float64(d.a[1])
        a3 = length(d.a) >= 3 ? Float64(d.a[3]) : 0.0
        return a1 + 0.5 * a3
    end
    return _metalog_moments_gl(d)[1]
end

function Statistics.var(d::Metalog)
    if !isfinite(d.lower) && !isfinite(d.upper) && length(d.a) <= 4
        a2 = Float64(d.a[2])
        a3 = length(d.a) >= 3 ? Float64(d.a[3]) : 0.0
        a4 = length(d.a) >= 4 ? Float64(d.a[4]) : 0.0
        return (π^2 / 3.0) * a2^2 + a2 * a4 + (a4^2) / 12.0 + ((π^2 + 3.0) / 36.0) * a3^2
    end
    return _metalog_moments_gl(d)[2]
end

Base.rand(rng::AbstractRNG, d::Metalog) = Distributions.quantile(d, rand(rng))

function _metalog_solve_lsq(
        probs::Vector{Float64}, z::Vector{Float64}, k::Int,
        regularization::Float64
    )
    n = length(probs)
    Y = Matrix{Float64}(undef, n, k)
    for i in 1:n
        t = _logit(probs[i])
        Y[i, :] .= _metalog_basis(k, probs[i], t)
    end
    if regularization == 0.0
        return Y \ z
    end
    # Shift-invariant ridge penalty on a_2..a_k via augmented QR least squares
    sr = sqrt(regularization)
    Y_aug = zeros(Float64, n + (k - 1), k)
    Y_aug[1:n, :] .= Y
    for j in 2:k
        Y_aug[n + j - 1, j] = sr
    end
    z_aug = zeros(Float64, n + (k - 1))
    z_aug[1:n] .= z
    return Y_aug \ z_aug
end

"""
    fit_metalog(probs, vals; lower=-Inf, upper=Inf, terms=nothing, regularization=0.0,
                auto_feasible=true, expert=:expert_1,
                variable=:parameter) -> FittedElicitation
    fit_metalog(j::QuantileJudgement; terms=nothing, regularization=0.0, auto_feasible=true)
    fit_metalog(rj::RouletteJudgement; terms=nothing, regularization=0.0, auto_feasible=true)
    fit_metalog(est::IDEAEstimate; target=nothing, scale=:linear, terms=nothing,
                regularization=0.0, auto_feasible=true)
    fit_metalog(est::RescaledIDEAEstimate; terms=nothing, regularization=0.0,
                auto_feasible=true)

Fit a [`Metalog`](@ref) distribution (Keelin 2016) to elicited quantile pairs
`(probs, vals)` over optional support `[lower, upper]` by solving the exact transformed
linear least-squares system `Y * a ≈ T(vals)`.

- `terms`: number of Metalog basis terms `k` (`2 <= k <= length(probs)`, defaulting to
  `length(probs)` for exact quantile interpolation when feasible).
- `regularization`: nonnegative ridge penalty on higher-order basis coefficients
  `a_2, ..., a_k` (default `0.0`).
- `auto_feasible`: if `true` (default) and the `terms`-term fit violates feasibility, steps
  down sequentially to the highest feasible term count (`k - 1, ..., 2`). If `false`,
  throws [`ElicitationFitError`](@ref) on infeasibility.
"""
function fit_metalog(
        probs::AbstractVector{<:Real},
        vals::AbstractVector{<:Real};
        lower::Real = -Inf,
        upper::Real = Inf,
        terms::Union{Nothing, Integer} = nothing,
        regularization::Real = 0.0,
        auto_feasible::Bool = true,
        expert::Union{Symbol, AbstractString} = :expert_1,
        variable::Union{Symbol, AbstractString} = :parameter
    )
    qj = QuantileJudgement(probs, vals; expert, lower, upper, variable)
    return fit_metalog(qj; terms, regularization, auto_feasible)
end

function fit_metalog(
        j::QuantileJudgement;
        terms::Union{Nothing, Integer} = nothing,
        regularization::Real = 0.0,
        auto_feasible::Bool = true
    )
    n = length(j.probs)
    k_req = terms === nothing ? n : Int(terms)
    (2 <= k_req <= n) ||
        throw(ArgumentError("terms must satisfy 2 <= terms <= length(probs) ($n), got $k_req"))
    reg = Float64(regularization)
    (isfinite(reg) && reg >= 0.0) ||
        throw(ArgumentError("regularization must be finite and >= 0, got $regularization"))

    z = Float64[_metalog_forward_transform(v, j.lower, j.upper) for v in j.values]
    a_chosen = nothing
    if auto_feasible
        for k in k_req:-1:2
            a_cand = _metalog_solve_lsq(j.probs, z, k, reg)
            if is_feasible_metalog(a_cand)
                a_chosen = a_cand
                break
            end
        end
    else
        a_cand = _metalog_solve_lsq(j.probs, z, k_req, reg)
        if is_feasible_metalog(a_cand)
            a_chosen = a_cand
        end
    end

    a_chosen === nothing &&
        throw(
        ElicitationFitError(
            :metalog,
            "fitted $k_req-term Metalog is infeasible; try fewer terms, regularization > 0, or auto_feasible=true"
        )
    )

    d = Metalog(a_chosen, j.lower, j.upper; check_feasible = false)
    ssq = _cdf_ssq(d, j.probs, j.values, j.weights)
    params = (;
        a = copy(d.a), terms = length(d.a), lower = j.lower, upper = j.upper,
        regularization = reg,
    )
    return FittedElicitation(
        j.expert, j.variable, :metalog, d, ssq, j.lower, j.upper,
        params, Dict{Symbol, Float64}(:metalog => ssq), j
    )
end

function fit_metalog(
        rj::RouletteJudgement;
        terms::Union{Nothing, Integer} = nothing,
        regularization::Real = 0.0,
        auto_feasible::Bool = true
    )
    qj = roulette_to_quantiles(rj)
    fit = fit_metalog(qj; terms, regularization, auto_feasible)
    return FittedElicitation(
        rj.expert, rj.variable, :metalog, fit.distribution, fit.ssq,
        rj.lower, rj.upper, fit.params, fit.all_ssq, rj
    )
end

function fit_metalog(
        est::IDEAEstimate;
        target::Union{Nothing, Real} = nothing,
        scale::Symbol = :linear,
        terms::Union{Nothing, Integer} = nothing,
        regularization::Real = 0.0,
        auto_feasible::Bool = true
    )
    if target !== nothing
        resc = idea_four_step_rescale(est; target, scale)
        return fit_metalog(resc; terms, regularization, auto_feasible)
    end
    alpha = 0.5 * (1.0 - est.confidence)
    probs = Float64[alpha, 0.5, 1.0 - alpha]
    vals = Float64[est.low, est.best, est.high]
    lo = est.lower < est.low ? est.lower : -Inf
    hi = est.upper > est.high ? est.upper : Inf
    qj = QuantileJudgement(
        probs, vals; expert = est.expert, lower = lo, upper = hi,
        confidence = est.confidence, variable = est.variable
    )
    return fit_metalog(qj; terms, regularization, auto_feasible)
end

function fit_metalog(
        est::RescaledIDEAEstimate;
        terms::Union{Nothing, Integer} = nothing,
        regularization::Real = 0.0,
        auto_feasible::Bool = true
    )
    qj = QuantileJudgement(est)
    return fit_metalog(qj; terms, regularization, auto_feasible)
end

# ==============================================================================
# 3. BoundedKumaraswamy Distribution (Kumaraswamy 1980)
# ==============================================================================

"""
    BoundedKumaraswamy(a, b) <: Distributions.ContinuousUnivariateDistribution
    BoundedKumaraswamy(a, b, lower, upper)

Double-bounded Kumaraswamy distribution (Kumaraswamy 1980) with positive shape parameters
`a > 0`, `b > 0` supported on arbitrary `[lower, upper]` (default `[0, 1]`), generalising
`Distributions.Kumaraswamy` without exporting a conflicting symbol.

Possesses closed-form CDF and quantile functions

```math
F(x) = 1 - \\bigl(1 - u^a\\bigr)^b, \\qquad
Q(p) = \\mathrm{lower} + (\\mathrm{upper} - \\mathrm{lower})
\\bigl(1 - (1 - p)^{1/b}\\bigr)^{1/a}, \\qquad
u = \\frac{x - \\mathrm{lower}}{\\mathrm{upper} - \\mathrm{lower}},
```

making it an analytically tractable alternative to the Beta distribution for bounded expert
elicitation.
"""
struct BoundedKumaraswamy{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    a::T
    b::T
    lower::T
    upper::T

    function BoundedKumaraswamy{T}(a::T, b::T, lower::T, upper::T) where {T <: Real}
        (isfinite(a) && a > zero(T)) ||
            throw(ArgumentError("BoundedKumaraswamy shape parameter a must be finite and > 0, got $a"))
        (isfinite(b) && b > zero(T)) ||
            throw(ArgumentError("BoundedKumaraswamy shape parameter b must be finite and > 0, got $b"))
        (isfinite(lower) && isfinite(upper) && lower < upper) ||
            throw(
            QuantileOrderError(
                :bounds, [Float64(lower), Float64(upper)],
                "BoundedKumaraswamy bounds must be finite with lower < upper, got [$lower, $upper]"
            )
        )
        return new{T}(a, b, lower, upper)
    end
end

function BoundedKumaraswamy(a::Real, b::Real, lower::Real, upper::Real)
    T = float(promote_type(typeof(a), typeof(b), typeof(lower), typeof(upper)))
    return BoundedKumaraswamy{T}(T(a), T(b), T(lower), T(upper))
end

function BoundedKumaraswamy(a::Real, b::Real)
    T = float(promote_type(typeof(a), typeof(b)))
    return BoundedKumaraswamy{T}(T(a), T(b), zero(T), one(T))
end

Distributions.params(d::BoundedKumaraswamy) = (d.a, d.b, d.lower, d.upper)
Distributions.partype(::BoundedKumaraswamy{T}) where {T} = T
Distributions.minimum(d::BoundedKumaraswamy) = d.lower
Distributions.maximum(d::BoundedKumaraswamy) = d.upper
Distributions.insupport(d::BoundedKumaraswamy, x::Real) = d.lower <= x <= d.upper

function Distributions.cdf(d::BoundedKumaraswamy, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    xf <= lo && return 0.0
    xf >= hi && return 1.0
    u = (xf - lo) / (hi - lo)
    return clamp(-expm1(Float64(d.b) * log1p(-(u^Float64(d.a)))), 0.0, 1.0)
end

function Distributions.quantile(d::BoundedKumaraswamy, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return Float64(d.lower)
    pf == 1.0 && return Float64(d.upper)
    u = (-expm1(log1p(-pf) / Float64(d.b)))^(1.0 / Float64(d.a))
    return Float64(d.lower) + (Float64(d.upper) - Float64(d.lower)) * u
end

function Distributions.logpdf(d::BoundedKumaraswamy, x::Real)
    xf = Float64(x)
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    (lo <= xf <= hi) || return -Inf
    span = hi - lo
    a = Float64(d.a)
    b = Float64(d.b)
    if xf == lo
        a == 1.0 && return log(a) + log(b) - log(span)
        return a > 1.0 ? -Inf : Inf
    elseif xf == hi
        b == 1.0 && return log(a) + log(b) - log(span)
        return b > 1.0 ? -Inf : Inf
    end
    u = (xf - lo) / span
    return log(a) + log(b) + (a - 1.0) * log(u) + (b - 1.0) * log1p(-(u^a)) - log(span)
end

function Distributions.pdf(d::BoundedKumaraswamy, x::Real)
    lp = Distributions.logpdf(d, x)
    return isfinite(lp) ? exp(lp) : (lp == Inf ? Inf : 0.0)
end

function Distributions.mode(d::BoundedKumaraswamy)
    a = Float64(d.a)
    b = Float64(d.b)
    (a >= 1.0 && b >= 1.0) ||
        throw(
        DomainError(
            (d.a, d.b),
            "BoundedKumaraswamy mode is only defined for a >= 1 and b >= 1"
        )
    )
    span = Float64(d.upper) - Float64(d.lower)
    if a == 1.0 && b == 1.0
        return Float64(d.lower)
    elseif a == 1.0
        return Float64(d.lower)
    elseif b == 1.0
        return Float64(d.upper)
    end
    u_mode = ((a - 1.0) / (a * b - 1.0))^(1.0 / a)
    return Float64(d.lower) + span * u_mode
end

function _kumaraswamy_raw_moment(a::Float64, b::Float64, r::Int)
    return exp(log(b) + loggamma(1.0 + r / a) + loggamma(b) - loggamma(1.0 + r / a + b))
end

function Statistics.mean(d::BoundedKumaraswamy)
    m1 = _kumaraswamy_raw_moment(Float64(d.a), Float64(d.b), 1)
    return Float64(d.lower) + (Float64(d.upper) - Float64(d.lower)) * m1
end

function Statistics.var(d::BoundedKumaraswamy)
    a = Float64(d.a)
    b = Float64(d.b)
    m1 = _kumaraswamy_raw_moment(a, b, 1)
    m2 = _kumaraswamy_raw_moment(a, b, 2)
    span = Float64(d.upper) - Float64(d.lower)
    return span^2 * max(0.0, m2 - m1 * m1)
end

Base.rand(rng::AbstractRNG, d::BoundedKumaraswamy) = Distributions.quantile(d, rand(rng))

function _fit_kumaraswamy(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :kumaraswamy,
            ":kumaraswamy requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    span = upper - lower
    u = (vals .- lower) ./ span
    all(x -> 0.0 < x < 1.0, u) ||
        throw(
        ElicitationFitError(
            :kumaraswamy,
            "all quantile values must lie strictly inside ($lower, $upper)"
        )
    )
    obj = let probs = probs, u = u, w = w
        theta -> begin
            a = exp(clamp(theta[1], -10.0, 10.0))
            b = exp(clamp(theta[2], -10.0, 10.0))
            (isfinite(a) && isfinite(b) && 1.0e-4 < a < 1.0e4 && 1.0e-4 < b < 1.0e4) || return 1.0e12
            return _cdf_ssq(BoundedKumaraswamy(a, b), probs, u, w)
        end
    end
    starts = [
        Float64[log(2.0), log(2.0)], Float64[log(1.0), log(2.0)],
        Float64[log(2.0), log(1.0)], Float64[log(4.0), log(4.0)],
        Float64[log(0.7), log(1.5)],
    ]
    best, ssq = _optimise_2d(obj, starts)
    a_hat = exp(clamp(best[1], -10.0, 10.0))
    b_hat = exp(clamp(best[2], -10.0, 10.0))
    d_hat = BoundedKumaraswamy(a_hat, b_hat, lower, upper)
    return d_hat, ssq, (; a = a_hat, b = b_hat, lower = lower, upper = upper)
end

# ==============================================================================
# 4. Trapezoidal Distribution (van Dorp & Kotz 2003)
# ==============================================================================

"""
    Trapezoidal(a, b, c, d) <: Distributions.ContinuousUnivariateDistribution

Piecewise-linear trapezoidal distribution (van Dorp & Kotz 2003) with vertices
`a <= b <= c <= d` and `a < d`, combining a linear rise on `[a, b]`, a flat modal plateau on
`[b, c]` of height `h = 2 / ((d - a) + (c - b))`, and a linear decline on `[c, d]`.

Reduces exactly to `Uniform(a, d)` when `a == b && c == d` and to `TriangularDist(a, d, b)`
when `b == c`. `mode(t)` returns the unique mode `b` when `b == c` and the plateau midpoint
`(b + c) / 2` when `b < c`.
"""
struct Trapezoidal{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    a::T
    b::T
    c::T
    d::T

    function Trapezoidal{T}(a::T, b::T, c::T, d::T) where {T <: Real}
        (isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d)) ||
            throw(
            QuantileOrderError(
                :trapezoidal,
                [Float64(a), Float64(b), Float64(c), Float64(d)],
                "Trapezoidal vertices must all be finite, got [$a, $b, $c, $d]"
            )
        )
        (a <= b <= c <= d && a < d) ||
            throw(
            QuantileOrderError(
                :trapezoidal,
                [Float64(a), Float64(b), Float64(c), Float64(d)],
                "Trapezoidal vertices must satisfy a <= b <= c <= d and a < d, got [$a, $b, $c, $d]"
            )
        )
        return new{T}(a, b, c, d)
    end
end

function Trapezoidal(a::Real, b::Real, c::Real, d::Real)
    T = float(promote_type(typeof(a), typeof(b), typeof(c), typeof(d)))
    return Trapezoidal{T}(T(a), T(b), T(c), T(d))
end

function _trap_height(t::Trapezoidal)
    return 2.0 / (
        (Float64(t.d) - Float64(t.a)) +
            (Float64(t.c) - Float64(t.b))
    )
end

Distributions.params(t::Trapezoidal) = (t.a, t.b, t.c, t.d)
Distributions.partype(::Trapezoidal{T}) where {T} = T
Distributions.minimum(t::Trapezoidal) = t.a
Distributions.maximum(t::Trapezoidal) = t.d
Distributions.insupport(t::Trapezoidal, x::Real) = t.a <= x <= t.d
Distributions.mode(t::Trapezoidal) = (t.b + t.c) / 2

function Distributions.pdf(t::Trapezoidal, x::Real)
    xf = Float64(x)
    a = Float64(t.a)
    b = Float64(t.b)
    c = Float64(t.c)
    d = Float64(t.d)
    (a <= xf <= d) || return 0.0
    h = _trap_height(t)
    if xf < b
        return h * (xf - a) / (b - a)
    elseif xf <= c
        return h
    else
        return h * (d - xf) / (d - c)
    end
end

function Distributions.logpdf(t::Trapezoidal, x::Real)
    v = Distributions.pdf(t, x)
    return v > 0.0 ? log(v) : -Inf
end

function Distributions.cdf(t::Trapezoidal, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    a = Float64(t.a)
    b = Float64(t.b)
    c = Float64(t.c)
    d = Float64(t.d)
    xf <= a && return 0.0
    xf >= d && return 1.0
    h = _trap_height(t)
    if xf < b
        return 0.5 * h * (xf - a)^2 / (b - a)
    elseif xf <= c
        return 0.5 * h * ((b - a) + 2.0 * (xf - b))
    else
        return 1.0 - 0.5 * h * (d - xf)^2 / (d - c)
    end
end

function Distributions.quantile(t::Trapezoidal, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    a = Float64(t.a)
    b = Float64(t.b)
    c = Float64(t.c)
    d = Float64(t.d)
    pf == 0.0 && return a
    pf == 1.0 && return d
    h = _trap_height(t)
    p_b = 0.5 * h * (b - a)
    p_c = 1.0 - 0.5 * h * (d - c)
    if pf < p_b
        return a + sqrt(2.0 * pf * (b - a) / h)
    elseif pf <= p_c
        return b + (pf - p_b) / h
    else
        return d - sqrt(2.0 * (1.0 - pf) * (d - c) / h)
    end
end

function Statistics.mean(t::Trapezoidal)
    a = Float64(t.a)
    bp = Float64(t.b) - a
    cp = Float64(t.c) - a
    dp = Float64(t.d) - a
    return a + (dp^2 + cp * dp + cp^2 - bp^2) / (3.0 * (dp + cp - bp))
end

function Statistics.var(t::Trapezoidal)
    a = Float64(t.a)
    bp = Float64(t.b) - a
    cp = Float64(t.c) - a
    dp = Float64(t.d) - a
    denom = dp + cp - bp
    m1 = (dp^2 + cp * dp + cp^2 - bp^2) / (3.0 * denom)
    m2 = ((dp + cp) * (dp^2 + cp^2) - bp^3) / (6.0 * denom)
    return max(0.0, m2 - m1 * m1)
end

Base.rand(rng::AbstractRNG, t::Trapezoidal) = Distributions.quantile(t, rand(rng))

function _fit_trapezoidal(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :trapezoidal,
            ":trapezoidal requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    span = upper - lower
    obj = let probs = probs, vals = vals, w = w, lo = lower, hi = upper, span = span
        theta -> begin
            local ut1 = _expit(clamp(theta[1], -30.0, 30.0))
            local ut2 = _expit(clamp(theta[2], -30.0, 30.0))
            local bt = lo + span * ut1
            local ct = bt + (hi - bt) * ut2
            return _cdf_ssq(Trapezoidal(lo, bt, ct, hi), probs, vals, w)
        end
    end
    starts = [
        Float64[_logit(0.25), _logit(0.5)], Float64[_logit(0.4), _logit(0.2)],
        Float64[_logit(0.5), _logit(0.01)], Float64[_logit(0.1), _logit(0.8)],
    ]
    best, ssq = _optimise_2d(obj, starts)
    u1 = _expit(clamp(best[1], -30.0, 30.0))
    u2 = _expit(clamp(best[2], -30.0, 30.0))
    b_hat = lower + span * u1
    c_hat = b_hat + (upper - b_hat) * u2
    d_hat = Trapezoidal(lower, b_hat, c_hat, upper)
    # Also check exact triangular limit (b == c) via Brent in case plateau collapses
    tri_d, tri_ssq, tri_p = _fit_triangular(probs, vals, w, lower, upper)
    if tri_ssq < ssq
        m_tri = tri_p.mode
        return Trapezoidal(lower, m_tri, m_tri, upper), tri_ssq,
            (; a = lower, b = m_tri, c = m_tri, d = upper)
    end
    return d_hat, ssq, (; a = lower, b = b_hat, c = c_hat, d = upper)
end

# ==============================================================================
# 5. BoundedLogitNormal Distribution
# ==============================================================================

"""
    BoundedLogitNormal(μ, σ) <: Distributions.ContinuousUnivariateDistribution
    BoundedLogitNormal(μ, σ, lower, upper)

Logit-Normal distribution supported on arbitrary `(lower, upper)` (default `(0, 1)`),
defined by `X = lower + (upper - lower) * expit(Z)` where `Z ~ Normal(μ, σ)` with `σ > 0`.
Generalises `Distributions.LogitNormal` to arbitrary finite bounds and adds accurate
adaptive-panel 32-point Gauss–Legendre `mean` and `var` without exporting a conflicting
symbol.
"""
struct BoundedLogitNormal{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    μ::T
    σ::T
    lower::T
    upper::T

    function BoundedLogitNormal{T}(μ::T, σ::T, lower::T, upper::T) where {T <: Real}
        isfinite(μ) ||
            throw(ArgumentError("BoundedLogitNormal location μ must be finite, got $μ"))
        (isfinite(σ) && σ > zero(T)) ||
            throw(ArgumentError("BoundedLogitNormal scale σ must be finite and > 0, got $σ"))
        (isfinite(lower) && isfinite(upper) && lower < upper) ||
            throw(
            QuantileOrderError(
                :bounds, [Float64(lower), Float64(upper)],
                "BoundedLogitNormal bounds must be finite with lower < upper, got [$lower, $upper]"
            )
        )
        return new{T}(μ, σ, lower, upper)
    end
end

function BoundedLogitNormal(μ::Real, σ::Real, lower::Real, upper::Real)
    T = float(promote_type(typeof(μ), typeof(σ), typeof(lower), typeof(upper)))
    return BoundedLogitNormal{T}(T(μ), T(σ), T(lower), T(upper))
end

function BoundedLogitNormal(μ::Real, σ::Real)
    T = float(promote_type(typeof(μ), typeof(σ)))
    return BoundedLogitNormal{T}(T(μ), T(σ), zero(T), one(T))
end

Distributions.params(d::BoundedLogitNormal) = (d.μ, d.σ, d.lower, d.upper)
Distributions.partype(::BoundedLogitNormal{T}) where {T} = T
Distributions.minimum(d::BoundedLogitNormal) = d.lower
Distributions.maximum(d::BoundedLogitNormal) = d.upper
Distributions.insupport(d::BoundedLogitNormal, x::Real) = d.lower <= x <= d.upper

function Statistics.median(d::BoundedLogitNormal)
    return Float64(d.lower) + (Float64(d.upper) - Float64(d.lower)) * _expit(Float64(d.μ))
end

function Distributions.logpdf(d::BoundedLogitNormal, x::Real)
    xf = Float64(x)
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    (lo < xf < hi) || return -Inf
    dx_lo = xf - lo
    dx_hi = hi - xf
    z = log(dx_lo) - log(dx_hi)
    return Float64(Distributions.logpdf(Normal(Float64(d.μ), Float64(d.σ)), z)) +
        log(hi - lo) - log(dx_lo) - log(dx_hi)
end

function Distributions.pdf(d::BoundedLogitNormal, x::Real)
    lp = Distributions.logpdf(d, x)
    return isfinite(lp) ? exp(lp) : 0.0
end

function Distributions.cdf(d::BoundedLogitNormal, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    lo = Float64(d.lower)
    hi = Float64(d.upper)
    xf <= lo && return 0.0
    xf >= hi && return 1.0
    z = log(xf - lo) - log(hi - xf)
    return Float64(Distributions.cdf(Normal(Float64(d.μ), Float64(d.σ)), z))
end

function Distributions.quantile(d::BoundedLogitNormal, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return Float64(d.lower)
    pf == 1.0 && return Float64(d.upper)
    z = Float64(Distributions.quantile(Normal(Float64(d.μ), Float64(d.σ)), pf))
    return Float64(d.lower) + (Float64(d.upper) - Float64(d.lower)) * _expit(z)
end

function _logitnormal_unit_moments(μ::Float64, σ::Float64)
    # Build adaptive panels on z ∈ [-10, 10] refined around transition z0 = -μ/σ
    pts = collect(range(-10.0, 10.0; length = 13))
    z0 = -μ / σ
    for mult in (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)
        zp = z0 + mult / σ
        if -10.0 < zp < 10.0
            push!(pts, zp)
        end
    end
    sort!(pts)
    panels = Float64[pts[1]]
    for i in 2:length(pts)
        if pts[i] - panels[end] > 1.0e-11
            push!(panels, pts[i])
        end
    end
    panels[end] = 10.0

    inv_s2pi = 1.0 / sqrt(2.0 * π)
    f1 = let μ = μ, σ = σ, inv_s2pi = inv_s2pi
        z -> _expit(μ + σ * z) * inv_s2pi * exp(-0.5 * z * z)
    end
    m1 = _panel_integral(f1, panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS)
    f2 = let μ = μ, σ = σ, m1 = m1, inv_s2pi = inv_s2pi
        z -> (_expit(μ + σ * z) - m1)^2 * inv_s2pi * exp(-0.5 * z * z)
    end
    v = max(0.0, _panel_integral(f2, panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS))
    return m1, v
end

function Statistics.mean(d::BoundedLogitNormal)
    m1, _ = _logitnormal_unit_moments(Float64(d.μ), Float64(d.σ))
    return Float64(d.lower) + (Float64(d.upper) - Float64(d.lower)) * m1
end

function Statistics.var(d::BoundedLogitNormal)
    _, v = _logitnormal_unit_moments(Float64(d.μ), Float64(d.σ))
    span = Float64(d.upper) - Float64(d.lower)
    return span * span * v
end

function Base.rand(rng::AbstractRNG, d::BoundedLogitNormal)
    z = Float64(d.μ) + Float64(d.σ) * randn(rng)
    return Float64(d.lower) + (Float64(d.upper) - Float64(d.lower)) * _expit(z)
end

function _fit_logitnormal(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :logitnormal,
            ":logitnormal requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    all(x -> lower < x < upper, vals) ||
        throw(
        ElicitationFitError(
            :logitnormal,
            "all quantile values must lie strictly inside ($lower, $upper)"
        )
    )
    z = Float64[log(v - lower) - log(upper - v) for v in vals]
    d_n, ssq, np = _fit_normal(probs, z, w)
    d_hat = BoundedLogitNormal(np.mean, np.sd, lower, upper)
    return d_hat, ssq, (; mu = np.mean, sigma = np.sd, lower = lower, upper = upper)
end

# ==============================================================================
# 6. SplitNormal (Fechner / Two-Piece Normal) & fit_split_normal
# ==============================================================================

"""
    SplitNormal(mode, σ_low, σ_high) <: Distributions.ContinuousUnivariateDistribution

Asymmetric two-piece normal (Fechner / Split-Normal) distribution with unique `mode` and
separate lower and upper half-standard-deviations `σ_low > 0` and `σ_high > 0`:

```math
f(x) = \\sqrt{\\frac{2}{\\pi}} \\frac{1}{\\sigma_{\\mathrm{low}} + \\sigma_{\\mathrm{high}}}
\\exp\\!\\left(-\\frac{(x - \\mathrm{mode})^2}{2\\sigma(x)^2}\\right), \\qquad
\\sigma(x) = \\begin{cases} \\sigma_{\\mathrm{low}}, & x \\le \\mathrm{mode}, \\\\
\\sigma_{\\mathrm{high}}, & x > \\mathrm{mode}. \\end{cases}
```

Reduces identically to `Normal(mode, σ)` when `σ_low == σ_high == σ`. See also
[`fit_split_normal`](@ref).
"""
struct SplitNormal{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    mode::T
    σ_low::T
    σ_high::T

    function SplitNormal{T}(mode::T, σ_low::T, σ_high::T) where {T <: Real}
        isfinite(mode) ||
            throw(ArgumentError("SplitNormal mode must be finite, got $mode"))
        (isfinite(σ_low) && σ_low > zero(T)) ||
            throw(ArgumentError("SplitNormal σ_low must be finite and > 0, got $σ_low"))
        (isfinite(σ_high) && σ_high > zero(T)) ||
            throw(ArgumentError("SplitNormal σ_high must be finite and > 0, got $σ_high"))
        return new{T}(mode, σ_low, σ_high)
    end
end

function SplitNormal(mode::Real, σ_low::Real, σ_high::Real)
    T = float(promote_type(typeof(mode), typeof(σ_low), typeof(σ_high)))
    return SplitNormal{T}(T(mode), T(σ_low), T(σ_high))
end

Distributions.params(d::SplitNormal) = (d.mode, d.σ_low, d.σ_high)
Distributions.partype(::SplitNormal{T}) where {T} = T
Distributions.minimum(::SplitNormal{T}) where {T} = T(-Inf)
Distributions.maximum(::SplitNormal{T}) where {T} = T(Inf)
Distributions.insupport(::SplitNormal, x::Real) = !isnan(x) && isfinite(x)
Distributions.mode(d::SplitNormal) = d.mode

function Distributions.logpdf(d::SplitNormal, x::Real)
    xf = Float64(x)
    isfinite(xf) || return -Inf
    m = Float64(d.mode)
    s1 = Float64(d.σ_low)
    s2 = Float64(d.σ_high)
    s = xf <= m ? s1 : s2
    return 0.5 * log(2.0 / π) - log(s1 + s2) - 0.5 * ((xf - m) / s)^2
end

function Distributions.pdf(d::SplitNormal, x::Real)
    xf = Float64(x)
    isfinite(xf) || return 0.0
    return exp(Distributions.logpdf(d, xf))
end

function Distributions.cdf(d::SplitNormal, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    xf == -Inf && return 0.0
    xf == Inf && return 1.0
    m = Float64(d.mode)
    s1 = Float64(d.σ_low)
    s2 = Float64(d.σ_high)
    pm = s1 / (s1 + s2)
    if xf <= m
        return 2.0 * pm * Float64(Distributions.cdf(Normal(), (xf - m) / s1))
    else
        return 1.0 - 2.0 * (1.0 - pm) * Float64(Distributions.ccdf(Normal(), (xf - m) / s2))
    end
end

function Distributions.quantile(d::SplitNormal, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return -Inf
    pf == 1.0 && return Inf
    m = Float64(d.mode)
    s1 = Float64(d.σ_low)
    s2 = Float64(d.σ_high)
    pm = s1 / (s1 + s2)
    if pf <= pm
        return m + s1 * Float64(Distributions.quantile(Normal(), pf / (2.0 * pm)))
    else
        return m -
            s2 * Float64(
            Distributions.quantile(
                Normal(),
                (1.0 - pf) / (2.0 * (1.0 - pm))
            )
        )
    end
end

function Statistics.mean(d::SplitNormal)
    return Float64(d.mode) + sqrt(2.0 / π) * (Float64(d.σ_high) - Float64(d.σ_low))
end

function Statistics.var(d::SplitNormal)
    s1 = Float64(d.σ_low)
    s2 = Float64(d.σ_high)
    diff = s2 - s1
    return (1.0 - 2.0 / π) * diff * diff + s1 * s2
end

function Distributions.skewness(d::SplitNormal)
    s1 = Float64(d.σ_low)
    s2 = Float64(d.σ_high)
    diff = s2 - s1
    v = Statistics.var(d)
    mu3 = sqrt(2.0 / π) * diff * ((4.0 / π - 1.0) * diff * diff + s1 * s2)
    return mu3 / (v * sqrt(v))
end

function Base.rand(rng::AbstractRNG, d::SplitNormal)
    m = Float64(d.mode)
    s1 = Float64(d.σ_low)
    s2 = Float64(d.σ_high)
    pm = s1 / (s1 + s2)
    if rand(rng) < pm
        return m - s1 * abs(randn(rng))
    else
        return m + s2 * abs(randn(rng))
    end
end

"""
    fit_split_normal(low, best, high; confidence=0.80, expert=:expert_1,
                     variable=:parameter) -> FittedElicitation
    fit_split_normal(est::IDEAEstimate) -> FittedElicitation
    fit_split_normal(est::RescaledIDEAEstimate) -> FittedElicitation

Fit the unique [`SplitNormal`](@ref) distribution with mode `best` whose central
`confidence` credible interval `[Q((1 - C)/2), Q((1 + C)/2)]` matches `[low, high]`
exactly (`low < best < high`).

Accounts for the exact asymmetric probability mass split `p_m = σ_low / (σ_low + σ_high)`
at the mode so both `cdf(d, low) == (1 - C)/2` and `cdf(d, high) == (1 + C)/2` hold to
machine precision (`< 1e-13`).
"""
function fit_split_normal(
        low::Real, best::Real, high::Real;
        confidence::Real = 0.8,
        expert::Union{Symbol, AbstractString} = :expert_1,
        variable::Union{Symbol, AbstractString} = :parameter
    )
    l = Float64(low)
    m = Float64(best)
    h = Float64(high)
    conf = Float64(confidence)
    (isfinite(l) && isfinite(m) && isfinite(h)) ||
        throw(
        QuantileOrderError(
            :splitnormal, [l, m, h],
            "low, best, and high must be finite, got [$l, $m, $h]"
        )
    )
    (l < m < h) ||
        throw(
        QuantileOrderError(
            :splitnormal, [l, m, h],
            "fit_split_normal requires strictly ordered low < best < high, got [$l, $m, $h]"
        )
    )
    (isfinite(conf) && 0.0 < conf < 1.0) ||
        throw(ArgumentError("confidence must lie strictly in (0, 1), got $confidence"))

    alpha = 0.5 * (1.0 - conf)
    d1 = m - l
    d2 = h - m
    if isapprox(d1, d2; rtol = 1.0e-14, atol = 1.0e-15)
        z = -Float64(Distributions.quantile(Normal(), alpha))
        s1 = d1 / z
        s2 = d2 / z
    else
        # Solve strictly increasing log(g(r)) = log(d1 / d2) on r ∈ (α/(1-α), (1-α)/α)
        # where g(r) = r * z1(r) / z2(r), z1(r) = -Φ^{-1}(α(1+r)/(2r)), z2(r) = -Φ^{-1}(α(1+r)/2)
        r_min = alpha / (1.0 - alpha)
        r_max = (1.0 - alpha) / alpha
        log_target = log(d1) - log(d2)
        u_lo = log(r_min)
        u_hi = log(r_max)
        # Shrink endpoints slightly away from vertical asymptotes where z1 or z2 == 0
        eps_u = 1.0e-14 * (u_hi - u_lo)
        log_g = let alpha = alpha
            u -> begin
                local r = exp(u)
                local z1_r = -Float64(
                    Distributions.quantile(
                        Normal(),
                        alpha * (1.0 + r) / (2.0 * r)
                    )
                )
                local z2_r = -Float64(
                    Distributions.quantile(
                        Normal(),
                        alpha * (1.0 + r) / 2.0
                    )
                )
                return u + log(z1_r) - log(z2_r)
            end
        end
        u_star = _bisect_monotone(
            log_g, u_lo + eps_u, u_hi - eps_u, log_target;
            tol = 1.0e-14, maxiter = 120
        )
        r_star = exp(u_star)
        z1 = -Float64(
            Distributions.quantile(
                Normal(),
                alpha * (1.0 + r_star) / (2.0 * r_star)
            )
        )
        z2 = -Float64(Distributions.quantile(Normal(), alpha * (1.0 + r_star) / 2.0))
        s1 = d1 / z1
        s2 = d2 / z2
    end

    d = SplitNormal(m, s1, s2)
    ssq = _cdf_ssq(d, Float64[alpha, 1.0 - alpha], Float64[l, h], Float64[1.0, 1.0])
    params = (;
        mode = m, sigma_low = s1, sigma_high = s2, mean = Statistics.mean(d),
        variance = Statistics.var(d), confidence = conf,
    )
    return FittedElicitation(
        Symbol(expert), Symbol(variable), :splitnormal, d, ssq, -Inf,
        Inf, params, Dict{Symbol, Float64}(:splitnormal => ssq),
        nothing
    )
end

function fit_split_normal(est::IDEAEstimate)
    return fit_split_normal(
        est.low, est.best, est.high; confidence = est.confidence,
        expert = est.expert, variable = est.variable
    )
end

function fit_split_normal(est::RescaledIDEAEstimate)
    return fit_split_normal(
        est.low, est.best, est.high; confidence = est.target_confidence,
        expert = est.expert, variable = est.variable
    )
end

function _fit_splitnormal(probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64})
    m0, s0 = _initial_loc_scale(probs, vals)
    obj = let probs = probs, vals = vals, w = w
        theta -> begin
            m = theta[1]
            s1 = exp(clamp(theta[2], -25.0, 25.0))
            s2 = exp(clamp(theta[3], -25.0, 25.0))
            (isfinite(m) && isfinite(s1) && isfinite(s2) && s1 > 0.0 && s2 > 0.0) ||
                return 1.0e12
            return _cdf_ssq(SplitNormal(m, s1, s2), probs, vals, w)
        end
    end
    starts = Vector{Float64}[
        Float64[m0, log(s0), log(s0)],
        Float64[
            m0, log(max(s0 * 0.7, 1.0e-6)),
            log(max(s0 * 1.3, 1.0e-6)),
        ],
        Float64[
            m0, log(max(s0 * 1.3, 1.0e-6)),
            log(max(s0 * 0.7, 1.0e-6)),
        ],
    ]
    if length(probs) == 3 && isapprox(probs[1] + probs[3], 1.0; atol = 1.0e-9) &&
            vals[1] < vals[2] < vals[3]
        f_sn = fit_split_normal(
            vals[1], vals[2], vals[3];
            confidence = probs[3] - probs[1]
        )
        push!(
            starts,
            Float64[
                f_sn.params.mode, log(f_sn.params.sigma_low),
                log(f_sn.params.sigma_high),
            ]
        )
    end
    best_x = copy(starts[1])
    best_f = obj(best_x)
    nm_opts = Optim.Options(; iterations = 4000, f_abstol = 1.0e-15, x_abstol = 1.0e-12)
    bfgs_opts = Optim.Options(; iterations = 1000, g_tol = 1.0e-12, f_abstol = 1.0e-15)
    for x0 in starts
        f0 = obj(x0)
        isfinite(f0) || continue
        res_nm = Optim.optimize(obj, x0, Optim.NelderMead(), nm_opts)
        x_nm = Optim.minimizer(res_nm)
        f_nm = Optim.minimum(res_nm)
        if isfinite(f_nm) && f_nm < best_f
            best_f = f_nm
            best_x = copy(x_nm)
        end
        res_bf = try
            Optim.optimize(obj, x_nm, Optim.BFGS(), bfgs_opts)
        catch
            nothing
        end
        if res_bf !== nothing
            f_bf = Optim.minimum(res_bf)
            if isfinite(f_bf) && f_bf < best_f
                best_f = f_bf
                best_x = copy(Optim.minimizer(res_bf))
            end
        end
    end
    m_hat = best_x[1]
    s1_hat = exp(clamp(best_x[2], -25.0, 25.0))
    s2_hat = exp(clamp(best_x[3], -25.0, 25.0))
    d_hat = SplitNormal(m_hat, s1_hat, s2_hat)
    return d_hat, best_f, (; mode = m_hat, sigma_low = s1_hat, sigma_high = s2_hat)
end

# ==============================================================================
# 7. EmpiricalContinuous (CRAN mc2d::empiricalC)
# ==============================================================================

"""
    EmpiricalContinuous(min_val, max_val, values, cumprobs=nothing) <: Distributions.ContinuousUnivariateDistribution
    EmpiricalContinuous(samples; lower=minimum(samples), upper=maximum(samples))

Piecewise-linear continuous empirical distribution supported on `[min_val, max_val]`
matching CRAN `mc2d::empiricalC` (Pouillot & Delignette-Muller 2010).

- When `cumprobs` is supplied, linearly interpolates the cumulative distribution function
  through `(min_val, 0)`, `(values[k], cumprobs[k])`, and `(max_val, 1)`, yielding a
  piecewise-constant PDF, exact piecewise-linear CDF and quantile function, and exact
  closed-form `mean` and `var`.
- When `cumprobs === nothing`, constructs empirical cumulative probabilities from the
  sorted `values` (grouping any repeated values cleanly without point masses).
"""
struct EmpiricalContinuous{T <: Real} <: Distributions.ContinuousUnivariateDistribution
    knots::Vector{T}
    cumprobs::Vector{T}

    function EmpiricalContinuous{T}(
            knots::AbstractVector{<:Real},
            cumprobs::AbstractVector{<:Real}
        ) where {T <: Real}
        ks = T[T(x) for x in knots]
        ps = T[T(p) for p in cumprobs]
        length(ks) == length(ps) ||
            throw(ArgumentError("knots length ($(length(ks))) must equal cumprobs length ($(length(ps)))"))
        length(ks) >= 2 ||
            throw(ArgumentError("EmpiricalContinuous requires at least 2 knots"))
        all(isfinite, ks) ||
            throw(
            QuantileOrderError(
                :knots, Float64.(ks),
                "EmpiricalContinuous knots must all be finite"
            )
        )
        all(isfinite, ps) ||
            throw(
            QuantileOrderError(
                :cumprobs, Float64.(ps),
                "EmpiricalContinuous cumprobs must all be finite"
            )
        )
        (ps[1] == zero(T) && ps[end] == one(T)) ||
            throw(
            QuantileOrderError(
                :cumprobs, Float64.(ps),
                "EmpiricalContinuous cumprobs must start at 0 and end at 1, got [$(ps[1]), ..., $(ps[end])]"
            )
        )
        for i in 2:length(ks)
            ks[i] > ks[i - 1] ||
                throw(
                QuantileOrderError(
                    :knots, Float64.(ks),
                    "EmpiricalContinuous knots must be strictly increasing, got $(ks[i - 1]) >= $(ks[i])"
                )
            )
            ps[i] >= ps[i - 1] ||
                throw(
                QuantileOrderError(
                    :cumprobs, Float64.(ps),
                    "EmpiricalContinuous cumprobs must be nondecreasing, got $(ps[i - 1]) > $(ps[i])"
                )
            )
        end
        return new{T}(ks, ps)
    end
end

function _empirical_c_from_samples(lo::Float64, hi::Float64, values::AbstractVector{<:Real})
    isempty(values) &&
        throw(ArgumentError("values must be non-empty for EmpiricalContinuous"))
    sv = sort(Float64[Float64(v) for v in values])
    all(isfinite, sv) ||
        throw(QuantileOrderError(:values, sv, "EmpiricalContinuous values must be finite"))
    (isfinite(lo) && isfinite(hi) && lo < hi) ||
        throw(
        QuantileOrderError(
            :bounds, [lo, hi],
            "EmpiricalContinuous bounds must be finite with min_val < max_val, got [$lo, $hi]"
        )
    )
    (lo <= sv[1] && sv[end] <= hi) ||
        throw(
        QuantileOrderError(
            :values, sv,
            "EmpiricalContinuous values [$(sv[1]), $(sv[end])] must lie within [$lo, $hi]"
        )
    )

    # Group unique sorted values with cumulative counts
    uniq = Float64[sv[1]]
    counts = Int[1]
    for i in 2:length(sv)
        if sv[i] == uniq[end]
            counts[end] += 1
        else
            push!(uniq, sv[i])
            push!(counts, 1)
        end
    end
    n = length(sv)
    cum_c = cumsum(counts)
    K = length(uniq)
    hit_lo = uniq[1] == lo
    hit_hi = uniq[end] == hi

    knots = Float64[]
    cprobs = Float64[]
    if !hit_lo && !hit_hi
        push!(knots, lo)
        push!(cprobs, 0.0)
        for k in 1:K
            push!(knots, uniq[k])
            push!(cprobs, cum_c[k] / (n + 1.0))
        end
        push!(knots, hi)
        push!(cprobs, 1.0)
    elseif hit_lo && hit_hi
        c1 = counts[1]
        denom = n - c1
        push!(knots, lo)
        push!(cprobs, 0.0)
        for k in 2:(K - 1)
            push!(knots, uniq[k])
            push!(cprobs, (cum_c[k] - c1) / denom)
        end
        push!(knots, hi)
        push!(cprobs, 1.0)
    elseif hit_lo && !hit_hi
        c1 = counts[1]
        denom = n - c1 + 1.0
        push!(knots, lo)
        push!(cprobs, 0.0)
        for k in 2:K
            push!(knots, uniq[k])
            push!(cprobs, (cum_c[k] - c1) / denom)
        end
        push!(knots, hi)
        push!(cprobs, 1.0)
    else
        # !hit_lo && hit_hi
        cK = counts[end]
        denom = n - cK + 1.0
        push!(knots, lo)
        push!(cprobs, 0.0)
        for k in 1:(K - 1)
            push!(knots, uniq[k])
            push!(cprobs, cum_c[k] / denom)
        end
        push!(knots, hi)
        push!(cprobs, 1.0)
    end
    return knots, cprobs
end

function EmpiricalContinuous(
        min_val::Real,
        max_val::Real,
        values::AbstractVector{<:Real},
        cumprobs::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    T = float(
        promote_type(
            typeof(min_val), typeof(max_val), eltype(values),
            cumprobs === nothing ? Float64 : eltype(cumprobs)
        )
    )
    lo = Float64(min_val)
    hi = Float64(max_val)
    (isfinite(lo) && isfinite(hi) && lo < hi) ||
        throw(
        QuantileOrderError(
            :bounds, [lo, hi],
            "EmpiricalContinuous bounds must be finite with min_val < max_val, got [$lo, $hi]"
        )
    )
    if cumprobs === nothing
        ks, ps = _empirical_c_from_samples(lo, hi, values)
        return EmpiricalContinuous{T}(ks, ps)
    end

    length(values) == length(cumprobs) ||
        throw(ArgumentError("values length ($(length(values))) must equal cumprobs length ($(length(cumprobs)))"))
    isempty(values) &&
        throw(ArgumentError("values must be non-empty for EmpiricalContinuous"))
    vs = Float64[Float64(v) for v in values]
    ps = Float64[Float64(p) for p in cumprobs]
    all(isfinite, vs) ||
        throw(QuantileOrderError(:values, vs, "EmpiricalContinuous values must be finite"))
    all(p -> isfinite(p) && 0.0 <= p <= 1.0, ps) ||
        throw(
        QuantileOrderError(
            :cumprobs, ps,
            "EmpiricalContinuous cumprobs must lie in [0, 1]"
        )
    )
    for i in 2:length(vs)
        vs[i] >= vs[i - 1] ||
            throw(
            QuantileOrderError(
                :values, vs,
                "EmpiricalContinuous values must be nondecreasing"
            )
        )
        ps[i] >= ps[i - 1] ||
            throw(
            QuantileOrderError(
                :cumprobs, ps,
                "EmpiricalContinuous cumprobs must be nondecreasing"
            )
        )
        if vs[i] == vs[i - 1] && ps[i] != ps[i - 1]
            throw(
                QuantileOrderError(
                    :values, vs,
                    "duplicate value $(vs[i]) with distinct cumprobs ($(ps[i - 1]), $(ps[i])) violates continuity"
                )
            )
        end
    end
    (lo <= vs[1] && vs[end] <= hi) ||
        throw(
        QuantileOrderError(
            :values, vs,
            "EmpiricalContinuous values [$(vs[1]), $(vs[end])] must lie within [$lo, $hi]"
        )
    )
    if vs[1] == lo && ps[1] != 0.0
        throw(
            QuantileOrderError(
                :cumprobs, ps,
                "cumulative probability at min_val ($lo) must be 0.0, got $(ps[1])"
            )
        )
    end
    if vs[end] == hi && ps[end] != 1.0
        throw(
            QuantileOrderError(
                :cumprobs, ps,
                "cumulative probability at max_val ($hi) must be 1.0, got $(ps[end])"
            )
        )
    end

    ks_out = Float64[]
    ps_out = Float64[]
    if vs[1] > lo
        push!(ks_out, lo)
        push!(ps_out, 0.0)
    end
    for i in eachindex(vs)
        if isempty(ks_out) || vs[i] > ks_out[end]
            push!(ks_out, vs[i])
            push!(ps_out, ps[i])
        end
    end
    if ks_out[end] < hi
        push!(ks_out, hi)
        push!(ps_out, 1.0)
    end
    return EmpiricalContinuous{T}(ks_out, ps_out)
end

function EmpiricalContinuous(
        samples::AbstractVector{<:Real};
        lower::Union{Nothing, Real} = nothing,
        upper::Union{Nothing, Real} = nothing
    )
    isempty(samples) &&
        throw(ArgumentError("samples must be non-empty for EmpiricalContinuous"))
    lo = lower === nothing ? minimum(samples) : lower
    hi = upper === nothing ? maximum(samples) : upper
    return EmpiricalContinuous(lo, hi, samples, nothing)
end

Distributions.params(d::EmpiricalContinuous) = (copy(d.knots), copy(d.cumprobs))
Distributions.partype(::EmpiricalContinuous{T}) where {T} = T
Distributions.minimum(d::EmpiricalContinuous) = d.knots[1]
Distributions.maximum(d::EmpiricalContinuous) = d.knots[end]
Distributions.insupport(d::EmpiricalContinuous, x::Real) = d.knots[1] <= x <= d.knots[end]

function Distributions.pdf(d::EmpiricalContinuous, x::Real)
    xf = Float64(x)
    lo = Float64(d.knots[1])
    hi = Float64(d.knots[end])
    (lo <= xf <= hi) || return 0.0
    k = searchsortedlast(d.knots, xf)
    k = clamp(k, 1, length(d.knots) - 1)
    dp = Float64(d.cumprobs[k + 1]) - Float64(d.cumprobs[k])
    dx = Float64(d.knots[k + 1]) - Float64(d.knots[k])
    return dp / dx
end

function Distributions.logpdf(d::EmpiricalContinuous, x::Real)
    v = Distributions.pdf(d, x)
    return v > 0.0 ? log(v) : -Inf
end

function Distributions.cdf(d::EmpiricalContinuous, x::Real)
    xf = Float64(x)
    isnan(xf) && return NaN
    xf <= Float64(d.knots[1]) && return 0.0
    xf >= Float64(d.knots[end]) && return 1.0
    k = clamp(searchsortedlast(d.knots, xf), 1, length(d.knots) - 1)
    t = (xf - Float64(d.knots[k])) / (Float64(d.knots[k + 1]) - Float64(d.knots[k]))
    return Float64(d.cumprobs[k]) +
        t * (Float64(d.cumprobs[k + 1]) - Float64(d.cumprobs[k]))
end

function Distributions.quantile(d::EmpiricalContinuous, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return Float64(d.knots[1])
    pf == 1.0 && return Float64(d.knots[end])
    k = findfirst(c -> Float64(c) >= pf, d.cumprobs)
    (k === nothing || k <= 1) && return Float64(d.knots[1])
    p0 = Float64(d.cumprobs[k - 1])
    p1 = Float64(d.cumprobs[k])
    t = p1 > p0 ? (pf - p0) / (p1 - p0) : 0.0
    return Float64(d.knots[k - 1]) + t * (Float64(d.knots[k]) - Float64(d.knots[k - 1]))
end

function Statistics.mean(d::EmpiricalContinuous)
    acc = 0.0
    for k in 1:(length(d.knots) - 1)
        dp = Float64(d.cumprobs[k + 1]) - Float64(d.cumprobs[k])
        acc += dp * 0.5 * (Float64(d.knots[k]) + Float64(d.knots[k + 1]))
    end
    return acc
end

function Statistics.var(d::EmpiricalContinuous)
    μ = Statistics.mean(d)
    acc = 0.0
    for k in 1:(length(d.knots) - 1)
        dp = Float64(d.cumprobs[k + 1]) - Float64(d.cumprobs[k])
        x0 = Float64(d.knots[k])
        x1 = Float64(d.knots[k + 1])
        mid = 0.5 * (x0 + x1)
        dx = x1 - x0
        acc += dp * (dx * dx / 12.0 + (mid - μ)^2)
    end
    return max(0.0, acc)
end

Base.rand(rng::AbstractRNG, d::EmpiricalContinuous) = Distributions.quantile(d, rand(rng))

function _fit_empirical(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :empirical,
            ":empirical requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    d = EmpiricalContinuous(lower, upper, vals, probs)
    ssq = _cdf_ssq(d, probs, vals, w)
    return d, ssq, (; knots = copy(d.knots), cumprobs = copy(d.cumprobs))
end

# ==============================================================================
# 8. EmpiricalDiscrete (CRAN mc2d::empiricalD)
# ==============================================================================

"""
    EmpiricalDiscrete(values, weights) <: Distributions.DiscreteUnivariateDistribution
    EmpiricalDiscrete(values)

Discrete empirical probability distribution matching CRAN `mc2d::empiricalD` (Pouillot &
Delignette-Muller 2010).

- Collapses duplicate entries in `values` by summing their `weights`, drops zero-weight
  entries, sorts the support ascending, and normalises probabilities to sum to `1`.
- When `weights` is omitted, assigns equal weight to every observation so probabilities
  equal exact empirical frequencies.
"""
struct EmpiricalDiscrete{T <: Real} <: Distributions.DiscreteUnivariateDistribution
    values::Vector{T}
    probs::Vector{Float64}
    cumprobs::Vector{Float64}

    function EmpiricalDiscrete{T}(
            values::AbstractVector{<:Real},
            weights::AbstractVector{<:Real}
        ) where {T <: Real}
        isempty(values) &&
            throw(ArgumentError("EmpiricalDiscrete requires at least 1 value"))
        length(values) == length(weights) ||
            throw(ArgumentError("values length ($(length(values))) must equal weights length ($(length(weights)))"))
        vs = T[T(v) for v in values]
        ws = Float64[Float64(w) for w in weights]
        all(isfinite, vs) ||
            throw(ArgumentError("EmpiricalDiscrete values must all be finite"))
        all(w -> isfinite(w) && w >= 0.0, ws) ||
            throw(ArgumentError("EmpiricalDiscrete weights must be finite and nonnegative"))
        total = sum(ws)
        total > 0.0 ||
            throw(ArgumentError("EmpiricalDiscrete weights must sum to a strictly positive value"))

        # Sort and collapse duplicate values by summing weights
        perm = sortperm(vs)
        u_vals = T[]
        u_weights = Float64[]
        for idx in perm
            w = ws[idx]
            w > 0.0 || continue
            v = vs[idx]
            if !isempty(u_vals) && v == u_vals[end]
                u_weights[end] += w
            else
                push!(u_vals, v)
                push!(u_weights, w)
            end
        end
        probs = u_weights ./ sum(u_weights)
        cprobs = cumsum(probs)
        cprobs[end] = 1.0
        return new{T}(u_vals, probs, cprobs)
    end
end

function EmpiricalDiscrete(
        values::AbstractVector{<:Real},
        weights::AbstractVector{<:Real}
    )
    T = eltype(values)
    return EmpiricalDiscrete{T}(values, weights)
end

function EmpiricalDiscrete(values::AbstractVector{<:Real})
    return EmpiricalDiscrete(values, ones(Float64, length(values)))
end

Base.eltype(::Type{EmpiricalDiscrete{T}}) where {T} = T
Distributions.partype(::EmpiricalDiscrete{T}) where {T} = T
Distributions.params(d::EmpiricalDiscrete) = (copy(d.values), copy(d.probs))
Distributions.minimum(d::EmpiricalDiscrete) = d.values[1]
Distributions.maximum(d::EmpiricalDiscrete) = d.values[end]
Distributions.support(d::EmpiricalDiscrete) = copy(d.values)

function Distributions.insupport(d::EmpiricalDiscrete, x::Real)
    isnan(x) && return false
    idx = searchsortedfirst(d.values, x)
    return idx <= length(d.values) && d.values[idx] == x
end

function Distributions.pdf(d::EmpiricalDiscrete, x::Real)
    isnan(x) && return 0.0
    idx = searchsortedfirst(d.values, x)
    return (idx <= length(d.values) && d.values[idx] == x) ? d.probs[idx] : 0.0
end

function Distributions.logpdf(d::EmpiricalDiscrete, x::Real)
    p = Distributions.pdf(d, x)
    return p > 0.0 ? log(p) : -Inf
end

function Distributions.cdf(d::EmpiricalDiscrete, x::Real)
    isnan(x) && return NaN
    idx = searchsortedlast(d.values, x)
    return idx == 0 ? 0.0 : d.cumprobs[idx]
end

function Distributions.quantile(d::EmpiricalDiscrete, p::Real)
    pf = Float64(p)
    (0.0 <= pf <= 1.0) || throw(DomainError(p, "quantile probability must lie in [0, 1]"))
    pf == 0.0 && return d.values[1]
    pf == 1.0 && return d.values[end]
    idx = searchsortedfirst(d.cumprobs, pf)
    return d.values[clamp(idx, 1, length(d.values))]
end

function Statistics.mean(d::EmpiricalDiscrete)
    acc = 0.0
    @inbounds for i in eachindex(d.values)
        acc += Float64(d.values[i]) * d.probs[i]
    end
    return acc
end

function Statistics.var(d::EmpiricalDiscrete)
    μ = Statistics.mean(d)
    acc = 0.0
    @inbounds for i in eachindex(d.values)
        diff = Float64(d.values[i]) - μ
        acc += d.probs[i] * diff * diff
    end
    return max(0.0, acc)
end

Distributions.mode(d::EmpiricalDiscrete) = d.values[argmax(d.probs)]

function Base.rand(rng::AbstractRNG, d::EmpiricalDiscrete)
    u = rand(rng)
    idx = searchsortedfirst(d.cumprobs, u)
    return d.values[clamp(idx, 1, length(d.values))]
end
