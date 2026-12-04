# Conditional-quantile elicitation P(Y | X = x) across anchor conditioning levels
# using Fritsch-Carlson (1980) monotone PCHIP or linear Wasserstein quantile interpolation
# so experts can specify nonlinear, heteroscedastic, or non-monotone dependence without
# forcing a Gaussian or Iman-Conover rank copula.

# ==============================================================================
# 1. Fritsch-Carlson / Moler Monotone Piecewise Cubic Hermite (PCHIP) Helpers
# ==============================================================================

function _pchip_edge_slope(h0::Float64, h1::Float64, m0::Float64, m1::Float64)
    d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    if (d > 0.0 && m0 <= 0.0) || (d < 0.0 && m0 >= 0.0) || m0 == 0.0
        return 0.0
    end
    if ((m0 > 0.0 && m1 < 0.0) || (m0 < 0.0 && m1 > 0.0)) && abs(d) > 3.0 * abs(m0)
        return 3.0 * m0
    end
    return d
end

function _pchip_slopes(xs::Vector{Float64}, ys::Vector{Float64})
    K = length(xs)
    ds = zeros(Float64, K)
    if K == 2
        s = (ys[2] - ys[1]) / (xs[2] - xs[1])
        ds[1] = s
        ds[2] = s
        return ds
    end
    hs = Vector{Float64}(undef, K - 1)
    ms = Vector{Float64}(undef, K - 1)
    @inbounds for k in 1:(K - 1)
        hk = xs[k + 1] - xs[k]
        hs[k] = hk
        ms[k] = (ys[k + 1] - ys[k]) / hk
    end
    @inbounds for k in 2:(K - 1)
        m_prev = ms[k - 1]
        m_next = ms[k]
        if (m_prev > 0.0 && m_next > 0.0) || (m_prev < 0.0 && m_next < 0.0)
            w1 = 2.0 * hs[k] + hs[k - 1]
            w2 = hs[k] + 2.0 * hs[k - 1]
            ds[k] = (w1 + w2) / (w1 / m_prev + w2 / m_next)
        else
            ds[k] = 0.0
        end
    end
    ds[1] = _pchip_edge_slope(hs[1], hs[2], ms[1], ms[2])
    ds[K] = _pchip_edge_slope(hs[K - 1], hs[K - 2], ms[K - 1], ms[K - 2])
    return ds
end

@inline function _pchip_eval_seg(
        x0::Float64, x1::Float64,
        y0::Float64, y1::Float64,
        d0::Float64, d1::Float64,
        x::Float64
    )
    h = x1 - x0
    t = (x - x0) / h
    om = 1.0 - t
    h00 = (1.0 + 2.0 * t) * om * om
    h10 = t * om * om
    h01 = t * t * (3.0 - 2.0 * t)
    h11 = t * t * (t - 1.0)
    return h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1
end

function _find_anchor_segment(xs::Vector{Float64}, x::Float64)
    # Assumes xs[1] < x < xs[end]
    k = searchsortedlast(xs, x)
    return clamp(k, 1, length(xs) - 1)
end

# Dense symmetric probability grid containing 0.5 exactly at index 53
const _COND_PROB_GRID = Float64[
    0.0005, 0.002, 0.005,
    (0.01 * i for i in 1:99)...,
    0.995, 0.998, 0.9995,
]
const _COND_MEDIAN_IDX = 53

# ==============================================================================
# 2. ConditionalQuantileJudgement & ConditionalElicitationModel
# ==============================================================================

"""
    ConditionalQuantileJudgement(condition_value, judgement; condition_variable=:x,
                                 response_variable=judgement.variable,
                                 expert=judgement.expert)
    ConditionalQuantileJudgement(condition_value, probs, values; lower=-Inf, upper=Inf,
                                 condition_variable=:x, response_variable=:y,
                                 expert=:expert_1, weights=nothing, confidence=nothing)
    ConditionalQuantileJudgement(condition_value, est::Union{IDEAEstimate,RescaledIDEAEstimate};
                                 target=0.80, scale=:linear, condition_variable=:x,
                                 response_variable=est.variable, expert=est.expert)

Immutable record of an expert's elicited conditional quantile judgement for response
variable `Y` given a conditioning anchor level `X = condition_value`.

Used with [`fit_conditional_quantiles`](@ref) to construct a
[`ConditionalElicitationModel`](@ref) capturing nonlinear or heteroscedastic dependence
`P(Y | X = x)` without forcing a Gaussian or Iman–Conover copula.
"""
struct ConditionalQuantileJudgement
    condition_value::Float64
    judgement::QuantileJudgement
    condition_variable::Symbol
    response_variable::Symbol
    expert::Symbol

    function ConditionalQuantileJudgement(
            condition_value::Real,
            judgement::QuantileJudgement;
            condition_variable::Union{Symbol, AbstractString} = :x,
            response_variable::Union{Symbol, AbstractString} = judgement.variable,
            expert::Union{Symbol, AbstractString} = judgement.expert
        )
        cv = Float64(condition_value)
        isfinite(cv) ||
            throw(ArgumentError("condition_value must be finite, got $condition_value"))
        return new(cv, judgement, Symbol(condition_variable), Symbol(response_variable), Symbol(expert))
    end
end

function ConditionalQuantileJudgement(
        condition_value::Real,
        probs::AbstractVector{<:Real},
        values::AbstractVector{<:Real};
        lower::Real = -Inf,
        upper::Real = Inf,
        condition_variable::Union{Symbol, AbstractString} = :x,
        response_variable::Union{Symbol, AbstractString} = :y,
        expert::Union{Symbol, AbstractString} = :expert_1,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        confidence::Union{Nothing, Real} = nothing
    )
    qj = QuantileJudgement(
        probs, values; expert, lower, upper, weights, confidence,
        variable = response_variable
    )
    return ConditionalQuantileJudgement(
        condition_value, qj; condition_variable,
        response_variable, expert
    )
end

function ConditionalQuantileJudgement(
        condition_value::Real,
        est::IDEAEstimate;
        target::Real = 0.8,
        scale::Symbol = :linear,
        condition_variable::Union{Symbol, AbstractString} = :x,
        response_variable::Union{Symbol, AbstractString} = est.variable,
        expert::Union{Symbol, AbstractString} = est.expert
    )
    resc = idea_four_step_rescale(est; target, scale)
    qj = QuantileJudgement(resc)
    return ConditionalQuantileJudgement(
        condition_value, qj; condition_variable,
        response_variable, expert
    )
end

function ConditionalQuantileJudgement(
        condition_value::Real,
        est::RescaledIDEAEstimate;
        condition_variable::Union{Symbol, AbstractString} = :x,
        response_variable::Union{Symbol, AbstractString} = est.variable,
        expert::Union{Symbol, AbstractString} = est.expert
    )
    qj = QuantileJudgement(est)
    return ConditionalQuantileJudgement(
        condition_value, qj; condition_variable,
        response_variable, expert
    )
end

"""
    ConditionalElicitationModel

Immutable conditional distribution model `P(Y | X = x)` produced by
[`fit_conditional_quantiles`](@ref).

Fits parametric anchor distributions across ordered conditioning levels `cond_vals` and
interpolates the conditional quantile surface `Q(u | X = x)` using median-centered
positive-increment Fritsch–Carlson monotone PCHIP (`interpolation = :pchip`, default) or
piecewise-linear Wasserstein quantile interpolation (`interpolation = :linear`),
guaranteeing exact anchor recovery, zero quantile crossing at every `x`, and strict
adherence to support `bounds`.

Evaluate quantiles with [`conditional_quantile`](@ref) and draw conditional samples given
conditioning draws `x_draws` with [`sample_conditional`](@ref).
"""
struct ConditionalElicitationModel
    condition_variable::Symbol
    response_variable::Symbol
    expert::Symbol
    family::Symbol
    interpolation::Symbol
    extrapolation::Symbol
    bounds::Tuple{Float64, Float64}
    cond_vals::Vector{Float64}
    fits::Vector{FittedElicitation}
    distributions::Vector{Distributions.UnivariateDistribution}
    prob_grid::Vector{Float64}
    medians::Vector{Float64}
    median_slopes::Vector{Float64}
    lower_gaps::Matrix{Float64}
    lower_gap_slopes::Matrix{Float64}
    upper_gaps::Matrix{Float64}
    upper_gap_slopes::Matrix{Float64}
    lo_tail_gap::Vector{Float64}
    lo_tail_slopes::Vector{Float64}
    hi_tail_gap::Vector{Float64}
    hi_tail_slopes::Vector{Float64}
    q_edge_lo::Vector{Float64}
    q_edge_hi::Vector{Float64}
end

function _is_symmetric_three_point(probs::Vector{Float64})
    length(probs) == 3 || return false
    return isapprox(probs[2], 0.5; atol = 1.0e-9) &&
        isapprox(probs[1] + probs[3], 1.0; atol = 1.0e-9)
end

function _fit_anchor_judgement(
        j, family::Symbol, bounds::Union{Nothing, Tuple{Float64, Float64}},
        expert_sym::Symbol, var_sym::Symbol, pert_lambda::Float64
    )
    if j isa ConditionalQuantileJudgement
        return _fit_anchor_judgement(
            j.judgement, family, bounds, expert_sym, var_sym, pert_lambda
        )
    elseif j isa FittedElicitation
        if bounds !== nothing
            lo_b, hi_b = bounds
            d_min = Float64(Distributions.minimum(j.distribution))
            d_max = Float64(Distributions.maximum(j.distribution))
            if (isfinite(lo_b) && d_min < lo_b - 1.0e-12) ||
                    (isfinite(hi_b) && d_max > hi_b + 1.0e-12)
                throw(
                    QuantileOrderError(
                        :bounds, [lo_b, hi_b],
                        "pre-fitted anchor distribution support [$d_min, $d_max] exceeds bounds [$lo_b, $hi_b]"
                    )
                )
            end
        end
        return j
    elseif j isa Distributions.UnivariateDistribution
        lo_b = bounds === nothing ? Float64(Distributions.minimum(j)) : bounds[1]
        hi_b = bounds === nothing ? Float64(Distributions.maximum(j)) : bounds[2]
        if bounds !== nothing
            d_min = Float64(Distributions.minimum(j))
            d_max = Float64(Distributions.maximum(j))
            if (isfinite(lo_b) && d_min < lo_b - 1.0e-12) ||
                    (isfinite(hi_b) && d_max > hi_b + 1.0e-12)
                throw(
                    QuantileOrderError(
                        :bounds, [lo_b, hi_b],
                        "anchor distribution support [$d_min, $d_max] exceeds bounds [$lo_b, $hi_b]"
                    )
                )
            end
        end
        return FittedElicitation(
            expert_sym, var_sym, :custom, j, 0.0, lo_b, hi_b,
            (; mean = Float64(Statistics.mean(j)), var = Float64(Statistics.var(j))),
            Dict{Symbol, Float64}(:custom => 0.0), nothing
        )
    elseif j isa IDEAEstimate
        lo_b = bounds === nothing ? j.lower : bounds[1]
        hi_b = bounds === nothing ? j.upper : bounds[2]
        if family === :pert
            return fit_pert_quantiles(
                j.low, j.best, j.high; confidence = j.confidence,
                lambda = pert_lambda, center = :mode, lower = lo_b, upper = hi_b,
                expert = expert_sym, variable = var_sym
            )
        end
        resc = idea_four_step_rescale(
            IDEAEstimate(
                j.low, j.high, j.best, j.confidence; expert = expert_sym,
                round = j.round, lower = lo_b, upper = hi_b, variable = var_sym
            );
            target = j.confidence
        )
        return _fit_anchor_judgement(
            QuantileJudgement(resc), family, bounds, expert_sym, var_sym, pert_lambda
        )
    elseif j isa RescaledIDEAEstimate
        lo_b = bounds === nothing ? j.lower : bounds[1]
        hi_b = bounds === nothing ? j.upper : bounds[2]
        if family === :pert
            return fit_pert_quantiles(
                j.low, j.best, j.high; confidence = j.target_confidence,
                lambda = pert_lambda, center = :mode, lower = lo_b, upper = hi_b,
                expert = expert_sym, variable = var_sym
            )
        end
        return _fit_anchor_judgement(
            QuantileJudgement(j), family, bounds, expert_sym, var_sym, pert_lambda
        )
    elseif j isa RouletteJudgement
        if bounds !== nothing
            rj = RouletteJudgement(
                j.bin_edges, j.chips; expert = expert_sym, lower = bounds[1],
                upper = bounds[2], variable = var_sym
            )
            return fit_elicited_distribution(rj; family, pert_lambda)
        end
        return fit_elicited_distribution(j; family, pert_lambda)
    elseif j isa QuantileJudgement
        eff_lo = bounds === nothing ? j.lower : bounds[1]
        eff_hi = bounds === nothing ? j.upper : bounds[2]
        qj = QuantileJudgement(
            j.probs, j.values; expert = expert_sym, lower = eff_lo, upper = eff_hi,
            weights = j.weights, confidence = j.confidence, variable = var_sym
        )
        if family === :pert && _is_symmetric_three_point(qj.probs)
            conf = qj.probs[3] - qj.probs[1]
            return fit_pert_quantiles(
                qj.values[1], qj.values[2], qj.values[3];
                confidence = conf, lambda = pert_lambda, center = :median,
                lower = eff_lo, upper = eff_hi, expert = expert_sym, variable = var_sym
            )
        end
        return fit_elicited_distribution(qj; family, pert_lambda)
    else
        throw(ArgumentError("unsupported conditional judgement type $(typeof(j))"))
    end
end

"""
    fit_conditional_quantiles(cond_vals, judgements; family=:pert, bounds=nothing,
                              interpolation=:pchip, extrapolation=:clamp,
                              pert_lambda=4.0, condition_variable=:x,
                              response_variable=nothing,
                              expert=nothing) -> ConditionalElicitationModel
    fit_conditional_quantiles(judgements::AbstractVector{ConditionalQuantileJudgement};
                              family=:pert, bounds=nothing, interpolation=:pchip,
                              extrapolation=:clamp, pert_lambda=4.0) -> ConditionalElicitationModel

Fit a monotone-interpolated conditional distribution model `P(Y | X = x)` across anchor
conditioning levels `cond_vals` (e.g. low, medium, high driver values).

- Fits each anchor's judgement (`QuantileJudgement`, `ConditionalQuantileJudgement`,
  `IDEAEstimate`, `RescaledIDEAEstimate`, `RouletteJudgement`, `FittedElicitation`, or
  `UnivariateDistribution`) using `family` (default `:pert`, also supporting `:metalog`,
  `:normal`, `:lognormal`, `:gamma`, `:beta`, `:splitnormal`, `:kumaraswamy`,
  `:trapezoidal`, `:logitnormal`, `:empirical`, `:auto`).
- Interpolates across conditioning levels via median-centered positive-increment
  Fritsch–Carlson monotone cubic Hermite splines (`interpolation = :pchip`, default) or
  piecewise-linear Wasserstein quantile interpolation (`interpolation = :linear`),
  guaranteeing zero quantile crossing at every `x` and strict adherence to `bounds`.
"""
function fit_conditional_quantiles(
        cond_vals::AbstractVector{<:Real},
        judgements::AbstractVector;
        family::Symbol = :pert,
        bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
        interpolation::Symbol = :pchip,
        extrapolation::Symbol = :clamp,
        pert_lambda::Real = 4.0,
        condition_variable::Union{Symbol, AbstractString} = :x,
        response_variable::Union{Nothing, Symbol, AbstractString} = nothing,
        expert::Union{Nothing, Symbol, AbstractString} = nothing
    )
    K = length(cond_vals)
    K >= 2 ||
        throw(ArgumentError("fit_conditional_quantiles requires at least 2 anchor conditioning levels, got $K"))
    length(judgements) == K ||
        throw(ArgumentError("cond_vals length ($K) must equal judgements length ($(length(judgements)))"))
    interpolation in (:pchip, :linear) ||
        throw(ArgumentError("interpolation must be :pchip or :linear, got :$interpolation"))
    extrapolation === :clamp ||
        throw(ArgumentError("extrapolation must be :clamp, got :$extrapolation"))
    lam = Float64(pert_lambda)
    (isfinite(lam) && lam > 0.0) ||
        throw(ArgumentError("pert_lambda must be finite and > 0, got $pert_lambda"))

    cv_raw = Float64[Float64(x) for x in cond_vals]
    all(isfinite, cv_raw) ||
        throw(ArgumentError("cond_vals must all be finite, got $cv_raw"))
    ord = sortperm(cv_raw)
    xs = cv_raw[ord]
    for k in 2:K
        xs[k] > xs[k - 1] ||
            throw(ArgumentError("cond_vals must be strictly distinct, found duplicate $(xs[k])"))
    end

    bounds_f = if bounds === nothing
        nothing
    else
        lo = Float64(bounds[1])
        hi = Float64(bounds[2])
        (!isnan(lo) && !isnan(hi) && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [lo, hi],
                "bounds must satisfy lower < upper, got [$lo, $hi]"
            )
        )
        (lo, hi)
    end

    j0 = judgements[ord[1]]
    exp_sym = if expert !== nothing
        Symbol(expert)
    elseif j0 isa Union{
            ConditionalQuantileJudgement, QuantileJudgement, RouletteJudgement,
            IDEAEstimate, RescaledIDEAEstimate, FittedElicitation,
        }
        j0.expert
    else
        :expert_1
    end
    var_sym = if response_variable !== nothing
        Symbol(response_variable)
    elseif j0 isa ConditionalQuantileJudgement
        j0.response_variable
    elseif j0 isa Union{
            QuantileJudgement, RouletteJudgement, IDEAEstimate,
            RescaledIDEAEstimate, FittedElicitation,
        }
        j0.variable
    else
        :y
    end
    cond_sym = if j0 isa ConditionalQuantileJudgement && condition_variable === :x
        j0.condition_variable
    else
        Symbol(condition_variable)
    end

    fits = Vector{FittedElicitation}(undef, K)
    dists = Vector{Distributions.UnivariateDistribution}(undef, K)
    for k in 1:K
        f_k = _fit_anchor_judgement(
            judgements[ord[k]], family, bounds_f, exp_sym, var_sym, lam
        )
        fits[k] = f_k
        dists[k] = f_k.distribution
    end

    eff_lo = bounds_f === nothing ? minimum(f.lower for f in fits) : bounds_f[1]
    eff_hi = bounds_f === nothing ? maximum(f.upper for f in fits) : bounds_f[2]
    if bounds_f === nothing
        all_lo = Float64[Float64(Distributions.minimum(d)) for d in dists]
        all_hi = Float64[Float64(Distributions.maximum(d)) for d in dists]
        if !isfinite(eff_lo) && all(isfinite, all_lo)
            eff_lo = minimum(all_lo)
        end
        if !isfinite(eff_hi) && all(isfinite, all_hi)
            eff_hi = maximum(all_hi)
        end
    end

    p_grid = copy(_COND_PROB_GRID)
    M = length(p_grid)
    mid_idx = _COND_MEDIAN_IDX
    n_lo = mid_idx - 1
    n_hi = M - mid_idx

    q_mat = Matrix{Float64}(undef, K, M)
    for k in 1:K
        dk = dists[k]
        for j in 1:M
            q_mat[k, j] = Float64(Distributions.quantile(dk, p_grid[j]))
        end
    end

    medians = Float64[q_mat[k, mid_idx] for k in 1:K]
    median_slopes = _pchip_slopes(xs, medians)

    lower_gaps = Matrix{Float64}(undef, K, n_lo)
    lower_gap_slopes = Matrix{Float64}(undef, K, n_lo)
    for j in 1:n_lo
        col = Float64[max(0.0, q_mat[k, j + 1] - q_mat[k, j]) for k in 1:K]
        sl = _pchip_slopes(xs, col)
        for k in 1:K
            lower_gaps[k, j] = col[k]
            lower_gap_slopes[k, j] = sl[k]
        end
    end

    upper_gaps = Matrix{Float64}(undef, K, n_hi)
    upper_gap_slopes = Matrix{Float64}(undef, K, n_hi)
    for j in 1:n_hi
        col = Float64[
            max(0.0, q_mat[k, mid_idx + j] - q_mat[k, mid_idx + j - 1])
                for k in 1:K
        ]
        sl = _pchip_slopes(xs, col)
        for k in 1:K
            upper_gaps[k, j] = col[k]
            upper_gap_slopes[k, j] = sl[k]
        end
    end

    lo_tail_gap = isfinite(eff_lo) ?
        Float64[max(0.0, q_mat[k, 1] - eff_lo) for k in 1:K] : zeros(Float64, K)
    lo_tail_slopes = isfinite(eff_lo) ? _pchip_slopes(xs, lo_tail_gap) : zeros(Float64, K)

    hi_tail_gap = isfinite(eff_hi) ?
        Float64[max(0.0, eff_hi - q_mat[k, M]) for k in 1:K] : zeros(Float64, K)
    hi_tail_slopes = isfinite(eff_hi) ? _pchip_slopes(xs, hi_tail_gap) : zeros(Float64, K)

    q_edge_lo = Float64[q_mat[k, 1] for k in 1:K]
    q_edge_hi = Float64[q_mat[k, M] for k in 1:K]

    return ConditionalElicitationModel(
        cond_sym, var_sym, exp_sym, family, interpolation, extrapolation,
        (eff_lo, eff_hi), xs, fits, dists, p_grid, medians, median_slopes,
        lower_gaps, lower_gap_slopes, upper_gaps, upper_gap_slopes,
        lo_tail_gap, lo_tail_slopes, hi_tail_gap, hi_tail_slopes,
        q_edge_lo, q_edge_hi
    )
end

function fit_conditional_quantiles(
        judgements::AbstractVector{ConditionalQuantileJudgement};
        family::Symbol = :pert,
        bounds::Union{Nothing, Tuple{Real, Real}} = nothing,
        interpolation::Symbol = :pchip,
        extrapolation::Symbol = :clamp,
        pert_lambda::Real = 4.0
    )
    isempty(judgements) &&
        throw(ArgumentError("judgements must contain at least 2 ConditionalQuantileJudgements"))
    cond_vals = Float64[j.condition_value for j in judgements]
    return fit_conditional_quantiles(
        cond_vals, judgements; family, bounds, interpolation,
        extrapolation, pert_lambda,
        condition_variable = judgements[1].condition_variable,
        response_variable = judgements[1].response_variable,
        expert = judgements[1].expert
    )
end

function _eval_conditional_quantile(model::ConditionalElicitationModel, x::Float64, u::Float64)
    xs = model.cond_vals
    K = length(xs)
    if x <= xs[1]
        return Float64(Distributions.quantile(model.distributions[1], u))
    elseif x >= xs[K]
        return Float64(Distributions.quantile(model.distributions[K], u))
    end

    k = _find_anchor_segment(xs, x)
    x0 = xs[k]
    x1 = xs[k + 1]
    if x == x0
        return Float64(Distributions.quantile(model.distributions[k], u))
    elseif x == x1
        return Float64(Distributions.quantile(model.distributions[k + 1], u))
    end

    t = (x - x0) / (x1 - x0)
    if model.interpolation === :linear
        q0 = Float64(Distributions.quantile(model.distributions[k], u))
        q1 = Float64(Distributions.quantile(model.distributions[k + 1], u))
        return (1.0 - t) * q0 + t * q1
    end

    # Median-centered positive-increment Fritsch-Carlson PCHIP
    m_x = _pchip_eval_seg(
        x0, x1, model.medians[k], model.medians[k + 1],
        model.median_slopes[k], model.median_slopes[k + 1], x
    )
    u == 0.5 && return m_x

    p_grid = model.prob_grid
    M = length(p_grid)
    mid_idx = _COND_MEDIAN_IDX
    lo_b, hi_b = model.bounds

    if u > 0.5
        n_hi = M - mid_idx
        gaps = Vector{Float64}(undef, n_hi)
        gap_sum = 0.0
        @inbounds for j in 1:n_hi
            g = max(
                0.0,
                _pchip_eval_seg(
                    x0, x1, model.upper_gaps[k, j], model.upper_gaps[k + 1, j],
                    model.upper_gap_slopes[k, j], model.upper_gap_slopes[k + 1, j], x
                )
            )
            gaps[j] = g
            gap_sum += g
        end
        scale_hi = 1.0
        if isfinite(hi_b)
            g_tail = max(
                0.0,
                _pchip_eval_seg(
                    x0, x1, model.hi_tail_gap[k], model.hi_tail_gap[k + 1],
                    model.hi_tail_slopes[k], model.hi_tail_slopes[k + 1], x
                )
            )
            denom = gap_sum + g_tail
            scale_hi = denom > 0.0 ? max(0.0, hi_b - m_x) / denom : 0.0
        end

        if u >= p_grid[M]
            q_top = m_x + scale_hi * gap_sum
            u == p_grid[M] && return q_top
            tail0 = max(
                0.0,
                Float64(Distributions.quantile(model.distributions[k], u)) -
                    model.q_edge_hi[k]
            )
            tail1 = max(
                0.0,
                Float64(Distributions.quantile(model.distributions[k + 1], u)) -
                    model.q_edge_hi[k + 1]
            )
            val = q_top + scale_hi * ((1.0 - t) * tail0 + t * tail1)
            return isfinite(hi_b) ? min(val, hi_b) : val
        end

        acc = m_x
        @inbounds for j in 1:n_hi
            p_prev = p_grid[mid_idx + j - 1]
            p_next = p_grid[mid_idx + j]
            step = scale_hi * gaps[j]
            if u <= p_next
                w = (u - p_prev) / (p_next - p_prev)
                return acc + w * step
            end
            acc += step
        end
        return acc
    else
        n_lo = mid_idx - 1
        gaps = Vector{Float64}(undef, n_lo)
        gap_sum = 0.0
        @inbounds for j in 1:n_lo
            g = max(
                0.0,
                _pchip_eval_seg(
                    x0, x1, model.lower_gaps[k, j], model.lower_gaps[k + 1, j],
                    model.lower_gap_slopes[k, j], model.lower_gap_slopes[k + 1, j], x
                )
            )
            gaps[j] = g
            gap_sum += g
        end
        scale_lo = 1.0
        if isfinite(lo_b)
            g_tail = max(
                0.0,
                _pchip_eval_seg(
                    x0, x1, model.lo_tail_gap[k], model.lo_tail_gap[k + 1],
                    model.lo_tail_slopes[k], model.lo_tail_slopes[k + 1], x
                )
            )
            denom = gap_sum + g_tail
            scale_lo = denom > 0.0 ? max(0.0, m_x - lo_b) / denom : 0.0
        end

        if u <= p_grid[1]
            q_bot = m_x - scale_lo * gap_sum
            u == p_grid[1] && return q_bot
            tail0 = max(
                0.0,
                model.q_edge_lo[k] -
                    Float64(Distributions.quantile(model.distributions[k], u))
            )
            tail1 = max(
                0.0,
                model.q_edge_lo[k + 1] -
                    Float64(Distributions.quantile(model.distributions[k + 1], u))
            )
            val = q_bot - scale_lo * ((1.0 - t) * tail0 + t * tail1)
            return isfinite(lo_b) ? max(val, lo_b) : val
        end

        acc = m_x
        @inbounds for j in n_lo:-1:1
            p_next = p_grid[j + 1]
            p_prev = p_grid[j]
            step = scale_lo * gaps[j]
            if u >= p_prev
                w = (p_next - u) / (p_next - p_prev)
                return acc - w * step
            end
            acc -= step
        end
        return acc
    end
end

"""
    conditional_quantile(model::ConditionalElicitationModel, x::Real, p::Real) -> Float64

Evaluate the interpolated conditional quantile `Q(p | X = x)` of `model` at conditioning
value `x` and cumulative probability `p ∈ [0, 1]`.

Recovers the fitted anchor distributions exactly when `x` equals any anchor in
`model.cond_vals`, is strictly non-decreasing in `p` for every `x`, and respects
`model.bounds`.
"""
function conditional_quantile(model::ConditionalElicitationModel, x::Real, p::Real)
    xf = Float64(x)
    pf = Float64(p)
    isfinite(xf) || throw(ArgumentError("conditioning value x must be finite, got $x"))
    (isfinite(pf) && 0.0 <= pf <= 1.0) ||
        throw(DomainError(p, "quantile probability p must lie in [0, 1]"))
    return _eval_conditional_quantile(model, xf, pf)
end

"""
    sample_conditional(model::ConditionalElicitationModel, x_draws::AbstractVector{<:Real};
                       rng=Xoshiro(1)) -> Vector{Float64}
    sample_conditional(model::ConditionalElicitationModel, x_node::MCNode;
                       rng=Xoshiro(1)) -> MCNode{Float64}

Draw conditional samples `y_i ~ P(Y | X = x_i)` from `model` for every conditioning value in
`x_draws` (or every cell of an [`MCNode`](@ref), preserving `mc_type` and dimensions) via
exact inverse-CDF sampling using deterministic `rng`.
"""
function sample_conditional(
        model::ConditionalElicitationModel,
        x_draws::AbstractVector{<:Real};
        rng::AbstractRNG = Xoshiro(1)
    )
    n = length(x_draws)
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        xi = Float64(x_draws[i])
        isfinite(xi) ||
            throw(ArgumentError("conditioning draw at index $i must be finite, got $(x_draws[i])"))
        u = clamp(rand(rng), 1.0e-12, 1.0 - 1.0e-12)
        out[i] = _eval_conditional_quantile(model, xi, u)
    end
    return out
end

function sample_conditional(
        model::ConditionalElicitationModel,
        x_node::MCNode;
        rng::AbstractRNG = Xoshiro(1)
    )
    nsv, nsu, nv = size(x_node.data)
    out = Array{Float64, 3}(undef, nsv, nsu, nv)
    @inbounds for k in 1:nv, j in 1:nsu, i in 1:nsv
        xi = Float64(x_node.data[i, j, k])
        isfinite(xi) ||
            throw(ArgumentError("conditioning MCNode cell ($i, $j, $k) must be finite, got $xi"))
        u = clamp(rand(rng), 1.0e-12, 1.0 - 1.0e-12)
        out[i, j, k] = _eval_conditional_quantile(model, xi, u)
    end
    return MCNode{Float64}(out, x_node.type)
end
