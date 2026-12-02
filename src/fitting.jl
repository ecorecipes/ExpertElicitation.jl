# Individual distribution fitting (SHELF quantile & roulette protocols, Modified Beta-PERT)
# and the IDEA four-step structured elicitation protocol (Hemming et al. 2018).

# ==============================================================================
# 1. Quantile & Roulette Judgement Types
# ==============================================================================

"""
    QuantileJudgement(probs, values; expert=:expert_1, lower=-Inf, upper=Inf,
                      weights=nothing, confidence=nothing, variable=:parameter)

Immutable record of an expert's elicited cumulative probabilities `probs` and corresponding
quantile values `values` over optional support `[lower, upper]`.

- `probs` must be strictly increasing inside `(0, 1)`.
- `values` must be finite, strictly increasing, and satisfy `lower < values[1]` and
  `values[end] < upper` (otherwise [`QuantileOrderError`](@ref) is thrown).
- `weights` gives positive least-squares weights per quantile (default equal weights `1.0`).
- `confidence` optionally records an IDEA stated confidence level in `(0, 1)`.
"""
struct QuantileJudgement
    expert::Symbol
    variable::Symbol
    probs::Vector{Float64}
    values::Vector{Float64}
    lower::Float64
    upper::Float64
    weights::Vector{Float64}
    confidence::Union{Nothing, Float64}

    function QuantileJudgement(
            probs::AbstractVector{<:Real},
            values::AbstractVector{<:Real};
            expert::Union{Symbol, AbstractString} = :expert_1,
            lower::Real = -Inf,
            upper::Real = Inf,
            weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
            confidence::Union{Nothing, Real} = nothing,
            variable::Union{Symbol, AbstractString} = :parameter
        )
        p = Float64[Float64(x) for x in probs]
        v = Float64[Float64(x) for x in values]
        lo = Float64(lower)
        hi = Float64(upper)
        length(p) == length(v) ||
            throw(ArgumentError("probs length ($(length(p))) must equal values length ($(length(v)))"))
        length(p) >= 2 ||
            throw(ArgumentError("at least 2 quantile points are required, got $(length(p))"))
        (!isnan(lo) && !isnan(hi) && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [lo, hi],
                "support bounds must satisfy lower < upper, got [$lo, $hi]"
            )
        )
        for i in eachindex(p)
            (isfinite(p[i]) && 0.0 < p[i] < 1.0) ||
                throw(
                QuantileOrderError(
                    :probs, p,
                    "quantile probabilities must lie strictly in (0, 1), got $(p[i]) at index $i"
                )
            )
            isfinite(v[i]) ||
                throw(
                QuantileOrderError(
                    :values, v,
                    "quantile values must be finite, got $(v[i]) at index $i"
                )
            )
            if i > 1
                p[i] > p[i - 1] ||
                    throw(
                    QuantileOrderError(
                        :probs, p,
                        "quantile probabilities must be strictly increasing, got $(p[i - 1]) >= $(p[i])"
                    )
                )
                v[i] > v[i - 1] ||
                    throw(
                    QuantileOrderError(
                        :values, v,
                        "quantile values must be strictly increasing, got $(v[i - 1]) >= $(v[i])"
                    )
                )
            end
        end
        v[1] > lo ||
            throw(
            QuantileOrderError(
                :values, v,
                "smallest quantile $(v[1]) must exceed lower bound $lo"
            )
        )
        v[end] < hi ||
            throw(
            QuantileOrderError(
                :values, v,
                "largest quantile $(v[end]) must be less than upper bound $hi"
            )
        )
        w = if weights === nothing
            ones(Float64, length(p))
        else
            length(weights) == length(p) ||
                throw(ArgumentError("weights length ($(length(weights))) must equal probs length ($(length(p)))"))
            wv = Float64[Float64(x) for x in weights]
            all(x -> isfinite(x) && x > 0.0, wv) ||
                throw(ArgumentError("weights must be finite and strictly positive"))
            wv
        end
        conf = if confidence === nothing
            nothing
        else
            cf = Float64(confidence)
            (isfinite(cf) && 0.0 < cf < 1.0) ||
                throw(ArgumentError("confidence must lie in (0, 1), got $confidence"))
            cf
        end
        return new(Symbol(expert), Symbol(variable), p, v, lo, hi, w, conf)
    end
end

"""
    RouletteJudgement(bin_edges, chips; expert=:expert_1, lower=nothing, upper=nothing,
                      variable=:parameter)

Immutable record of a SHELF roulette (chips-and-bins) histogram elicitation.

- `bin_edges` has length `B + 1`, finite and strictly increasing.
- `chips` has length `B`, finite and nonnegative, with at least two bins receiving positive
  chip allocations (so cumulative probabilities identify both location and spread).
- `lower` and `upper` default to `bin_edges[1]` and `bin_edges[end]` respectively.
"""
struct RouletteJudgement
    expert::Symbol
    variable::Symbol
    bin_edges::Vector{Float64}
    chips::Vector{Float64}
    lower::Float64
    upper::Float64

    function RouletteJudgement(
            bin_edges::AbstractVector{<:Real},
            chips::AbstractVector{<:Real};
            expert::Union{Symbol, AbstractString} = :expert_1,
            lower::Union{Nothing, Real} = nothing,
            upper::Union{Nothing, Real} = nothing,
            variable::Union{Symbol, AbstractString} = :parameter
        )
        edges = Float64[Float64(x) for x in bin_edges]
        c = Float64[Float64(x) for x in chips]
        length(edges) == length(c) + 1 ||
            throw(ArgumentError("bin_edges length ($(length(edges))) must equal chips length + 1 ($(length(c) + 1))"))
        length(c) >= 2 ||
            throw(ArgumentError("roulette elicitation requires at least 2 bins"))
        for i in eachindex(edges)
            isfinite(edges[i]) ||
                throw(
                QuantileOrderError(
                    :bin_edges, edges,
                    "bin_edges must be finite, got $(edges[i])"
                )
            )
            if i > 1
                edges[i] > edges[i - 1] ||
                    throw(
                    QuantileOrderError(
                        :bin_edges, edges,
                        "bin_edges must be strictly increasing, got $(edges[i - 1]) >= $(edges[i])"
                    )
                )
            end
        end
        all(x -> isfinite(x) && x >= 0.0, c) ||
            throw(ArgumentError("chips must be finite and nonnegative"))
        total = sum(c)
        total > 0.0 || throw(ArgumentError("total chips must be strictly positive"))
        count(>(0.0), c) >= 2 ||
            throw(ArgumentError("at least 2 bins must receive positive chip counts"))
        lo = lower === nothing ? edges[1] : Float64(lower)
        hi = upper === nothing ? edges[end] : Float64(upper)
        (!isnan(lo) && !isnan(hi) && lo <= edges[1] && hi >= edges[end] && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [lo, hi],
                "support bounds [$lo, $hi] must contain bin_edges [$(edges[1]), $(edges[end])]"
            )
        )
        return new(Symbol(expert), Symbol(variable), edges, c, lo, hi)
    end
end

"""
    roulette_to_quantiles(rj::RouletteJudgement) -> QuantileJudgement

Convert a [`RouletteJudgement`](@ref) into the equivalent interior cumulative-probability
[`QuantileJudgement`](@ref), matching `SHELF::fitdist` bin cumulative probabilities.

When consecutive empty bins produce repeated cumulative probabilities, the rightmost edge
with each distinct interior probability in `(0, 1)` is retained for the strictly increasing
`QuantileJudgement`; fitting directly on `RouletteJudgement` uses all interior edges with
cumulative probability strictly in `(0, 1)`.
"""
function roulette_to_quantiles(rj::RouletteJudgement)
    cum = cumsum(rj.chips) ./ sum(rj.chips)
    vals = Float64[]
    probs = Float64[]
    for i in 1:(length(cum) - 1)
        p = cum[i]
        if 0.0 < p < 1.0
            if isempty(probs) || p > probs[end]
                push!(probs, p)
                push!(vals, rj.bin_edges[i + 1])
            else
                # Interior empty bin: retain midpoint edge for the strictly increasing view
                vals[end] = 0.5 * (vals[end] + rj.bin_edges[i + 1])
            end
        end
    end
    return QuantileJudgement(
        probs, vals; expert = rj.expert, lower = rj.lower, upper = rj.upper,
        variable = rj.variable
    )
end

function _roulette_cdf_points(rj::RouletteJudgement)
    cum = cumsum(rj.chips) ./ sum(rj.chips)
    vals = Float64[]
    probs = Float64[]
    for i in eachindex(cum)
        p = cum[i]
        if 0.0 < p < 1.0
            push!(probs, p)
            push!(vals, rj.bin_edges[i + 1])
        end
    end
    return probs, vals
end

# ==============================================================================
# 2. Fitted Elicitation Result & Parametric Fitting (SHELF::fitdist)
# ==============================================================================

"""
    FittedElicitation

Immutable result of fitting a parametric probability distribution to an expert's elicited
quantiles or roulette histogram via [`fit_elicited_distribution`](@ref) or
[`fit_beta_pert`](@ref).

Fields:
- `expert::Symbol`: expert identifier.
- `variable::Symbol`: elicited quantity name.
- `family::Symbol`: fitted family (`:normal`, `:lognormal`, `:gamma`, `:beta`, `:t`,
  `:pert`, `:triangular`, `:metalog`, `:kumaraswamy`, `:trapezoidal`, `:logitnormal`,
  `:splitnormal`, `:empirical`).
- `distribution::UnivariateDistribution`: fitted `Distributions.jl` distribution.
- `ssq::Float64`: weighted sum of squared CDF discrepancies `∑ w_k (F(v_k) - p_k)^2`.
- `lower::Float64`, `upper::Float64`: support bounds used during fitting.
- `params::NamedTuple`: interpretable family parameters matching SHELF conventions.
- `all_ssq::Dict{Symbol,Float64}`: SSQ across all evaluated candidate families.
- `judgement::Union{Nothing,QuantileJudgement,RouletteJudgement}`: source judgement.
"""
struct FittedElicitation{D <: Distributions.UnivariateDistribution, P <: NamedTuple}
    expert::Symbol
    variable::Symbol
    family::Symbol
    distribution::D
    ssq::Float64
    lower::Float64
    upper::Float64
    params::P
    all_ssq::Dict{Symbol, Float64}
    judgement::Union{Nothing, QuantileJudgement, RouletteJudgement}
end

const _VALID_FIT_FAMILIES = (
    :auto, :normal, :lognormal, :gamma, :beta, :t, :pert,
    :triangular, :metalog, :kumaraswamy, :trapezoidal,
    :logitnormal, :splitnormal, :empirical,
)

function _initial_loc_scale(probs::Vector{Float64}, vals::Vector{Float64})
    # Estimate median by linear interpolation on (probs, vals)
    n = length(probs)
    med = if probs[1] >= 0.5
        vals[1]
    elseif probs[end] <= 0.5
        vals[end]
    else
        k = findfirst(>=(0.5), probs)
        if k === nothing
            vals[end]
        elseif k <= 1
            vals[1]
        else
            t = (0.5 - probs[k - 1]) / (probs[k] - probs[k - 1])
            vals[k - 1] + t * (vals[k] - vals[k - 1])
        end
    end
    # Estimate spread using Gaussian quantile regression slope
    z = [Distributions.quantile(Normal(), p) for p in probs]
    z_mean = mean(z)
    v_mean = mean(vals)
    num = sum((z[i] - z_mean) * (vals[i] - v_mean) for i in 1:n)
    den = sum((z[i] - z_mean)^2 for i in 1:n)
    sd = den > 0.0 && num > 0.0 ? num / den : max(1.0e-3, (vals[end] - vals[1]) / 2.0)
    return med, max(sd, 1.0e-6 * max(1.0, abs(med)))
end

function _optimise_2d(obj, starts::Vector{Vector{Float64}})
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
    return best_x, best_f
end

function _cdf_ssq(
        d::Distributions.UnivariateDistribution, probs::Vector{Float64},
        vals::Vector{Float64}, w::Vector{Float64}
    )
    acc = 0.0
    @inbounds for i in eachindex(probs)
        diff = Distributions.cdf(d, vals[i]) - probs[i]
        acc += w[i] * diff * diff
    end
    return acc
end

function _fit_normal(probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64})
    m0, s0 = _initial_loc_scale(probs, vals)
    obj = let probs = probs, vals = vals, w = w
        theta -> begin
            mu = theta[1]
            sigma = exp(theta[2])
            (isfinite(mu) && isfinite(sigma) && sigma > 0.0) || return 1.0e12
            return _cdf_ssq(Normal(mu, sigma), probs, vals, w)
        end
    end
    starts = [
        Float64[m0, log(s0)], Float64[mean(vals), log(max(s0 * 0.7, 1.0e-6))],
        Float64[m0, log(max(s0 * 1.4, 1.0e-6))],
    ]
    best, ssq = _optimise_2d(obj, starts)
    mu_hat, sigma_hat = best[1], exp(best[2])
    d_hat = Normal(mu_hat, sigma_hat)
    return d_hat, ssq, (; mean = mu_hat, sd = sigma_hat)
end

function _fit_student_t(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        tdf::Float64
    )
    m0, s0 = _initial_loc_scale(probs, vals)
    obj = let probs = probs, vals = vals, w = w, df = tdf
        theta -> begin
            mu = theta[1]
            sc = exp(theta[2])
            (isfinite(mu) && isfinite(sc) && sc > 0.0) || return 1.0e12
            return _cdf_ssq(mu + sc * TDist(df), probs, vals, w)
        end
    end
    starts = [
        Float64[m0, log(max(s0 * 0.85, 1.0e-6))], Float64[m0, log(s0)],
        Float64[mean(vals), log(max(s0 * 0.6, 1.0e-6))],
    ]
    best, ssq = _optimise_2d(obj, starts)
    mu_hat, sc_hat = best[1], exp(best[2])
    d_hat = mu_hat + sc_hat * TDist(tdf)
    return d_hat, ssq, (; location = mu_hat, scale = sc_hat, df = tdf)
end

function _fit_lognormal(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        shift::Float64
    )
    shifted = vals .- shift
    all(>(0.0), shifted) ||
        throw(
        ElicitationFitError(
            :lognormal,
            "all quantile values must exceed lower shift $shift for :lognormal"
        )
    )
    lv = log.(shifted)
    ml0, sl0 = _initial_loc_scale(probs, lv)
    obj = let probs = probs, shifted = shifted, w = w
        theta -> begin
            ml = theta[1]
            sl = exp(theta[2])
            (isfinite(ml) && isfinite(sl) && sl > 0.0) || return 1.0e12
            return _cdf_ssq(LogNormal(ml, sl), probs, shifted, w)
        end
    end
    starts = [
        Float64[ml0, log(sl0)], Float64[mean(lv), log(max(sl0 * 0.8, 1.0e-6))],
        Float64[ml0, log(max(sl0 * 1.3, 1.0e-6))],
    ]
    best, ssq = _optimise_2d(obj, starts)
    ml_hat, sl_hat = best[1], exp(best[2])
    base = LogNormal(ml_hat, sl_hat)
    d_hat = shift == 0.0 ? base : shift + base
    return d_hat, ssq, (; meanlog = ml_hat, sdlog = sl_hat, shift = shift)
end

function _fit_gamma(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        shift::Float64
    )
    shifted = vals .- shift
    all(>(0.0), shifted) ||
        throw(
        ElicitationFitError(
            :gamma,
            "all quantile values must exceed lower shift $shift for :gamma"
        )
    )
    m0, s0 = _initial_loc_scale(probs, shifted)
    m_pos = max(m0, shifted[1])
    shape0 = clamp((m_pos / max(s0, 1.0e-6))^2, 0.25, 200.0)
    rate0 = shape0 / m_pos
    obj = let probs = probs, shifted = shifted, w = w
        theta -> begin
            sh = exp(theta[1])
            rt = exp(theta[2])
            (isfinite(sh) && isfinite(rt) && 1.0e-8 < sh < 1.0e6 && 1.0e-10 < rt < 1.0e8) ||
                return 1.0e12
            return _cdf_ssq(Gamma(sh, 1.0 / rt), probs, shifted, w)
        end
    end
    starts = [
        Float64[log(shape0), log(rate0)],
        Float64[log(max(shape0 * 0.5, 0.2)), log(max(rate0 * 0.5, 1.0e-6))],
        Float64[log(1.0), log(1.0 / m_pos)],
        Float64[log(min(shape0 * 2.0, 500.0)), log(min(rate0 * 2.0, 1.0e6))],
    ]
    best, ssq = _optimise_2d(obj, starts)
    sh_hat, rt_hat = exp(best[1]), exp(best[2])
    base = Gamma(sh_hat, 1.0 / rt_hat)
    d_hat = shift == 0.0 ? base : shift + base
    return d_hat, ssq, (; shape = sh_hat, rate = rt_hat, scale = 1.0 / rt_hat, shift = shift)
end

function _fit_beta(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :beta,
            ":beta requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    span = upper - lower
    u = (vals .- lower) ./ span
    all(x -> 0.0 < x < 1.0, u) ||
        throw(
        ElicitationFitError(
            :beta,
            "all quantile values must lie strictly inside ($lower, $upper)"
        )
    )
    m0, s0 = _initial_loc_scale(probs, u)
    mu = clamp(m0, 0.05, 0.95)
    v = min(s0^2, 0.75 * mu * (1.0 - mu))
    conc = clamp(mu * (1.0 - mu) / max(v, 1.0e-6) - 1.0, 0.5, 200.0)
    a0 = max(0.2, conc * mu)
    b0 = max(0.2, conc * (1.0 - mu))
    obj = let probs = probs, u = u, w = w
        theta -> begin
            a = exp(theta[1])
            b = exp(theta[2])
            (isfinite(a) && isfinite(b) && 1.0e-4 < a < 1.0e5 && 1.0e-4 < b < 1.0e5) || return 1.0e12
            return _cdf_ssq(Beta(a, b), probs, u, w)
        end
    end
    starts = [
        Float64[log(a0), log(b0)], Float64[log(1.5), log(1.5)],
        Float64[log(max(a0 * 0.5, 0.2)), log(max(b0 * 0.5, 0.2))],
        Float64[log(min(a0 * 2.0, 500.0)), log(min(b0 * 2.0, 500.0))],
    ]
    best, ssq = _optimise_2d(obj, starts)
    a_hat, b_hat = exp(best[1]), exp(best[2])
    d_hat = (lower == 0.0 && upper == 1.0) ? Beta(a_hat, b_hat) :
        lower + span * Beta(a_hat, b_hat)
    return d_hat, ssq, (; shape1 = a_hat, shape2 = b_hat, lower = lower, upper = upper)
end

function _beta_pert_dist(lo::Float64, mode::Float64, hi::Float64, lambda::Float64)
    d = PERT(lo, mode, hi, lambda)
    alpha, beta = _pert_beta_params(d)
    return d, alpha, beta
end

function _fit_pert(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64, lambda::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :pert,
            ":pert requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    obj = let probs = probs, vals = vals, w = w, lo = lower, hi = upper, lam = lambda
        mode -> begin
            d_cand, _, _ = _beta_pert_dist(lo, mode, hi, lam)
            return _cdf_ssq(d_cand, probs, vals, w)
        end
    end
    res = Optim.optimize(obj, lower, upper, Optim.Brent(); abs_tol = 1.0e-12)
    mode_hat = Optim.minimizer(res)
    ssq = Optim.minimum(res)
    d_hat, alpha, beta = _beta_pert_dist(lower, mode_hat, upper, lambda)
    mu = (lower + lambda * mode_hat + upper) / (lambda + 2.0)
    v = (mu - lower) * (upper - mu) / (lambda + 3.0)
    return d_hat, ssq,
        (;
            min = lower, mode = mode_hat, max = upper, lambda = lambda, shape1 = alpha, shape2 = beta,
            mean = mu, variance = v,
        )
end

function _fit_triangular(
        probs::Vector{Float64}, vals::Vector{Float64}, w::Vector{Float64},
        lower::Float64, upper::Float64
    )
    (isfinite(lower) && isfinite(upper) && lower < upper) ||
        throw(
        ElicitationFitError(
            :triangular,
            ":triangular requires finite lower and upper support bounds, got [$lower, $upper]"
        )
    )
    obj = let probs = probs, vals = vals, w = w, lo = lower, hi = upper
        mode -> _cdf_ssq(TriangularDist(lo, hi, mode), probs, vals, w)
    end
    res = Optim.optimize(obj, lower, upper, Optim.Brent(); abs_tol = 1.0e-12)
    mode = Optim.minimizer(res)
    ssq = Optim.minimum(res)
    d = TriangularDist(lower, upper, mode)
    return d, ssq, (; min = lower, mode = mode, max = upper)
end

function _fit_single_family(
        fam::Symbol, probs::Vector{Float64}, vals::Vector{Float64},
        w::Vector{Float64}, lower::Float64, upper::Float64,
        tdf::Float64, pert_lambda::Float64
    )
    if fam === :normal
        return _fit_normal(probs, vals, w)
    elseif fam === :t
        return _fit_student_t(probs, vals, w, tdf)
    elseif fam === :lognormal
        shift = isfinite(lower) ? lower :
            (
                vals[1] > 0.0 ? 0.0 :
                throw(
                    ElicitationFitError(
                        :lognormal,
                        ":lognormal requires finite lower bound or strictly positive quantiles"
                    )
                )
            )
        return _fit_lognormal(probs, vals, w, shift)
    elseif fam === :gamma
        shift = isfinite(lower) ? lower :
            (
                vals[1] > 0.0 ? 0.0 :
                throw(
                    ElicitationFitError(
                        :gamma,
                        ":gamma requires finite lower bound or strictly positive quantiles"
                    )
                )
            )
        return _fit_gamma(probs, vals, w, shift)
    elseif fam === :beta
        return _fit_beta(probs, vals, w, lower, upper)
    elseif fam === :pert
        return _fit_pert(probs, vals, w, lower, upper, pert_lambda)
    elseif fam === :triangular
        return _fit_triangular(probs, vals, w, lower, upper)
    elseif fam === :metalog
        # Deduplicate repeated cumulative probabilities (e.g., empty interior roulette bins)
        up = Float64[]
        uv = Float64[]
        for i in eachindex(probs)
            if isempty(up) || probs[i] > up[end]
                push!(up, probs[i])
                push!(uv, vals[i])
            else
                uv[end] = 0.5 * (uv[end] + vals[i])
            end
        end
        fit_m = fit_metalog(up, uv; lower, upper, auto_feasible = true)
        ssq = _cdf_ssq(fit_m.distribution, probs, vals, w)
        return fit_m.distribution, ssq, fit_m.params
    elseif fam === :kumaraswamy
        return _fit_kumaraswamy(probs, vals, w, lower, upper)
    elseif fam === :trapezoidal
        return _fit_trapezoidal(probs, vals, w, lower, upper)
    elseif fam === :logitnormal
        return _fit_logitnormal(probs, vals, w, lower, upper)
    elseif fam === :splitnormal
        return _fit_splitnormal(probs, vals, w)
    elseif fam === :empirical
        return _fit_empirical(probs, vals, w, lower, upper)
    else
        throw(ArgumentError("unknown distribution family :$fam; expected one of $_VALID_FIT_FAMILIES"))
    end
end

"""
    fit_elicited_distribution(judgement; family=:auto, tdf=3.0, pert_lambda=4.0) -> FittedElicitation

Fit a parametric probability distribution to an expert's [`QuantileJudgement`](@ref) or
[`RouletteJudgement`](@ref) by minimising the weighted sum of squared CDF discrepancies

```math
\\mathrm{SSQ}(\\theta) = \\sum_k w_k \\bigl(F(v_k; \\theta) - p_k\\bigr)^2,
```

matching the SHELF least-squares criterion (`SHELF::fitdist`; Oakley & O'Hagan 2019).

Supported `family` options:
- `:auto` (default): evaluates every candidate family compatible with the support bounds
  (`:normal`, `:t`; plus `:gamma` and `:lognormal` when `isfinite(lower)`; plus `:beta`,
  `:pert`, and `:triangular` when both `lower` and `upper` are finite) and selects the
  lowest-SSQ fit.
- `:normal`: `Normal(μ, σ)`.
- `:t`: shifted-scaled Student-t `LocationScale(μ, σ, TDist(tdf))` (default `tdf = 3.0`).
- `:lognormal`: `LogNormal(μ, σ)` shifted by `lower` (or `0` if unbounded with positive
  quantiles).
- `:gamma`: `Gamma(shape, scale = 1/rate)` shifted by `lower`.
- `:beta`: `Beta(α, β)` scaled to `[lower, upper]` (requires finite bounds).
- `:pert`: Modified Beta-PERT ([`PERT`](@ref)) on `[lower, upper]` with shape parameter
  `pert_lambda` (default `4.0`).
- `:triangular`: `TriangularDist(lower, upper, mode)` on `[lower, upper]`.
- `:metalog`: Keelin (2016) [`Metalog`](@ref) quantile-parameterised distribution supporting
  unbounded, semi-bounded, and doubly bounded supports.
- `:kumaraswamy`: [`BoundedKumaraswamy`](@ref) double-bounded distribution on
  `[lower, upper]`.
- `:trapezoidal`: [`Trapezoidal`](@ref) piecewise-linear distribution on `[lower, upper]`.
- `:logitnormal`: [`BoundedLogitNormal`](@ref) bounded distribution on `(lower, upper)`.
- `:splitnormal`: asymmetric two-piece [`SplitNormal`](@ref) distribution.
- `:empirical`: piecewise-linear [`EmpiricalContinuous`](@ref) CDF interpolating the
  elicited quantiles or roulette histogram exactly on `[lower, upper]`.
"""
function fit_elicited_distribution(
        j::QuantileJudgement;
        family::Symbol = :auto,
        tdf::Real = 3.0,
        pert_lambda::Real = 4.0
    )
    return _fit_elicited(
        j, j.probs, j.values, j.weights, j.lower, j.upper, j.expert,
        j.variable; family, tdf, pert_lambda
    )
end

function fit_elicited_distribution(
        rj::RouletteJudgement;
        family::Symbol = :auto,
        tdf::Real = 3.0,
        pert_lambda::Real = 4.0
    )
    if family === :empirical
        cprobs = vcat(0.0, cumsum(rj.chips) ./ sum(rj.chips))
        cprobs[end] = 1.0
        d = EmpiricalContinuous(rj.lower, rj.upper, rj.bin_edges, cprobs)
        probs, vals = _roulette_cdf_points(rj)
        ssq = _cdf_ssq(d, probs, vals, ones(Float64, length(probs)))
        params = (; knots = copy(d.knots), cumprobs = copy(d.cumprobs))
        return FittedElicitation(
            rj.expert, rj.variable, :empirical, d, ssq, rj.lower,
            rj.upper, params, Dict{Symbol, Float64}(:empirical => ssq),
            rj
        )
    end
    probs, vals = _roulette_cdf_points(rj)
    length(probs) >= 2 ||
        throw(
        ElicitationFitError(
            family,
            "roulette judgement must yield at least 2 interior cumulative probabilities in (0, 1)"
        )
    )
    w = ones(Float64, length(probs))
    return _fit_elicited(
        rj, probs, vals, w, rj.lower, rj.upper, rj.expert, rj.variable;
        family, tdf, pert_lambda
    )
end

function _fit_elicited(
        src, probs::Vector{Float64}, vals::Vector{Float64},
        w::Vector{Float64}, lower::Float64, upper::Float64,
        expert::Symbol, variable::Symbol;
        family::Symbol = :auto, tdf::Real = 3.0, pert_lambda::Real = 4.0
    )
    family in _VALID_FIT_FAMILIES ||
        throw(ArgumentError("unknown family :$family; expected one of $_VALID_FIT_FAMILIES"))
    df = Float64(tdf)
    (isfinite(df) && df > 0.0) ||
        throw(ArgumentError("tdf must be finite and > 0, got $tdf"))
    lam = Float64(pert_lambda)
    (isfinite(lam) && lam > 0.0) ||
        throw(ArgumentError("pert_lambda must be finite and > 0, got $pert_lambda"))

    if family !== :auto
        d, ssq, params = _fit_single_family(family, probs, vals, w, lower, upper, df, lam)
        return FittedElicitation(
            expert, variable, family, d, ssq, lower, upper, params,
            Dict{Symbol, Float64}(family => ssq), src
        )
    end

    candidates = Symbol[:normal, :t]
    if isfinite(lower)
        push!(candidates, :gamma, :lognormal)
    end
    if isfinite(lower) && isfinite(upper)
        push!(candidates, :beta, :pert, :triangular)
    end

    all_ssq = Dict{Symbol, Float64}()
    best_fam = :normal
    best_ssq = Inf
    best_d = nothing
    best_params = nothing
    for fam in candidates
        d, ssq, params = _fit_single_family(fam, probs, vals, w, lower, upper, df, lam)
        all_ssq[fam] = ssq
        if ssq < best_ssq
            best_ssq = ssq
            best_fam = fam
            best_d = d
            best_params = params
        end
    end
    return FittedElicitation(
        expert, variable, best_fam, best_d, best_ssq, lower, upper,
        best_params, all_ssq, src
    )
end

"""
    fit_beta_pert(min, mode, max; lambda=4.0, expert=:expert_1, variable=:parameter) -> FittedElicitation

Construct the exact closed-form Modified Beta-PERT distribution (Clark 1962; Vose 2008)
on `[min, max]` with mode `mode` and shape concentration `lambda > 0` (standard PERT uses
`lambda = 4.0`):

```math
\\alpha = 1 + \\lambda \\frac{m - a}{b - a}, \\qquad
\\beta = 1 + \\lambda \\frac{b - m}{b - a}, \\qquad
\\mu = \\frac{a + \\lambda m + b}{\\lambda + 2}, \\qquad
\\sigma^2 = \\frac{(\\mu - a)(b - \\mu)}{\\lambda + 3}.
```

Returns a [`FittedElicitation`](@ref) whose `distribution` is a first-class
[`PERT`](@ref)`(min, mode, max, lambda)`, matching the exact mode, mean, and variance.
"""
function fit_beta_pert(
        min_val::Real, mode_val::Real, max_val::Real;
        lambda::Real = 4.0,
        expert::Union{Symbol, AbstractString} = :expert_1,
        variable::Union{Symbol, AbstractString} = :parameter
    )
    a = Float64(min_val)
    m = Float64(mode_val)
    b = Float64(max_val)
    lam = Float64(lambda)
    (isfinite(a) && isfinite(m) && isfinite(b)) ||
        throw(
        QuantileOrderError(
            :pert, [a, m, b],
            "min, mode, and max must all be finite, got [$a, $m, $b]"
        )
    )
    (a <= m <= b && a < b) ||
        throw(
        QuantileOrderError(
            :pert, [a, m, b],
            "PERT bounds must satisfy min <= mode <= max with min < max, got [$a, $m, $b]"
        )
    )
    (isfinite(lam) && lam > 0.0) ||
        throw(ArgumentError("lambda must be finite and strictly positive, got $lambda"))
    d, alpha, beta = _beta_pert_dist(a, m, b, lam)
    mu = (a + lam * m + b) / (lam + 2.0)
    v = (mu - a) * (b - mu) / (lam + 3.0)
    params = (;
        min = a, mode = m, max = b, lambda = lam, shape1 = alpha, shape2 = beta, mean = mu,
        variance = v,
    )
    return FittedElicitation(
        Symbol(expert), Symbol(variable), :pert, d, 0.0, a, b, params,
        Dict{Symbol, Float64}(:pert => 0.0), nothing
    )
end

# ==============================================================================
# 3. IDEA Four-Step Protocol (Hemming et al. 2018, MEE 9:169-180)
# ==============================================================================

"""
    IDEAEstimate(low, high, best, confidence; expert=:expert_1, round=1,
                 lower=-Inf, upper=Inf, variable=:parameter)

Immutable record of a single expert's four-step IDEA (Investigate, Discuss, Estimate,
Aggregate) judgement (Hemming et al. 2018):

1. Lowest plausible value (`low`)
2. Highest plausible value (`high`)
3. Best estimate (`best`), satisfying `low <= best <= high` and `low < high`
4. Stated confidence (`confidence`), strictly in `(0, 1)` (e.g., `0.80` for an 80% credible
   interval).
"""
struct IDEAEstimate
    expert::Symbol
    variable::Symbol
    low::Float64
    high::Float64
    best::Float64
    confidence::Float64
    round::Int
    lower::Float64
    upper::Float64

    function IDEAEstimate(
            low::Real, high::Real, best::Real, confidence::Real;
            expert::Union{Symbol, AbstractString} = :expert_1,
            round::Integer = 1,
            lower::Real = -Inf,
            upper::Real = Inf,
            variable::Union{Symbol, AbstractString} = :parameter
        )
        l = Float64(low)
        h = Float64(high)
        b = Float64(best)
        c = Float64(confidence)
        lo = Float64(lower)
        hi = Float64(upper)
        (isfinite(l) && isfinite(h) && isfinite(b)) ||
            throw(
            QuantileOrderError(
                :idea, [l, b, h],
                "low, best, and high must be finite, got [$l, $b, $h]"
            )
        )
        (l <= b <= h && l < h) ||
            throw(
            QuantileOrderError(
                :idea, [l, b, h],
                "IDEA estimates must satisfy low <= best <= high and low < high, got [$l, $b, $h]"
            )
        )
        (isfinite(c) && 0.0 < c < 1.0) ||
            throw(ArgumentError("confidence must lie strictly in (0, 1), got $confidence"))
        (!isnan(lo) && !isnan(hi) && lo <= l && h <= hi && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [lo, hi],
                "support bounds [$lo, $hi] must contain [$l, $h]"
            )
        )
        r = Int(round)
        r >= 1 || throw(ArgumentError("round must be >= 1, got $round"))
        return new(Symbol(expert), Symbol(variable), l, h, b, c, r, lo, hi)
    end
end

"""
    RescaledIDEAEstimate

Result of rescaling a four-step IDEA credible interval to a common target confidence level
via [`idea_four_step_rescale`](@ref) (Hemming et al. 2018).
"""
struct RescaledIDEAEstimate
    expert::Symbol
    variable::Symbol
    low::Float64
    best::Float64
    high::Float64
    target_confidence::Float64
    original_low::Float64
    original_high::Float64
    original_confidence::Float64
    scale::Symbol
    lower::Float64
    upper::Float64
    clamped::Bool
end

_logit(u::Float64) = log(u / (1.0 - u))
_expit(x::Float64) = x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x))

"""
    idea_four_step_rescale(low, high, best, confidence; target=0.80, scale=:linear,
                           lower=-Inf, upper=Inf, expert=:expert_1, variable=:parameter)
    idea_four_step_rescale(est::IDEAEstimate; target=0.80, scale=:linear)

Rescale an expert's four-step IDEA interval `[low, high]` around `best` from stated
confidence `confidence ∈ (0, 1)` to a common `target ∈ (0, 1)` credible interval following
Hemming et al. (2018, *Methods in Ecology and Evolution* 9:169–180):

- `scale = :linear`:
  ```math
  L_{\\mathrm{adj}} = B - (B - L) \\frac{C_{\\mathrm{target}}}{C}, \\qquad
  U_{\\mathrm{adj}} = B + (U - B) \\frac{C_{\\mathrm{target}}}{C},
  ```
  clamped to `[lower, upper]` when finite support bounds are specified.
- `scale = :logit` (or `:log_odds`): applies the exact linear ratio on the log-odds scale
  over `(lower, upper)` (defaulting to `(0, 1)` when bounds are infinite), guaranteeing
  rescaled probability estimates remain strictly inside `(lower, upper)`.
"""
function idea_four_step_rescale(
        low::Real, high::Real, best::Real, confidence::Real;
        target::Real = 0.8,
        scale::Symbol = :linear,
        lower::Real = -Inf,
        upper::Real = Inf,
        expert::Union{Symbol, AbstractString} = :expert_1,
        variable::Union{Symbol, AbstractString} = :parameter
    )
    est = IDEAEstimate(low, high, best, confidence; expert, lower, upper, variable)
    return idea_four_step_rescale(est; target, scale)
end

function idea_four_step_rescale(
        est::IDEAEstimate;
        target::Real = 0.8,
        scale::Symbol = :linear
    )
    tgt = Float64(target)
    (isfinite(tgt) && 0.0 < tgt < 1.0) ||
        throw(ArgumentError("target confidence must lie strictly in (0, 1), got $target"))
    ratio = tgt / est.confidence
    if scale === :linear
        raw_lo = est.best - (est.best - est.low) * ratio
        raw_hi = est.best + (est.high - est.best) * ratio
        adj_lo = max(est.lower, raw_lo)
        adj_hi = min(est.upper, raw_hi)
        clamped = (adj_lo != raw_lo) || (adj_hi != raw_hi)
        return RescaledIDEAEstimate(
            est.expert, est.variable, adj_lo, est.best, adj_hi, tgt,
            est.low, est.high, est.confidence, :linear, est.lower,
            est.upper, clamped
        )
    elseif scale === :logit || scale === :log_odds
        lo_b = isfinite(est.lower) ? est.lower : 0.0
        hi_b = isfinite(est.upper) ? est.upper : 1.0
        span = hi_b - lo_b
        (est.low > lo_b && est.high < hi_b) ||
            throw(
            QuantileOrderError(
                :idea, [est.low, est.best, est.high],
                "log-odds rescaling requires low and high strictly inside ($lo_b, $hi_b)"
            )
        )
        eps_u = 1.0e-12
        u_lo = clamp((est.low - lo_b) / span, eps_u, 1.0 - eps_u)
        u_best = clamp((est.best - lo_b) / span, eps_u, 1.0 - eps_u)
        u_hi = clamp((est.high - lo_b) / span, eps_u, 1.0 - eps_u)
        z_lo = _logit(u_lo)
        z_best = _logit(u_best)
        z_hi = _logit(u_hi)
        adj_lo = lo_b + span * _expit(z_best - (z_best - z_lo) * ratio)
        adj_hi = lo_b + span * _expit(z_best + (z_hi - z_best) * ratio)
        return RescaledIDEAEstimate(
            est.expert, est.variable, adj_lo, est.best, adj_hi, tgt,
            est.low, est.high, est.confidence, :logit, lo_b, hi_b,
            false
        )
    else
        throw(ArgumentError("scale must be :linear or :logit (or :log_odds), got :$scale"))
    end
end

"""
    QuantileJudgement(est::RescaledIDEAEstimate) -> QuantileJudgement

Convert a [`RescaledIDEAEstimate`](@ref) with target confidence `C` into a three-point
[`QuantileJudgement`](@ref) at cumulative probabilities `[(1 - C)/2, 0.5, (1 + C)/2]`.
"""
function QuantileJudgement(est::RescaledIDEAEstimate)
    alpha = 0.5 * (1.0 - est.target_confidence)
    probs = Float64[alpha, 0.5, 1.0 - alpha]
    vals = Float64[est.low, est.best, est.high]
    lo = est.lower < est.low ? est.lower : -Inf
    hi = est.upper > est.high ? est.upper : Inf
    return QuantileJudgement(
        probs, vals; expert = est.expert, lower = lo, upper = hi,
        confidence = est.target_confidence, variable = est.variable
    )
end

"""
    IDEASummary

Aggregated result of one or two rounds of the IDEA four-step elicitation protocol
(Hemming et al. 2018), produced by [`idea_aggregate`](@ref).

Tracks individual rescaled credible intervals, the group equal-weighted mean (or median)
lower/best/upper estimate, and—when Round 1 and Round 2 are both supplied—convergence
diagnostics quantifying the change in inter-expert spread and mean interval width between
rounds.
"""
struct IDEASummary
    variable::Symbol
    target_confidence::Float64
    scale::Symbol
    method::Symbol
    round1::Vector{RescaledIDEAEstimate}
    round2::Union{Nothing, Vector{RescaledIDEAEstimate}}
    group_low::Float64
    group_best::Float64
    group_high::Float64
    round1_best_sd::Float64
    round2_best_sd::Union{Nothing, Float64}
    round1_mean_width::Float64
    round2_mean_width::Union{Nothing, Float64}
    spread_reduction::Union{Nothing, Float64}
end

function _agg_vec(xs::Vector{Float64}, method::Symbol)
    if method === :mean
        return mean(xs)
    elseif method === :median
        return median(xs)
    else
        throw(ArgumentError("method must be :mean or :median, got :$method"))
    end
end

"""
    idea_aggregate(round1; round2=nothing, target=0.80, scale=:linear, method=:mean) -> IDEASummary

Rescale and aggregate one or two rounds of [`IDEAEstimate`](@ref)s across a panel of
experts (Hemming et al. 2018).

- Each expert's four-step interval is rescaled to `target` confidence via
  [`idea_four_step_rescale`](@ref).
- The group estimate combines the final available round (`round2` if provided, else
  `round1`) by equal-weighted arithmetic mean (`method = :mean`, Hemming et al. 2018
  recommendation) or median (`method = :median`).
- When `round2` is supplied, `spread_reduction = (sd_1 - sd_2) / sd_1` measures the
  fractional reduction in inter-expert standard deviation of best estimates from Round 1
  to Round 2.
"""
function idea_aggregate(
        round1::AbstractVector{IDEAEstimate};
        round2::Union{Nothing, AbstractVector{IDEAEstimate}} = nothing,
        target::Real = 0.8,
        scale::Symbol = :linear,
        method::Symbol = :mean
    )
    isempty(round1) && throw(ArgumentError("round1 must contain at least one IDEAEstimate"))
    method in (:mean, :median) ||
        throw(ArgumentError("method must be :mean or :median, got :$method"))
    r1 = RescaledIDEAEstimate[idea_four_step_rescale(e; target, scale) for e in round1]
    r1_bests = Float64[e.best for e in r1]
    r1_sd = length(r1_bests) > 1 ? std(r1_bests) : 0.0
    r1_w = mean(Float64[e.high - e.low for e in r1])

    if round2 === nothing
        g_lo = _agg_vec(Float64[e.low for e in r1], method)
        g_best = _agg_vec(r1_bests, method)
        g_hi = _agg_vec(Float64[e.high for e in r1], method)
        return IDEASummary(
            r1[1].variable, Float64(target), r1[1].scale, method, r1,
            nothing, g_lo, g_best, g_hi, r1_sd, nothing, r1_w, nothing,
            nothing
        )
    end
    isempty(round2) && throw(ArgumentError("round2 must contain at least one IDEAEstimate"))
    r2 = RescaledIDEAEstimate[idea_four_step_rescale(e; target, scale) for e in round2]
    r2_bests = Float64[e.best for e in r2]
    r2_sd = length(r2_bests) > 1 ? std(r2_bests) : 0.0
    r2_w = mean(Float64[e.high - e.low for e in r2])
    g_lo = _agg_vec(Float64[e.low for e in r2], method)
    g_best = _agg_vec(r2_bests, method)
    g_hi = _agg_vec(Float64[e.high for e in r2], method)
    red = r1_sd > 0.0 ? (r1_sd - r2_sd) / r1_sd : 0.0
    return IDEASummary(
        r2[1].variable, Float64(target), r2[1].scale, method, r1, r2, g_lo,
        g_best, g_hi, r1_sd, r2_sd, r1_w, r2_w, red
    )
end
