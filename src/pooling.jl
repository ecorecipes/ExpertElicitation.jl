# Opinion pooling (Linear, Logarithmic, Quantile-Median), exact Law of Total Variance
# decomposition, exact Bayesian updating (for external Bayesianity), and inter-expert
# divergence / disagreement matrices (KL, Jensen-Shannon, Total Variation, 1-Wasserstein).

# ==============================================================================
# 1. Numerical Helpers (Gauss-Legendre quadrature shared from distributions.jl)
# ==============================================================================

function _logsumexp_weighted(log_vals::Vector{Float64}, weights::Vector{Float64})
    m = -Inf
    @inbounds for i in eachindex(log_vals)
        w = weights[i]
        if w > 0.0
            v = log(w) + log_vals[i]
            v > m && (m = v)
        end
    end
    isinf(m) && return -Inf
    acc = 0.0
    @inbounds for i in eachindex(log_vals)
        w = weights[i]
        if w > 0.0
            acc += exp(log(w) + log_vals[i] - m)
        end
    end
    return m + log(acc)
end

function _unwrap_dist(d)
    d isa FittedElicitation && return d.distribution
    d isa Distributions.UnivariateDistribution && return d
    return throw(ArgumentError("expected a Distributions.UnivariateDistribution or FittedElicitation, got $(typeof(d))"))
end

function _normalize_pool_weights(n::Int, weights::Union{Nothing, AbstractVector{<:Real}})
    n >= 1 || throw(ArgumentError("at least 1 expert distribution is required"))
    if weights === nothing
        return fill(1.0 / n, n)
    end
    length(weights) == n ||
        throw(ArgumentError("weights length ($(length(weights))) must equal number of experts ($n)"))
    w = Float64[Float64(x) for x in weights]
    all(x -> isfinite(x) && x >= 0.0, w) ||
        throw(ArgumentError("weights must be finite and nonnegative"))
    s = sum(w)
    s > 0.0 || throw(ArgumentError("weights must sum to a strictly positive value"))
    return w ./ s
end

function _resolve_expert_names(dists, expert_names)
    n = length(dists)
    if expert_names !== nothing
        length(expert_names) == n ||
            throw(ArgumentError("expert_names length ($(length(expert_names))) must equal number of experts ($n)"))
        return Symbol[Symbol(x) for x in expert_names]
    end
    out = Vector{Symbol}(undef, n)
    for i in 1:n
        out[i] = dists[i] isa FittedElicitation ? dists[i].expert : Symbol(:expert_, i)
    end
    return out
end

function _safe_quantile(d::Distributions.UnivariateDistribution, p::Float64)
    q = Distributions.quantile(d, p)
    return isfinite(q) ? Float64(q) : NaN
end

function _active_bracket(
        dists::Vector{Distributions.UnivariateDistribution},
        lo_bound::Float64, hi_bound::Float64
    )
    # Find tight finite interval covering the active probability mass of all dists within [lo_bound, hi_bound]
    q_lo = Inf
    q_hi = -Inf
    for d in dists
        a = max(lo_bound, Distributions.minimum(d))
        b = min(hi_bound, Distributions.maximum(d))
        ql = _safe_quantile(d, 1.0e-12)
        qh = _safe_quantile(d, 1.0 - 1.0e-12)
        lo_d = isfinite(ql) ? max(a, ql) : a
        hi_d = isfinite(qh) ? min(b, qh) : b
        if isfinite(lo_d)
            q_lo = min(q_lo, lo_d)
        end
        if isfinite(hi_d)
            q_hi = max(q_hi, hi_d)
        end
    end
    lo = isfinite(lo_bound) ? max(lo_bound, q_lo) : q_lo
    hi = isfinite(hi_bound) ? min(hi_bound, q_hi) : q_hi
    if !isfinite(lo)
        lo = isfinite(lo_bound) ? lo_bound : -50.0
    end
    if !isfinite(hi)
        hi = isfinite(hi_bound) ? hi_bound : 50.0
    end
    if !(lo < hi)
        lo = isfinite(lo_bound) ? lo_bound : -10.0
        hi = isfinite(hi_bound) ? hi_bound : 10.0
    end
    return lo, hi
end

function _split_at_sign_changes(panels::Vector{Float64}, diff_fn)
    # Detect sign changes of `diff_fn` on a dense subgrid inside `panels`, bisect roots to
    # machine precision, and insert them so `|diff_fn(x)|` is smooth on every panel.
    roots = Float64[]
    for k in 1:(length(panels) - 1)
        a = panels[k]
        b = panels[k + 1]
        nsub = 8
        prev_x = a
        prev_v = diff_fn(a)
        for s in 1:nsub
            cur_x = a + (b - a) * (s / nsub)
            cur_v = diff_fn(cur_x)
            if isfinite(prev_v) && isfinite(cur_v) && prev_v * cur_v < 0.0
                lo_r, hi_r = prev_x, cur_x
                v_lo = prev_v
                for _ in 1:64
                    mid_r = 0.5 * (lo_r + hi_r)
                    v_mid = diff_fn(mid_r)
                    if v_lo * v_mid <= 0.0
                        hi_r = mid_r
                    else
                        lo_r = mid_r
                        v_lo = v_mid
                    end
                    if (hi_r - lo_r) <= 1.0e-14 * max(1.0, abs(lo_r), abs(hi_r))
                        break
                    end
                end
                push!(roots, 0.5 * (lo_r + hi_r))
            end
            prev_x = cur_x
            prev_v = cur_v
        end
    end
    isempty(roots) && return panels
    all_pts = sort!(vcat(panels, roots))
    tol = 1.0e-13 * max(1.0, panels[end] - panels[1])
    clean = Float64[all_pts[1]]
    for i in 2:length(all_pts)
        if all_pts[i] - clean[end] > tol
            push!(clean, all_pts[i])
        end
    end
    clean[end] = panels[end]
    return clean
end

function _build_panels(
        lo::Float64, hi::Float64,
        dists::Vector{Distributions.UnivariateDistribution};
        n_base::Int = 18
    )
    pts = Float64[lo, hi]
    for k in 1:(n_base - 1)
        push!(pts, lo + (hi - lo) * (k / n_base))
    end
    for d in dists
        for p in (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)
            q = _safe_quantile(d, p)
            if isfinite(q) && lo < q < hi
                push!(pts, q)
            end
        end
    end
    sort!(pts)
    # Deduplicate nearly identical breakpoints
    span = hi - lo
    tol = 1.0e-11 * max(1.0, span)
    clean = Float64[pts[1]]
    for i in 2:length(pts)
        if pts[i] - clean[end] > tol
            push!(clean, pts[i])
        end
    end
    clean[end] = hi
    return clean
end

# ==============================================================================
# 2. Linear Opinion Pool
# ==============================================================================

"""
    LinearPool(components, weights=nothing; expert_names=nothing)

Convex linear opinion pool (mixture distribution) of `E` continuous expert distributions:

```math
f_{\\mathrm{lin}}(x) = \\sum_{e=1}^{E} w_e f_e(x), \\qquad
F_{\\mathrm{lin}}(x) = \\sum_{e=1}^{E} w_e F_e(x).
```

Subtypes `Distributions.ContinuousUnivariateDistribution` and supports `pdf`, `logpdf`,
`cdf`, `quantile` (via exact bracketed monotone bisection), `mean`, `var`, `std`, `rand`,
and [`variance_decomposition`](@ref) (exact Law of Total Variance into within-expert and
between-expert disagreement components).
"""
struct LinearPool <: Distributions.ContinuousUnivariateDistribution
    components::Vector{Distributions.UnivariateDistribution}
    weights::Vector{Float64}
    expert_names::Vector{Symbol}
    support_min::Float64
    support_max::Float64

    function LinearPool(
            dists::AbstractVector,
            weights::Union{Nothing, AbstractVector{<:Real}} = nothing;
            expert_names::Union{Nothing, AbstractVector} = nothing
        )
        comps = Distributions.UnivariateDistribution[_unwrap_dist(d) for d in dists]
        w = _normalize_pool_weights(length(comps), weights)
        names = _resolve_expert_names(dists, expert_names)
        smin = minimum(
            Distributions.minimum(comps[i])
                for i in eachindex(comps) if w[i] > 0.0
        )
        smax = maximum(
            Distributions.maximum(comps[i])
                for i in eachindex(comps) if w[i] > 0.0
        )
        return new(comps, w, names, Float64(smin), Float64(smax))
    end
end

Distributions.minimum(p::LinearPool) = p.support_min
Distributions.maximum(p::LinearPool) = p.support_max
Distributions.insupport(p::LinearPool, x::Real) = p.support_min <= x <= p.support_max

function Distributions.pdf(p::LinearPool, x::Real)
    acc = 0.0
    @inbounds for i in eachindex(p.components)
        w = p.weights[i]
        if w > 0.0
            acc += w * Distributions.pdf(p.components[i], x)
        end
    end
    return acc
end

function Distributions.logpdf(p::LinearPool, x::Real)
    lv = Float64[
        p.weights[i] > 0.0 ? Distributions.logpdf(p.components[i], x) : -Inf
            for i in eachindex(p.components)
    ]
    return _logsumexp_weighted(lv, p.weights)
end

function Distributions.cdf(p::LinearPool, x::Real)
    acc = 0.0
    @inbounds for i in eachindex(p.components)
        w = p.weights[i]
        if w > 0.0
            acc += w * Distributions.cdf(p.components[i], x)
        end
    end
    return clamp(acc, 0.0, 1.0)
end

function Distributions.quantile(p::LinearPool, q::Real)
    qf = Float64(q)
    (0.0 <= qf <= 1.0) || throw(DomainError(q, "quantile probability must lie in [0, 1]"))
    qf == 0.0 && return p.support_min
    qf == 1.0 && return p.support_max
    # Exact theorem: F_lin^{-1}(q) ∈ [min_i F_i^{-1}(q), max_i F_i^{-1}(q)]
    lo = Inf
    hi = -Inf
    for i in eachindex(p.components)
        p.weights[i] > 0.0 || continue
        qi = Float64(Distributions.quantile(p.components[i], qf))
        qi < lo && (lo = qi)
        qi > hi && (hi = qi)
    end
    lo == hi && return lo
    for _ in 1:100
        mid = 0.5 * (lo + hi)
        if Distributions.cdf(p, mid) < qf
            lo = mid
        else
            hi = mid
        end
        if (hi - lo) <= 1.0e-13 * max(1.0, abs(lo), abs(hi))
            break
        end
    end
    return 0.5 * (lo + hi)
end

function Statistics.mean(p::LinearPool)
    acc = 0.0
    for i in eachindex(p.components)
        w = p.weights[i]
        w > 0.0 && (acc += w * Statistics.mean(p.components[i]))
    end
    return acc
end

"""
    variance_decomposition(pool::LinearPool) -> NamedTuple

Apply the exact Law of Total Variance to a [`LinearPool`](@ref):

```math
\\mathrm{Var}(X) =
\\underbrace{\\sum_e w_e \\sigma_e^2}_{V_{\\mathrm{within}}} +
\\underbrace{\\sum_e w_e (\\mu_e - \\bar{\\mu})^2}_{V_{\\mathrm{between}}}.
```

Returns `(; mean, total, within, between, disagreement_fraction)` where
`disagreement_fraction = between / total` (or `0.0` if `total == 0`).
"""
function variance_decomposition(p::LinearPool)
    mu = Statistics.mean(p)
    v_within = 0.0
    v_between = 0.0
    for i in eachindex(p.components)
        w = p.weights[i]
        w > 0.0 || continue
        m_i = Statistics.mean(p.components[i])
        v_i = Statistics.var(p.components[i])
        v_within += w * v_i
        v_between += w * (m_i - mu)^2
    end
    v_total = v_within + v_between
    frac = v_total > 0.0 ? v_between / v_total : 0.0
    return (;
        mean = mu, total = v_total, within = v_within, between = v_between,
        disagreement_fraction = frac,
    )
end

Statistics.var(p::LinearPool) = variance_decomposition(p).total

function Base.rand(rng::AbstractRNG, p::LinearPool)
    u = rand(rng)
    cum = 0.0
    chosen = length(p.components)
    for i in eachindex(p.weights)
        cum += p.weights[i]
        if u <= cum
            chosen = i
            break
        end
    end
    return Float64(rand(rng, p.components[chosen]))
end

# ==============================================================================
# 3. Logarithmic Opinion Pool (Exact Exponential Families + Composite GL)
# ==============================================================================

function _try_exact_log_pool(
        comps::Vector{Distributions.UnivariateDistribution},
        w::Vector{Float64}
    )
    active = Int[i for i in eachindex(comps) if w[i] > 0.0]
    length(active) == 1 && return comps[active[1]]
    ds = [comps[i] for i in active]
    ws = Float64[w[i] for i in active]

    if all(d -> d isa Normal, ds)
        tau = sum(ws[i] / (Distributions.std(ds[i])^2) for i in eachindex(ds))
        v = 1.0 / tau
        mu = v * sum(
            ws[i] * Distributions.mean(ds[i]) / (Distributions.std(ds[i])^2)
                for i in eachindex(ds)
        )
        return Normal(mu, sqrt(v))
    elseif all(d -> d isa Gamma, ds)
        alpha = sum(ws[i] * Distributions.shape(ds[i]) for i in eachindex(ds))
        rate = sum(ws[i] / Distributions.scale(ds[i]) for i in eachindex(ds))
        return Gamma(alpha, 1.0 / rate)
    elseif all(d -> d isa Beta, ds)
        a = sum(ws[i] * ds[i].α for i in eachindex(ds))
        b = sum(ws[i] * ds[i].β for i in eachindex(ds))
        return Beta(a, b)
    elseif all(d -> d isa LocationScale && d.ρ isa Beta, ds)
        loc0 = ds[1].μ
        sc0 = ds[1].σ
        if all(d -> isapprox(d.μ, loc0; atol = 1.0e-12) && isapprox(d.σ, sc0; atol = 1.0e-12), ds)
            a = sum(ws[i] * ds[i].ρ.α for i in eachindex(ds))
            b = sum(ws[i] * ds[i].ρ.β for i in eachindex(ds))
            return loc0 + sc0 * Beta(a, b)
        end
    elseif all(d -> d isa LogNormal, ds)
        tau = sum(ws[i] / (ds[i].σ^2) for i in eachindex(ds))
        v = 1.0 / tau
        mu = v * sum(ws[i] * ds[i].μ / (ds[i].σ^2) for i in eachindex(ds))
        return LogNormal(mu, sqrt(v))
    elseif all(d -> d isa PERT, ds)
        a0 = Float64(ds[1].a)
        b0 = Float64(ds[1].b)
        if all(
                d -> isapprox(Float64(d.a), a0; atol = 1.0e-12) &&
                    isapprox(Float64(d.b), b0; atol = 1.0e-12), ds
            )
            lam_bar = sum(ws[i] * Float64(ds[i].λ) for i in eachindex(ds))
            m_bar = sum(ws[i] * Float64(ds[i].λ) * Float64(ds[i].m) for i in eachindex(ds)) /
                lam_bar
            return PERT(a0, clamp(m_bar, a0, b0), b0, lam_bar)
        end
    elseif all(d -> d isa BoundedLogitNormal, ds)
        lo0 = Float64(ds[1].lower)
        hi0 = Float64(ds[1].upper)
        if all(
                d -> isapprox(Float64(d.lower), lo0; atol = 1.0e-12) &&
                    isapprox(Float64(d.upper), hi0; atol = 1.0e-12), ds
            )
            tau = sum(ws[i] / (Float64(ds[i].σ)^2) for i in eachindex(ds))
            v = 1.0 / tau
            mu = v * sum(
                ws[i] * Float64(ds[i].μ) / (Float64(ds[i].σ)^2)
                    for i in eachindex(ds)
            )
            return BoundedLogitNormal(mu, sqrt(v), lo0, hi0)
        end
    elseif all(d -> d isa Exponential, ds)
        rate = sum(ws[i] / Distributions.scale(ds[i]) for i in eachindex(ds))
        return Exponential(1.0 / rate)
    end
    return nothing
end

function _unnorm_log_pool(
        comps::Vector{Distributions.UnivariateDistribution},
        w::Vector{Float64}, x::Float64
    )
    acc = 0.0
    @inbounds for i in eachindex(comps)
        wi = w[i]
        wi > 0.0 || continue
        lp = Distributions.logpdf(comps[i], x)
        isfinite(lp) || return -Inf
        acc += wi * lp
    end
    return acc
end

"""
    LogarithmicPool(components, weights=nothing; expert_names=nothing)

Logarithmic (geometric / Supra-Bayesian) opinion pool of `E` continuous expert
distributions:

```math
f_{\\mathrm{log}}(x) = \\frac{1}{Z} \\prod_{e=1}^{E} f_e(x)^{w_e}, \\qquad
Z = \\int_S \\prod_{e=1}^{E} f_e(x)^{w_e}\\,dx,
```

over the shared support `S = ⋂_{w_e > 0} supp(f_e)`.

- Uses **exact closed-form natural-parameter pooling** automatically for homogeneous
  exponential-family panels (`Normal`, `Gamma`, `Beta`, identically scaled `LocationScale`
  `Beta`, `LogNormal`, and `Exponential`).
- For arbitrary heterogeneous panels, computes the normalising constant `log Z`, CDF,
  quantiles, mean, and variance via composite 16-point Gauss–Legendre quadrature with
  log-shift stabilisation.
- Satisfies exact **external Bayesianity**: pooling and then updating by any likelihood `L`
  yields the identical posterior as updating each expert by `L` and then pooling.
"""
struct LogarithmicPool <: Distributions.ContinuousUnivariateDistribution
    components::Vector{Distributions.UnivariateDistribution}
    weights::Vector{Float64}
    expert_names::Vector{Symbol}
    support_min::Float64
    support_max::Float64
    closed_form::Union{Nothing, Distributions.UnivariateDistribution}
    log_norm_const::Float64
    panels::Vector{Float64}
    panel_cdfs::Vector{Float64}
    cached_mean::Float64
    cached_var::Float64

    function LogarithmicPool(
            dists::AbstractVector,
            weights::Union{Nothing, AbstractVector{<:Real}} = nothing;
            expert_names::Union{Nothing, AbstractVector} = nothing
        )
        comps = Distributions.UnivariateDistribution[_unwrap_dist(d) for d in dists]
        w = _normalize_pool_weights(length(comps), weights)
        names = _resolve_expert_names(dists, expert_names)
        active_comps = Distributions.UnivariateDistribution[
            comps[i]
                for i in eachindex(comps)
                if w[i] > 0.0
        ]
        smin = Float64(maximum(Distributions.minimum(d) for d in active_comps))
        smax = Float64(minimum(Distributions.maximum(d) for d in active_comps))
        smin < smax ||
            throw(
            ElicitationFitError(
                :logarithmic,
                "expert distributions have empty shared support intersection [$smin, $smax]"
            )
        )

        cf = _try_exact_log_pool(comps, w)
        if cf !== nothing
            # Compute exact log Z = unnorm_log_pool(x0) - logpdf(cf, x0) at the median
            x0 = Float64(Distributions.quantile(cf, 0.5))
            logZ = _unnorm_log_pool(comps, w, x0) - Float64(Distributions.logpdf(cf, x0))
            return new(
                comps, w, names, smin, smax, cf, logZ, Float64[], Float64[],
                Float64(Statistics.mean(cf)), Float64(Statistics.var(cf))
            )
        end

        lo, hi = _active_bracket(active_comps, smin, smax)
        panels = _build_panels(lo, hi, active_comps; n_base = 24)

        # Find maximum unnormalized log density over quadrature nodes for stability
        lmax = -Inf
        for k in 1:(length(panels) - 1)
            mid = 0.5 * (panels[k] + panels[k + 1])
            half = 0.5 * (panels[k + 1] - panels[k])
            for node in _GL16_NODES
                lv = _unnorm_log_pool(comps, w, mid + half * node)
                lv > lmax && (lmax = lv)
            end
        end
        isfinite(lmax) ||
            throw(
            ElicitationFitError(
                :logarithmic,
                "logarithmic pool product density vanishes everywhere on [$lo, $hi]"
            )
        )

        # Integrate per-panel masses and moments
        n_pan = length(panels) - 1
        pan_mass = Vector{Float64}(undef, n_pan)
        m1_acc = 0.0
        m2_acc = 0.0
        for k in 1:n_pan
            a = panels[k]
            b = panels[k + 1]
            mid = 0.5 * (a + b)
            half = 0.5 * (b - a)
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            for i in eachindex(_GL16_NODES)
                x = mid + half * _GL16_NODES[i]
                lv = _unnorm_log_pool(comps, w, x)
                if isfinite(lv)
                    val = _GL16_WEIGHTS[i] * exp(lv - lmax)
                    s0 += val
                    s1 += val * x
                    s2 += val * x * x
                end
            end
            pan_mass[k] = half * s0
            m1_acc += half * s1
            m2_acc += half * s2
        end
        Z_shift = sum(pan_mass)
        Z_shift > 0.0 ||
            throw(
            ElicitationFitError(
                :logarithmic,
                "logarithmic pool integral is zero; check overlapping expert supports"
            )
        )
        logZ = lmax + log(Z_shift)
        panel_cdfs = Vector{Float64}(undef, n_pan + 1)
        panel_cdfs[1] = 0.0
        cum = 0.0
        for k in 1:n_pan
            cum += pan_mass[k] / Z_shift
            panel_cdfs[k + 1] = min(1.0, cum)
        end
        panel_cdfs[end] = 1.0
        mu = m1_acc / Z_shift
        v = max(0.0, m2_acc / Z_shift - mu * mu)
        return new(comps, w, names, smin, smax, nothing, logZ, panels, panel_cdfs, mu, v)
    end
end

Distributions.minimum(p::LogarithmicPool) = p.support_min
Distributions.maximum(p::LogarithmicPool) = p.support_max
Distributions.insupport(p::LogarithmicPool, x::Real) = p.support_min <= x <= p.support_max

function Distributions.logpdf(p::LogarithmicPool, x::Real)
    p.closed_form !== nothing && return Float64(Distributions.logpdf(p.closed_form, x))
    xf = Float64(x)
    (p.support_min <= xf <= p.support_max) || return -Inf
    lv = _unnorm_log_pool(p.components, p.weights, xf)
    return isfinite(lv) ? lv - p.log_norm_const : -Inf
end

function Distributions.pdf(p::LogarithmicPool, x::Real)
    p.closed_form !== nothing && return Float64(Distributions.pdf(p.closed_form, x))
    lp = Distributions.logpdf(p, x)
    return isfinite(lp) ? exp(lp) : 0.0
end

function Distributions.cdf(p::LogarithmicPool, x::Real)
    p.closed_form !== nothing && return Float64(Distributions.cdf(p.closed_form, x))
    xf = Float64(x)
    xf <= p.panels[1] && return 0.0
    xf >= p.panels[end] && return 1.0
    k = searchsortedlast(p.panels, xf)
    k = clamp(k, 1, length(p.panels) - 1)
    a = p.panels[k]
    b = xf
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    sub = 0.0
    for i in eachindex(_GL16_NODES)
        sub += _GL16_WEIGHTS[i] * Distributions.pdf(p, mid + half * _GL16_NODES[i])
    end
    return clamp(p.panel_cdfs[k] + half * sub, 0.0, 1.0)
end

function Distributions.quantile(p::LogarithmicPool, q::Real)
    qf = Float64(q)
    (0.0 <= qf <= 1.0) || throw(DomainError(q, "quantile probability must lie in [0, 1]"))
    p.closed_form !== nothing && return Float64(Distributions.quantile(p.closed_form, qf))
    qf == 0.0 && return p.support_min
    qf == 1.0 && return p.support_max
    k = findfirst(>=(qf), p.panel_cdfs)
    k === nothing && return p.panels[end]
    k == 1 && return p.panels[1]
    lo = p.panels[k - 1]
    hi = p.panels[k]
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if Distributions.cdf(p, mid) < qf
            lo = mid
        else
            hi = mid
        end
        if (hi - lo) <= 1.0e-12 * max(1.0, abs(lo), abs(hi))
            break
        end
    end
    return 0.5 * (lo + hi)
end

Statistics.mean(p::LogarithmicPool) = p.cached_mean
Statistics.var(p::LogarithmicPool) = p.cached_var

function Base.rand(rng::AbstractRNG, p::LogarithmicPool)
    p.closed_form !== nothing && return Float64(rand(rng, p.closed_form))
    return Distributions.quantile(p, rand(rng))
end

# ==============================================================================
# 4. Quantile-Median Opinion Pool
# ==============================================================================

function _weighted_median(vals::Vector{Float64}, weights::Vector{Float64})
    perm = sortperm(vals)
    cum = 0.0
    for idx in eachindex(perm)
        i = perm[idx]
        cum += weights[i]
        if cum > 0.5 + 1.0e-14
            return vals[i]
        elseif abs(cum - 0.5) <= 1.0e-14
            # Exact midpoint tie between consecutive sorted values
            j = idx < length(perm) ? perm[idx + 1] : i
            return 0.5 * (vals[i] + vals[j])
        end
    end
    return vals[perm[end]]
end

"""
    MedianPool(components, weights=nothing; expert_names=nothing)

Weighted quantile-median opinion pool: at every cumulative probability `q ∈ (0, 1)`, the
pooled quantile is the weighted median of the individual expert quantiles `F_e^{-1}(q)`.

Because weighted medians are monotone nondecreasing, `MedianPool` always defines a valid
proper continuous distribution whose quantiles are robust to outlier experts.
"""
struct MedianPool <: Distributions.ContinuousUnivariateDistribution
    components::Vector{Distributions.UnivariateDistribution}
    weights::Vector{Float64}
    expert_names::Vector{Symbol}
    support_min::Float64
    support_max::Float64
    cached_mean::Float64
    cached_var::Float64

    function MedianPool(
            dists::AbstractVector,
            weights::Union{Nothing, AbstractVector{<:Real}} = nothing;
            expert_names::Union{Nothing, AbstractVector} = nothing
        )
        comps = Distributions.UnivariateDistribution[_unwrap_dist(d) for d in dists]
        w = _normalize_pool_weights(length(comps), weights)
        names = _resolve_expert_names(dists, expert_names)
        smin = Float64(
            minimum(
                Distributions.minimum(comps[i])
                    for i in eachindex(comps) if w[i] > 0.0
            )
        )
        smax = Float64(
            maximum(
                Distributions.maximum(comps[i])
                    for i in eachindex(comps) if w[i] > 0.0
            )
        )
        # Compute mean and variance by smooth logistic transform u(t) = 1 / (1 + exp(-t)),
        # du/dt = u*(1 - u), t ∈ [-30, 30], eliminating endpoint quantile singularities.
        t_panels = collect(range(-30.0, 30.0; length = 41))
        q_fn = let comps = comps, w = w
            u -> _weighted_median(
                Float64[
                    Float64(Distributions.quantile(d, u))
                        for d in comps
                ], w
            )
        end
        m1_int = let q_fn = q_fn
            t -> begin
                u = _expit(t)
                du = u * (1.0 - u)
                return du > 0.0 ? q_fn(u) * du : 0.0
            end
        end
        m1 = _panel_integral(m1_int, t_panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS)
        m2_int = let q_fn = q_fn, m1 = m1
            t -> begin
                u = _expit(t)
                du = u * (1.0 - u)
                return du > 0.0 ? (q_fn(u) - m1)^2 * du : 0.0
            end
        end
        m2 = _panel_integral(m2_int, t_panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS)
        return new(comps, w, names, smin, smax, m1, max(0.0, m2))
    end
end

Distributions.minimum(p::MedianPool) = p.support_min
Distributions.maximum(p::MedianPool) = p.support_max
Distributions.insupport(p::MedianPool, x::Real) = p.support_min <= x <= p.support_max

function Distributions.quantile(p::MedianPool, q::Real)
    qf = Float64(q)
    (0.0 <= qf <= 1.0) || throw(DomainError(q, "quantile probability must lie in [0, 1]"))
    qf == 0.0 && return p.support_min
    qf == 1.0 && return p.support_max
    vals = Float64[Float64(Distributions.quantile(d, qf)) for d in p.components]
    return _weighted_median(vals, p.weights)
end

function Distributions.cdf(p::MedianPool, x::Real)
    xf = Float64(x)
    xf <= p.support_min && return 0.0
    xf >= p.support_max && return 1.0
    lo = 0.0
    hi = 1.0
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if Distributions.quantile(p, mid) < xf
            lo = mid
        else
            hi = mid
        end
        if (hi - lo) <= 1.0e-13
            break
        end
    end
    return 0.5 * (lo + hi)
end

function Distributions.pdf(p::MedianPool, x::Real)
    xf = Float64(x)
    (p.support_min < xf < p.support_max) || return 0.0
    h = 1.0e-6 * max(1.0, abs(xf))
    a = max(p.support_min, xf - h)
    b = min(p.support_max, xf + h)
    b > a || return 0.0
    return max(0.0, (Distributions.cdf(p, b) - Distributions.cdf(p, a)) / (b - a))
end

function Distributions.logpdf(p::MedianPool, x::Real)
    v = Distributions.pdf(p, x)
    return v > 0.0 ? log(v) : -Inf
end

Statistics.mean(p::MedianPool) = p.cached_mean
Statistics.var(p::MedianPool) = p.cached_var
Base.rand(rng::AbstractRNG, p::MedianPool) = Distributions.quantile(p, rand(rng))

"""
    pool_experts(dists, weights=nothing; method=:linear, expert_names=nothing)

Combine a panel of expert distributions (`Distributions.UnivariateDistribution` or
[`FittedElicitation`](@ref)) with normalised nonnegative `weights` (equal when `nothing`)
using one of three pooling operators:

- `:linear` (default): convex mixture [`LinearPool`](@ref).
- `:logarithmic`: geometric / exponential-family barycentre [`LogarithmicPool`](@ref).
- `:median`: robust weighted quantile-median [`MedianPool`](@ref).
"""
function pool_experts(
        dists::AbstractVector,
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing;
        method::Symbol = :linear,
        expert_names::Union{Nothing, AbstractVector} = nothing
    )
    if method === :linear
        return LinearPool(dists, weights; expert_names)
    elseif method === :logarithmic
        return LogarithmicPool(dists, weights; expert_names)
    elseif method === :median
        return MedianPool(dists, weights; expert_names)
    else
        throw(ArgumentError("method must be :linear, :logarithmic, or :median, got :$method"))
    end
end

# ==============================================================================
# 5. Bayesian Updating (External Bayesianity Verification & Supra-Bayesian Analysis)
# ==============================================================================

"""
    PosteriorDistribution <: Distributions.ContinuousUnivariateDistribution

Continuous posterior distribution `f_post(x) ∝ f_prior(x) · exp(loglik(x))` obtained via
[`bayesian_update`](@ref), normalised by composite Gauss–Legendre quadrature.
"""
struct PosteriorDistribution{D <: Distributions.UnivariateDistribution, F} <:
    Distributions.ContinuousUnivariateDistribution
    prior::D
    loglik::F
    support_min::Float64
    support_max::Float64
    log_norm_const::Float64
    panels::Vector{Float64}
    panel_cdfs::Vector{Float64}
    cached_mean::Float64
    cached_var::Float64
end

"""
    bayesian_update(prior, loglik) -> PosteriorDistribution

Update a continuous `prior` distribution (including a [`LinearPool`](@ref),
[`LogarithmicPool`](@ref), [`FittedElicitation`](@ref), or any
`Distributions.UnivariateDistribution`) with a callable log-likelihood `loglik(x) -> Real`
via Bayes' rule `f_post(x) ∝ f_prior(x) · exp(loglik(x))`.

Used to demonstrate and test **external Bayesianity** of [`LogarithmicPool`](@ref):
`bayesian_update(pool_experts(dists, w; method=:logarithmic), loglik)` coincides identically
with `pool_experts([bayesian_update(d, loglik) for d in dists], w; method=:logarithmic)`.
"""
function bayesian_update(prior_in, loglik::Function)
    prior = _unwrap_dist(prior_in)
    smin = Float64(Distributions.minimum(prior))
    smax = Float64(Distributions.maximum(prior))
    lo, hi = _active_bracket(Distributions.UnivariateDistribution[prior], smin, smax)
    panels = _build_panels(lo, hi, Distributions.UnivariateDistribution[prior]; n_base = 28)

    lmax = -Inf
    for k in 1:(length(panels) - 1)
        mid = 0.5 * (panels[k] + panels[k + 1])
        half = 0.5 * (panels[k + 1] - panels[k])
        for node in _GL16_NODES
            x = mid + half * node
            lv = Float64(Distributions.logpdf(prior, x)) + Float64(loglik(x))
            lv > lmax && (lmax = lv)
        end
    end
    isfinite(lmax) ||
        throw(
        ElicitationFitError(
            :posterior,
            "posterior unnormalised density is identically zero on [$lo, $hi]"
        )
    )

    n_pan = length(panels) - 1
    pan_mass = Vector{Float64}(undef, n_pan)
    m1_acc = 0.0
    m2_acc = 0.0
    for k in 1:n_pan
        a = panels[k]
        b = panels[k + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for i in eachindex(_GL16_NODES)
            x = mid + half * _GL16_NODES[i]
            lv = Float64(Distributions.logpdf(prior, x)) + Float64(loglik(x))
            if isfinite(lv)
                val = _GL16_WEIGHTS[i] * exp(lv - lmax)
                s0 += val
                s1 += val * x
                s2 += val * x * x
            end
        end
        pan_mass[k] = half * s0
        m1_acc += half * s1
        m2_acc += half * s2
    end
    Z_shift = sum(pan_mass)
    Z_shift > 0.0 ||
        throw(ElicitationFitError(:posterior, "posterior normalising integral is zero"))
    logZ = lmax + log(Z_shift)
    panel_cdfs = Vector{Float64}(undef, n_pan + 1)
    panel_cdfs[1] = 0.0
    cum = 0.0
    for k in 1:n_pan
        cum += pan_mass[k] / Z_shift
        panel_cdfs[k + 1] = min(1.0, cum)
    end
    panel_cdfs[end] = 1.0
    mu = m1_acc / Z_shift
    v = max(0.0, m2_acc / Z_shift - mu * mu)
    return PosteriorDistribution(prior, loglik, smin, smax, logZ, panels, panel_cdfs, mu, v)
end

Distributions.minimum(p::PosteriorDistribution) = p.support_min
Distributions.maximum(p::PosteriorDistribution) = p.support_max
function Distributions.insupport(p::PosteriorDistribution, x::Real)
    return p.support_min <= x <= p.support_max
end

function Distributions.logpdf(p::PosteriorDistribution, x::Real)
    xf = Float64(x)
    (p.support_min <= xf <= p.support_max) || return -Inf
    lp = Float64(Distributions.logpdf(p.prior, xf))
    isfinite(lp) || return -Inf
    ll = Float64(p.loglik(xf))
    return isfinite(ll) ? lp + ll - p.log_norm_const : -Inf
end

function Distributions.pdf(p::PosteriorDistribution, x::Real)
    lp = Distributions.logpdf(p, x)
    return isfinite(lp) ? exp(lp) : 0.0
end

function Distributions.cdf(p::PosteriorDistribution, x::Real)
    xf = Float64(x)
    xf <= p.panels[1] && return 0.0
    xf >= p.panels[end] && return 1.0
    k = clamp(searchsortedlast(p.panels, xf), 1, length(p.panels) - 1)
    a = p.panels[k]
    mid = 0.5 * (a + xf)
    half = 0.5 * (xf - a)
    sub = 0.0
    for i in eachindex(_GL16_NODES)
        sub += _GL16_WEIGHTS[i] * Distributions.pdf(p, mid + half * _GL16_NODES[i])
    end
    return clamp(p.panel_cdfs[k] + half * sub, 0.0, 1.0)
end

function Distributions.quantile(p::PosteriorDistribution, q::Real)
    qf = Float64(q)
    (0.0 <= qf <= 1.0) || throw(DomainError(q, "quantile probability must lie in [0, 1]"))
    qf == 0.0 && return p.support_min
    qf == 1.0 && return p.support_max
    k = findfirst(>=(qf), p.panel_cdfs)
    k === nothing && return p.panels[end]
    k == 1 && return p.panels[1]
    lo = p.panels[k - 1]
    hi = p.panels[k]
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        if Distributions.cdf(p, mid) < qf
            lo = mid
        else
            hi = mid
        end
        if (hi - lo) <= 1.0e-12 * max(1.0, abs(lo), abs(hi))
            break
        end
    end
    return 0.5 * (lo + hi)
end

Statistics.mean(p::PosteriorDistribution) = p.cached_mean
Statistics.var(p::PosteriorDistribution) = p.cached_var
Base.rand(rng::AbstractRNG, p::PosteriorDistribution) = Distributions.quantile(p, rand(rng))

# ==============================================================================
# 6. Inter-Expert Disagreement Metrics & Pairwise Divergence Matrix
# ==============================================================================

const _VALID_DISAGREEMENT_METRICS = (:kl, :js, :tv, :wasserstein)

"""
    distribution_divergence(d1, d2; metric=:tv) -> Float64

Compute a statistical divergence or distance between two continuous distributions `d1` and
`d2` (either `Distributions.UnivariateDistribution` or [`FittedElicitation`](@ref)):

- `:tv` (default): Total-variation distance `½ ∫ |f₁(x) - f₂(x)| dx ∈ [0, 1]`.
- `:js`: Jensen–Shannon divergence `½ KL(f₁ ‖ m) + ½ KL(f₂ ‖ m) ∈ [0, ln 2]`, where
  `m = ½(f₁ + f₂)` (natural logarithm).
- `:kl`: Kullback–Leibler divergence `KL(f₁ ‖ f₂) = ∫ f₁(x) ln(f₁(x)/f₂(x)) dx ≥ 0`
  (returns `Inf` when `supp(f₁) ⊄ supp(f₂)`).
- `:wasserstein`: 1-Wasserstein (Earth Mover's) distance
  `W₁(F₁, F₂) = ∫₀¹ |F₁⁻¹(u) - F₂⁻¹(u)| du ≥ 0`.
"""
function distribution_divergence(d1_in, d2_in; metric::Symbol = :tv)
    metric in _VALID_DISAGREEMENT_METRICS ||
        throw(ArgumentError("metric must be one of $_VALID_DISAGREEMENT_METRICS, got :$metric"))
    d1 = _unwrap_dist(d1_in)
    d2 = _unwrap_dist(d2_in)

    if metric === :wasserstein
        # Exact identity W₁(F₁, F₂) = ∫_{-∞}^{∞} |F₁(x) - F₂(x)| dx; splitting at CDF
        # crossing points yields C∞ integrands on every panel and machine-precision accuracy.
        smin = Float64(min(Distributions.minimum(d1), Distributions.minimum(d2)))
        smax = Float64(max(Distributions.maximum(d1), Distributions.maximum(d2)))
        lo, hi = _active_bracket(Distributions.UnivariateDistribution[d1, d2], smin, smax)
        base_panels = _build_panels(
            lo, hi, Distributions.UnivariateDistribution[d1, d2];
            n_base = 28
        )
        diff_cdf = let d1 = d1, d2 = d2
            x -> Float64(Distributions.cdf(d1, x)) - Float64(Distributions.cdf(d2, x))
        end
        panels = _split_at_sign_changes(base_panels, diff_cdf)
        f_w = let diff_cdf = diff_cdf
            x -> abs(diff_cdf(x))
        end
        return max(
            0.0,
            _panel_integral(
                f_w, panels; nodes = _GL32_NODES,
                weights = _GL32_WEIGHTS
            )
        )
    end

    if metric === :kl
        smin1 = Float64(Distributions.minimum(d1))
        smax1 = Float64(Distributions.maximum(d1))
        smin2 = Float64(Distributions.minimum(d2))
        smax2 = Float64(Distributions.maximum(d2))
        if smin1 < smin2 - 1.0e-12 || smax1 > smax2 + 1.0e-12
            return Inf
        end
        lo, hi = _active_bracket(Distributions.UnivariateDistribution[d1], smin1, smax1)
        panels = _build_panels(
            lo, hi, Distributions.UnivariateDistribution[d1, d2];
            n_base = 28
        )
        f_kl = let d1 = d1, d2 = d2
            x -> begin
                p1 = Float64(Distributions.pdf(d1, x))
                p1 <= 0.0 && return 0.0
                p2 = Float64(Distributions.pdf(d2, x))
                p2 <= 0.0 && return Inf
                return p1 * (log(p1) - log(p2))
            end
        end
        val = _panel_integral(f_kl, panels; nodes = _GL32_NODES, weights = _GL32_WEIGHTS)
        return max(0.0, val)
    end

    # Union support bracket for :tv and :js
    smin = Float64(min(Distributions.minimum(d1), Distributions.minimum(d2)))
    smax = Float64(max(Distributions.maximum(d1), Distributions.maximum(d2)))
    lo, hi = _active_bracket(Distributions.UnivariateDistribution[d1, d2], smin, smax)
    base_panels = _build_panels(
        lo, hi, Distributions.UnivariateDistribution[d1, d2];
        n_base = 28
    )

    if metric === :tv
        diff_pdf = let d1 = d1, d2 = d2
            x -> Float64(Distributions.pdf(d1, x)) - Float64(Distributions.pdf(d2, x))
        end
        panels = _split_at_sign_changes(base_panels, diff_pdf)
        f_tv = let diff_pdf = diff_pdf
            x -> abs(diff_pdf(x))
        end
        return clamp(
            0.5 * _panel_integral(
                f_tv, panels; nodes = _GL32_NODES,
                weights = _GL32_WEIGHTS
            ), 0.0, 1.0
        )
    else
        # :js
        f_js = let d1 = d1, d2 = d2
            x -> begin
                p1 = Float64(Distributions.pdf(d1, x))
                p2 = Float64(Distributions.pdf(d2, x))
                m = 0.5 * (p1 + p2)
                m <= 0.0 && return 0.0
                acc = 0.0
                p1 > 0.0 && (acc += 0.5 * p1 * log(p1 / m))
                p2 > 0.0 && (acc += 0.5 * p2 * log(p2 / m))
                return acc
            end
        end
        return clamp(
            _panel_integral(
                f_js, base_panels; nodes = _GL32_NODES,
                weights = _GL32_WEIGHTS
            ), 0.0, log(2.0)
        )
    end
end

"""
    ExpertDisagreementMatrix

Immutable result of [`expert_disagreement_matrix`](@ref), recording the `E × E` pairwise
statistical divergence matrix across experts together with summary disagreement metrics.
"""
struct ExpertDisagreementMatrix
    expert_names::Vector{Symbol}
    metric::Symbol
    matrix::Matrix{Float64}
    mean_off_diagonal::Float64
    max_off_diagonal::Float64
end

"""
    expert_disagreement_matrix(dists; metric=:js, expert_names=nothing) -> ExpertDisagreementMatrix

Compute the `E × E` pairwise inter-expert disagreement matrix using
[`distribution_divergence`](@ref) with `metric ∈ (:js, :kl, :tv, :wasserstein)`.

Diagonal entries are identically `0.0`. Symmetric metrics (`:js`, `:tv`, `:wasserstein`)
enforce exact symmetry `M[i, j] == M[j, i]`.
"""
function expert_disagreement_matrix(
        dists::AbstractVector;
        metric::Symbol = :js,
        expert_names::Union{Nothing, AbstractVector} = nothing
    )
    E = length(dists)
    E >= 1 || throw(ArgumentError("at least 1 expert distribution is required"))
    metric in _VALID_DISAGREEMENT_METRICS ||
        throw(ArgumentError("metric must be one of $_VALID_DISAGREEMENT_METRICS, got :$metric"))
    comps = Distributions.UnivariateDistribution[_unwrap_dist(d) for d in dists]
    names = _resolve_expert_names(dists, expert_names)
    M = zeros(Float64, E, E)
    symmetric = metric !== :kl
    for i in 1:E
        for j in (symmetric ? (i + 1) : 1):E
            i == j && continue
            d_ij = distribution_divergence(comps[i], comps[j]; metric)
            M[i, j] = d_ij
            symmetric && (M[j, i] = d_ij)
        end
    end
    off = Float64[M[i, j] for i in 1:E, j in 1:E if i != j]
    mean_off = isempty(off) ? 0.0 : mean(off)
    max_off = isempty(off) ? 0.0 : maximum(off)
    return ExpertDisagreementMatrix(names, metric, M, mean_off, max_off)
end
