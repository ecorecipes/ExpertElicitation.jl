# Asymmetric proxy-taxon transfer-bias shifts for borrowing information across related
# taxa or populations while propagating directional location bias and variance inflation
# into distribution envelopes, Monte Carlo draws, and DecisionAnalysis credal sets.

# ==============================================================================
# 1. ProxyTransferShift & TransferBiasEnvelope Types
# ==============================================================================

"""
    ProxyTransferShift(shift_lower, shift_upper; variance_inflation=1.0,
                       bounds=(-Inf, Inf), note="")

Immutable specification of an asymmetric epistemic transfer-bias model for transferring an
elicited prior or empirical distribution from a proxy taxon / population to a target taxon:

- `shift_lower <= shift_upper`: finite lower and upper bounds on the additive location bias
  `δ ∈ [shift_lower, shift_upper]` (may be asymmetric around zero, e.g. `(-0.15, +0.05)` to
  represent greater downside than upside risk).
- `variance_inflation >= 1.0`: multiplicative variance inflation factor `κ` (standard
  deviation scales by `√κ`, default `1.0`).
- `bounds = (lower, upper)`: physical support bounds (`lower < upper`, default
  `(-Inf, Inf)`) respected by all shifted-and-inflated distributions.
- `note`: optional ecological provenance note documenting the proxy-to-target rationale.

Apply to a distribution via [`apply_transfer_bias`](@ref) or directly construct a
`DecisionAnalysis.CredalSet` via [`transfer_to_credal_set`](@ref).
"""
struct ProxyTransferShift
    shift_lower::Float64
    shift_upper::Float64
    variance_inflation::Float64
    bounds::Tuple{Float64, Float64}
    note::String

    function ProxyTransferShift(
            shift_lower::Real,
            shift_upper::Real;
            variance_inflation::Real = 1.0,
            bounds::Tuple{Real, Real} = (-Inf, Inf),
            note::AbstractString = ""
        )
        sl = Float64(shift_lower)
        su = Float64(shift_upper)
        (isfinite(sl) && isfinite(su) && sl <= su) ||
            throw(
            QuantileOrderError(
                :transfer_shift, [sl, su],
                "shift_lower ($sl) must be finite and <= shift_upper ($su)"
            )
        )
        vi = Float64(variance_inflation)
        (isfinite(vi) && vi >= 1.0) ||
            throw(ArgumentError("variance_inflation must be finite and >= 1.0, got $variance_inflation"))
        lo = Float64(bounds[1])
        hi = Float64(bounds[2])
        (!isnan(lo) && !isnan(hi) && lo < hi) ||
            throw(
            QuantileOrderError(
                :bounds, [lo, hi],
                "bounds must satisfy lower < upper, got [$lo, $hi]"
            )
        )
        return new(sl, su, vi, (lo, hi), String(note))
    end
end

"""
    TransferBiasEnvelope

Immutable family of shifted-and-inflated target-taxon distributions produced by
[`apply_transfer_bias`](@ref).

Fields:
- `base::Distributions.UnivariateDistribution`: original proxy-taxon distribution.
- `shift::ProxyTransferShift`: transfer-bias specification.
- `shifts::Vector{Float64}`: grid of location shifts spanning
  `[shift.shift_lower, shift.shift_upper]`.
- `distributions::Vector{Distributions.UnivariateDistribution}`: shifted-and-inflated
  distribution at each shift in `shifts`.
- `lower::Distributions.UnivariateDistribution`: lower-extreme distribution at `shift_lower`.
- `central::Distributions.UnivariateDistribution`: central distribution at the midpoint
  shift `0.5 * (shift_lower + shift_upper)`.
- `upper::Distributions.UnivariateDistribution`: upper-extreme distribution at `shift_upper`.

Sample draws with [`sample_transfer_draws`](@ref) or discretise into a
`DecisionAnalysis.CredalSet` with [`transfer_to_credal_set`](@ref).
"""
struct TransferBiasEnvelope
    base::Distributions.UnivariateDistribution
    shift::ProxyTransferShift
    shifts::Vector{Float64}
    distributions::Vector{Distributions.UnivariateDistribution}
    lower::Distributions.UnivariateDistribution
    central::Distributions.UnivariateDistribution
    upper::Distributions.UnivariateDistribution
end

# ==============================================================================
# 2. Shift-and-Inflate Transformation, Envelope Construction & Sampling
# ==============================================================================

function _shift_and_inflate_dist(
        d::Distributions.UnivariateDistribution,
        delta::Float64,
        var_inf::Float64,
        lo::Float64,
        hi::Float64
    )
    μ = Float64(Statistics.mean(d))
    v = Float64(Statistics.var(d))
    (isfinite(μ) && isfinite(v) && v >= 0.0) ||
        throw(
        ElicitationFitError(
            :transfer,
            "base distribution must have finite mean and variance, got mean=$μ, var=$v"
        )
    )
    s = sqrt(var_inf)

    d_aff = if delta == 0.0 && var_inf == 1.0
        d
    elseif d isa Normal
        Normal(μ + delta, s * Float64(Distributions.std(d)))
    elseif d isa PERT
        a2 = μ + delta + s * (Float64(d.a) - μ)
        m2 = μ + delta + s * (Float64(d.m) - μ)
        b2 = μ + delta + s * (Float64(d.b) - μ)
        PERT(a2, m2, b2, Float64(d.λ))
    elseif d isa EmpiricalDiscrete
        vals2 = Float64[μ + delta + s * (x - μ) for x in d.values]
        EmpiricalDiscrete(vals2, d.probs)
    elseif d isa Distributions.ContinuousUnivariateDistribution
        (μ + delta - s * μ) + s * d
    else
        Normal(μ + delta, sqrt(max(var_inf * v, 1.0e-12)))
    end

    d_min = Float64(Distributions.minimum(d_aff))
    d_max = Float64(Distributions.maximum(d_aff))
    if d_min >= lo - 1.0e-15 && d_max <= hi + 1.0e-15
        return d_aff
    end

    # Bounds are active and the unconstrained affine transform extends beyond [lo, hi].
    if isfinite(lo) && isfinite(hi)
        span = hi - lo
        eps_m = 1.0e-4 * span
        μ_tgt = clamp(μ + delta, lo + eps_m, hi - eps_m)
        u_mean = (μ_tgt - lo) / span
        v_max = 0.9 * u_mean * (1.0 - u_mean)
        v_u = clamp((var_inf * v) / (span * span), 1.0e-12, v_max)
        conc = max(u_mean * (1.0 - u_mean) / v_u - 1.0, 1.0e-3)
        α = max(conc * u_mean, 1.0e-3)
        β = max(conc * (1.0 - u_mean), 1.0e-3)
        base_beta = Beta(α, β)
        return (lo == 0.0 && hi == 1.0) ? base_beta : lo + span * base_beta
    elseif isfinite(lo)
        sd_raw = sqrt(max(var_inf * v, 1.0e-12))
        μ_tgt = max(μ + delta, lo + 1.0e-4 * max(sd_raw, 1.0))
        m_pos = μ_tgt - lo
        v_tgt = max(var_inf * v, 1.0e-12)
        sh = max((m_pos * m_pos) / v_tgt, 1.0e-4)
        sc = v_tgt / m_pos
        g = Gamma(sh, sc)
        return lo == 0.0 ? g : lo + g
    else
        # Upper-bounded (-Inf, hi]
        sd_raw = sqrt(max(var_inf * v, 1.0e-12))
        μ_tgt = min(μ + delta, hi - 1.0e-4 * max(sd_raw, 1.0))
        return Distributions.truncated(Normal(μ_tgt, sd_raw), -Inf, hi)
    end
end

"""
    apply_transfer_bias(dist, shift::ProxyTransferShift; n_grid=5) -> TransferBiasEnvelope

Apply an asymmetric proxy-taxon [`ProxyTransferShift`](@ref) to `dist` (any
`Distributions.UnivariateDistribution`, [`FittedElicitation`](@ref), [`LinearPool`](@ref),
[`LogarithmicPool`](@ref), or [`MedianPool`](@ref)) across `n_grid >= 2` evenly spaced
location shifts spanning `[shift.shift_lower, shift.shift_upper]`.

Each grid distribution shifts the proxy mean by `δ` and inflates variance by
`shift.variance_inflation` while strictly respecting `shift.bounds`. Returns a
[`TransferBiasEnvelope`](@ref) carrying the `lower`, `central`, and `upper` distributions
plus the full grid for [`sample_transfer_draws`](@ref) and [`transfer_to_credal_set`](@ref).
"""
function apply_transfer_bias(
        dist,
        shift::ProxyTransferShift;
        n_grid::Integer = 5
    )
    ng = Int(n_grid)
    ng >= 2 || throw(ArgumentError("n_grid must be >= 2, got $n_grid"))
    base = _unwrap_dist(dist)
    lo, hi = shift.bounds

    shifts = collect(Float64, range(shift.shift_lower, shift.shift_upper; length = ng))
    dists = Vector{Distributions.UnivariateDistribution}(undef, ng)
    for i in 1:ng
        dists[i] = _shift_and_inflate_dist(
            base, shifts[i], shift.variance_inflation, lo, hi
        )
    end

    central_shift = 0.5 * (shift.shift_lower + shift.shift_upper)
    central_dist = if isodd(ng)
        dists[div(ng + 1, 2)]
    else
        _shift_and_inflate_dist(base, central_shift, shift.variance_inflation, lo, hi)
    end

    return TransferBiasEnvelope(
        base, shift, shifts, dists, dists[1], central_dist, dists[end]
    )
end

"""
    sample_transfer_draws(env::TransferBiasEnvelope, n=1000; mode=:mixture,
                          rng=Xoshiro(1))
    sample_transfer_draws(env::TransferBiasEnvelope; n=1000, mode=:mixture,
                          rng=Xoshiro(1))

Generate deterministic seeded Monte Carlo draws from a [`TransferBiasEnvelope`](@ref):

- `mode = :mixture` (default): returns a `Vector{Float64}` of length `n` drawn from the
  equal-weighted hierarchical mixture over `env.distributions`.
- `mode = :bounds`: returns `(; lower, central, upper)` where each field is a
  `Vector{Float64}` of `n` draws from `env.lower`, `env.central`, and `env.upper`.
- `mode = :grid`: returns an `n × length(env.distributions)` `Matrix{Float64}` with one
  column per shift grid point in `env.shifts`.
"""
function sample_transfer_draws(
        env::TransferBiasEnvelope,
        n::Integer;
        mode::Symbol = :mixture,
        rng::AbstractRNG = Xoshiro(1)
    )
    nd = Int(n)
    nd >= 1 || throw(ArgumentError("n must be >= 1, got $n"))
    mode in (:mixture, :bounds, :grid) ||
        throw(ArgumentError("mode must be :mixture, :bounds, or :grid, got :$mode"))

    G = length(env.distributions)
    if mode === :mixture
        out = Vector{Float64}(undef, nd)
        @inbounds for i in 1:nd
            idx = rand(rng, 1:G)
            out[i] = Float64(rand(rng, env.distributions[idx]))
        end
        return out
    elseif mode === :bounds
        lo_v = Float64[Float64(rand(rng, env.lower)) for _ in 1:nd]
        ce_v = Float64[Float64(rand(rng, env.central)) for _ in 1:nd]
        hi_v = Float64[Float64(rand(rng, env.upper)) for _ in 1:nd]
        return (; lower = lo_v, central = ce_v, upper = hi_v)
    else
        mat = Matrix{Float64}(undef, nd, G)
        for g in 1:G
            dg = env.distributions[g]
            @inbounds for i in 1:nd
                mat[i, g] = Float64(rand(rng, dg))
            end
        end
        return mat
    end
end

function sample_transfer_draws(
        env::TransferBiasEnvelope;
        n::Integer = 1000,
        mode::Symbol = :mixture,
        rng::AbstractRNG = Xoshiro(1)
    )
    return sample_transfer_draws(env, n; mode, rng)
end
