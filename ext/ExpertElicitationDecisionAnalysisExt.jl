module ExpertElicitationDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, AdditiveUtility, CredalSet, SampleBelief
using Distributions: Distributions
using EcologicalInterfaces: parameter_draws
using ExpertElicitation: ExpertElicitation, AHPGroupResult, AHPResult, ElicitedPrior,
                         FittedElicitation, LinearPool, LogarithmicPool, MCDAWeightResult,
                         MedianPool
using Random: AbstractRNG, Xoshiro

_unwrap(d::FittedElicitation) = d.distribution
_unwrap(d::Distributions.UnivariateDistribution) = d
function _unwrap(d)
    return throw(ArgumentError("expected a Distributions.UnivariateDistribution or FittedElicitation, got $(typeof(d))"))
end

function _discretise_dist(d::Distributions.UnivariateDistribution,
                          grid::Vector{Float64},
                          mode::Symbol,
                          absorb_tails::Bool)
    if mode === :cdf_bins
        S = length(grid) - 1
        p = Vector{Float64}(undef, S)
        for s in 1:S
            lo_cdf = (s == 1 && absorb_tails) ? 0.0 : Float64(Distributions.cdf(d, grid[s]))
            hi_cdf = (s == S && absorb_tails) ? 1.0 :
                     Float64(Distributions.cdf(d, grid[s + 1]))
            p[s] = max(0.0, hi_cdf - lo_cdf)
        end
    elseif mode === :midpoint_cdf
        S = length(grid)
        edges = Vector{Float64}(undef, S + 1)
        edges[1] = absorb_tails ? -Inf : grid[1] - 0.5 * (grid[2] - grid[1])
        for s in 1:(S - 1)
            edges[s + 1] = 0.5 * (grid[s] + grid[s + 1])
        end
        edges[S + 1] = absorb_tails ? Inf : grid[S] + 0.5 * (grid[S] - grid[S - 1])
        p = Vector{Float64}(undef, S)
        for s in 1:S
            lo_cdf = isinf(edges[s]) ? 0.0 : Float64(Distributions.cdf(d, edges[s]))
            hi_cdf = isinf(edges[s + 1]) ? 1.0 : Float64(Distributions.cdf(d, edges[s + 1]))
            p[s] = max(0.0, hi_cdf - lo_cdf)
        end
    elseif mode === :density
        p = Float64[max(0.0, Float64(Distributions.pdf(d, g))) for g in grid]
    else
        throw(ArgumentError("method must be :auto, :cdf_bins, :midpoint_cdf, or :density, got :$mode"))
    end
    total = sum(p)
    total > 0.0 ||
        throw(ArgumentError("discretised probability mass on grid is zero for distribution $d"))
    return p ./ total
end

function _experts_to_credal_set(dists::AbstractVector,
                                grid::AbstractVector{<:Real};
                                state_labels::Union{Nothing,AbstractVector}=nothing,
                                method::Symbol=:auto,
                                absorb_tails::Bool=true)
    isempty(dists) &&
        throw(ArgumentError("dists must contain at least 1 expert distribution"))
    g = Float64[Float64(x) for x in grid]
    length(g) >= 2 || throw(ArgumentError("grid must contain at least 2 points"))
    for i in 2:length(g)
        (isfinite(g[i - 1]) && isfinite(g[i]) && g[i] > g[i - 1]) ||
            throw(ArgumentError("grid must be finite and strictly increasing, got $g"))
    end

    mode = if method === :auto
        (state_labels !== nothing && length(state_labels) == length(g) - 1) ? :cdf_bins :
        :midpoint_cdf
    else
        method
    end

    n_states = mode === :cdf_bins ? length(g) - 1 : length(g)
    n_states >= 2 || throw(ArgumentError("credal state space must have at least 2 states"))
    labels = if state_labels === nothing
        Symbol[Symbol(:s, i) for i in 1:n_states]
    else
        length(state_labels) == n_states ||
            throw(ArgumentError("state_labels length ($(length(state_labels))) does not match $n_states discretised states for method=:$mode"))
        Symbol[Symbol(s) for s in state_labels]
    end

    points = Vector{Vector{Float64}}(undef, length(dists))
    for (i, d_raw) in enumerate(dists)
        points[i] = _discretise_dist(_unwrap(d_raw), g, mode, absorb_tails)
    end
    return CredalSet(labels, points)
end

function _elicited_sample_belief(src;
                                 n_draws::Integer=1000,
                                 parameter::Union{Symbol,AbstractString}=:theta,
                                 rng::AbstractRNG=Xoshiro(1))
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    draws = if src isa ElicitedPrior
        parameter_draws(src; n_draws=nd, rng)
    elseif src isa FittedElicitation
        parameter_draws(src; n_draws=nd,
                        parameter=(parameter === :theta ? src.variable : parameter), rng)
    elseif src isa Union{LinearPool,LogarithmicPool,MedianPool}
        parameter_draws(src; n_draws=nd, parameter, rng)
    elseif src isa Distributions.UnivariateDistribution
        vals = Float64[Float64(rand(rng, src)) for _ in 1:nd]
        NamedTuple{(Symbol(parameter),)}((vals,))
    elseif src isa AbstractVector{<:Pair}
        parameter_draws(ElicitedPrior(src...); n_draws=nd, rng)
    elseif src isa NamedTuple
        parameter_draws(ElicitedPrior(src); n_draws=nd, rng)
    else
        throw(ArgumentError("unsupported source type $(typeof(src)) for elicited_sample_belief"))
    end
    return SampleBelief(draws)
end

function _extract_mcda_weights(weights)
    if weights isa Union{AHPResult,AHPGroupResult,MCDAWeightResult}
        return weights.criteria, copy(weights.weights)
    elseif weights isa AbstractVector{<:Real}
        return nothing, Float64[Float64(w) for w in weights]
    else
        throw(ArgumentError("weights must be an AHPResult, AHPGroupResult, MCDAWeightResult, or numeric vector, got $(typeof(weights))"))
    end
end

function _elicited_additive_utility(weights, funcs; normalize::Bool=true)
    crit, w = _extract_mcda_weights(weights)
    isempty(w) && throw(ArgumentError("weights must be non-empty"))
    all(x -> isfinite(x) && x >= 0.0, w) ||
        throw(ArgumentError("weights must be finite and nonnegative"))
    if normalize
        s = sum(w)
        s > 0.0 || throw(ArgumentError("weights must sum to a positive value"))
        w = w ./ s
    end

    util_vec = if funcs isa AbstractDict
        crit === nothing &&
            throw(ArgumentError("Dict/NamedTuple `funcs` requires named weights (AHPResult, AHPGroupResult, or MCDAWeightResult)"))
        lookup = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(funcs))
        Any[haskey(lookup, c) ? lookup[c] :
            throw(ArgumentError("missing utility function for criterion :$c"))
            for c in crit]
    elseif funcs isa NamedTuple
        crit === nothing &&
            throw(ArgumentError("Dict/NamedTuple `funcs` requires named weights (AHPResult, AHPGroupResult, or MCDAWeightResult)"))
        Any[hasproperty(funcs, c) ? getproperty(funcs, c) :
            throw(ArgumentError("missing utility function for criterion :$c"))
            for c in crit]
    elseif funcs isa Union{Tuple,AbstractVector}
        length(funcs) == length(w) ||
            throw(ArgumentError("funcs length ($(length(funcs))) must equal weights length ($(length(w)))"))
        collect(Any, funcs)
    else
        throw(ArgumentError("funcs must be a Vector, Tuple, Dict, or NamedTuple of attribute utilities"))
    end

    return AdditiveUtility(util_vec; weights=w)
end

end # module ExpertElicitationDecisionAnalysisExt
