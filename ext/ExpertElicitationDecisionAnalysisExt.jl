module ExpertElicitationDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, AdditiveUtility, CredalSet, SampleBelief
using Distributions: Distributions
using EcologicalInterfaces: parameter_draws
using ExpertElicitation: ExpertElicitation, AHPGroupResult, AHPResult, ElicitedPrior,
                         FittedElicitation, LinearPool, LogarithmicPool, MCDAWeightResult,
                         MCModel, MCNode, MedianPool, mc_prob, ndunc, ndvar, nvariates
using Random: AbstractRNG, Xoshiro
using Statistics: Statistics, mean, median, std, var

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

function _validate_grid(grid::AbstractVector{<:Real})
    g = Float64[Float64(x) for x in grid]
    length(g) >= 2 || throw(ArgumentError("grid must contain at least 2 points"))
    for i in 2:length(g)
        (isfinite(g[i - 1]) && isfinite(g[i]) && g[i] > g[i - 1]) ||
            throw(ArgumentError("grid must be finite and strictly increasing, got $g"))
    end
    return g
end

function _compose_factor_labels(factor_labels::Vector{Vector{Symbol}})
    K = length(factor_labels)
    dims = Tuple(length(v) for v in factor_labels)
    n_tot = prod(dims)
    labels = Vector{Symbol}(undef, n_tot)
    idx = 0
    for ci in CartesianIndices(dims)
        idx += 1
        labels[idx] = Symbol(join((String(factor_labels[k][ci[k]]) for k in 1:K), "_"))
    end
    allunique(labels) && return labels
    idx = 0
    for ci in CartesianIndices(dims)
        idx += 1
        labels[idx] = Symbol(join((String(factor_labels[k][ci[k]]) for k in 1:K), "|"))
    end
    return labels
end

function _experts_to_credal_set(dists::AbstractVector,
                                grid::AbstractVector{<:Real};
                                state_labels::Union{Nothing,AbstractVector}=nothing,
                                method::Symbol=:auto,
                                absorb_tails::Bool=true)
    isempty(dists) &&
        throw(ArgumentError("dists must contain at least 1 expert distribution"))
    g = _validate_grid(grid)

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

function _experts_to_credal_set(marginals::NamedTuple,
                                grids::NamedTuple;
                                state_labels::Union{Nothing,AbstractVector,NamedTuple}=nothing,
                                method::Symbol=:auto,
                                absorb_tails::Bool=true)
    fkeys = keys(marginals)
    K = length(fkeys)
    K >= 1 || throw(ArgumentError("marginals must contain at least 1 factor"))
    for k in fkeys
        hasproperty(grids, k) ||
            throw(ArgumentError("grids is missing factor :$k present in marginals"))
    end
    for k in keys(grids)
        hasproperty(marginals, k) ||
            throw(ArgumentError("grids contains unexpected factor :$k not present in marginals"))
    end

    # Validate expert marginal vectors and shared expert count E.
    E = -1
    marginal_vecs = Vector{AbstractVector}(undef, K)
    gs = Vector{Vector{Float64}}(undef, K)
    for (idx_k, k) in enumerate(fkeys)
        mv = getproperty(marginals, k)
        mv isa AbstractVector ||
            throw(ArgumentError("marginals.$k must be a vector of expert distributions, got $(typeof(mv))"))
        isempty(mv) &&
            throw(ArgumentError("marginals.$k must contain at least 1 expert distribution"))
        if E == -1
            E = length(mv)
        elseif length(mv) != E
            throw(ArgumentError("all factors in marginals must have the same number of experts; factor :$k has $(length(mv)), expected $E"))
        end
        marginal_vecs[idx_k] = mv
        gv = getproperty(grids, k)
        gv isa AbstractVector{<:Real} ||
            throw(ArgumentError("grids.$k must be a numeric vector, got $(typeof(gv))"))
        gs[idx_k] = _validate_grid(gv)
    end

    # Determine per-factor discretisation modes and joint composite state labels.
    modes = Vector{Symbol}(undef, K)
    n_per_factor = Vector{Int}(undef, K)
    labels = Vector{Symbol}()

    if state_labels isa NamedTuple
        for k in fkeys
            hasproperty(state_labels, k) ||
                throw(ArgumentError("state_labels is missing factor :$k"))
        end
        for k in keys(state_labels)
            hasproperty(marginals, k) ||
                throw(ArgumentError("state_labels contains unexpected factor :$k"))
        end
        factor_labels = Vector{Vector{Symbol}}(undef, K)
        for (idx_k, k) in enumerate(fkeys)
            sl_raw = getproperty(state_labels, k)
            sl_raw isa AbstractVector ||
                throw(ArgumentError("state_labels.$k must be a vector of labels"))
            sl = Symbol[Symbol(s) for s in sl_raw]
            allunique(sl) ||
                throw(ArgumentError("state_labels.$k must contain distinct labels"))
            gk = gs[idx_k]
            mk = if method === :auto
                length(sl) == length(gk) - 1 ? :cdf_bins : :midpoint_cdf
            else
                method
            end
            nk = mk === :cdf_bins ? length(gk) - 1 : length(gk)
            length(sl) == nk ||
                throw(ArgumentError("state_labels.$k length ($(length(sl))) does not match $nk discretised states for method=:$mk"))
            modes[idx_k] = mk
            n_per_factor[idx_k] = nk
            factor_labels[idx_k] = sl
        end
        labels = _compose_factor_labels(factor_labels)
    elseif state_labels isa AbstractVector
        if method === :auto
            n_bins = prod(length(g) - 1 for g in gs)
            n_mids = prod(length(g) for g in gs)
            chosen_mode = if length(state_labels) == n_bins
                :cdf_bins
            elseif length(state_labels) == n_mids
                :midpoint_cdf
            else
                throw(ArgumentError("state_labels length ($(length(state_labels))) matches neither bin-edge product count ($n_bins) nor midpoint product count ($n_mids)"))
            end
            for idx_k in 1:K
                modes[idx_k] = chosen_mode
                n_per_factor[idx_k] = chosen_mode === :cdf_bins ? length(gs[idx_k]) - 1 :
                                      length(gs[idx_k])
            end
        else
            for idx_k in 1:K
                modes[idx_k] = method
                n_per_factor[idx_k] = method === :cdf_bins ? length(gs[idx_k]) - 1 :
                                      length(gs[idx_k])
            end
            n_tot = prod(n_per_factor)
            length(state_labels) == n_tot ||
                throw(ArgumentError("state_labels length ($(length(state_labels))) does not match $n_tot discretised joint states for method=:$method"))
        end
        labels = Symbol[Symbol(s) for s in state_labels]
    else
        # state_labels === nothing
        factor_labels = Vector{Vector{Symbol}}(undef, K)
        for (idx_k, k) in enumerate(fkeys)
            mk = method === :auto ? :midpoint_cdf : method
            nk = mk === :cdf_bins ? length(gs[idx_k]) - 1 : length(gs[idx_k])
            modes[idx_k] = mk
            n_per_factor[idx_k] = nk
            factor_labels[idx_k] = Symbol[Symbol(k, i) for i in 1:nk]
        end
        labels = _compose_factor_labels(factor_labels)
    end

    dims = Tuple(n_per_factor)
    n_joint = prod(dims)
    n_joint >= 2 || throw(ArgumentError("credal state space must have at least 2 states"))

    # Discretise each factor for each expert and form exact Cartesian-product probabilities
    # in Julia column-major order (first factor varies fastest).
    disc = Matrix{Vector{Float64}}(undef, E, K)
    for idx_k in 1:K
        mv = marginal_vecs[idx_k]
        gk = gs[idx_k]
        mk = modes[idx_k]
        for e in 1:E
            disc[e, idx_k] = _discretise_dist(_unwrap(mv[e]), gk, mk, absorb_tails)
        end
    end

    points = Vector{Vector{Float64}}(undef, E)
    for e in 1:E
        joint = Vector{Float64}(undef, n_joint)
        lin = 0
        for ci in CartesianIndices(dims)
            lin += 1
            val = 1.0
            for idx_k in 1:K
                val *= disc[e, idx_k][ci[idx_k]]
            end
            joint[lin] = val
        end
        tot = sum(joint)
        tot > 0.0 ||
            throw(ArgumentError("joint product probability mass is zero for expert $e"))
        points[e] = joint ./ tot
    end
    return CredalSet(labels, points)
end

function _experts_to_credal_set(experts::AbstractVector{<:NamedTuple},
                                grids::NamedTuple;
                                state_labels::Union{Nothing,AbstractVector,NamedTuple}=nothing,
                                method::Symbol=:auto,
                                absorb_tails::Bool=true)
    isempty(experts) &&
        throw(ArgumentError("experts must contain at least 1 expert NamedTuple"))
    fkeys = keys(experts[1])
    isempty(fkeys) &&
        throw(ArgumentError("expert NamedTuples must contain at least 1 factor"))
    for (e_idx, ent) in enumerate(experts)
        (length(ent) == length(fkeys) && all(k -> hasproperty(ent, k), fkeys)) ||
            throw(ArgumentError("expert $e_idx has keys $(keys(ent)), expected $fkeys"))
    end
    cols = Tuple(Any[getproperty(ent, k) for ent in experts] for k in fkeys)
    marginals = NamedTuple{fkeys}(cols)
    return _experts_to_credal_set(marginals, grids; state_labels, method, absorb_tails)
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

function _collapse_mc_node_to_u(node::MCNode, nsu_target::Int, stat::Symbol,
                                prob::Union{Nothing,Float64},
                                threshold::Union{Nothing,Float64}, direction::Symbol,
                                variate::Int, apply_threshold_to_u::Bool)
    (1 <= variate <= nvariates(node)) ||
        throw(ArgumentError("variate must lie in 1:$(nvariates(node)), got $variate"))
    sv = ndvar(node)
    su = ndunc(node)
    raw_u = if threshold !== nothing && (sv > 1 || apply_threshold_to_u)
        mc_prob(node, threshold; direction, variate).draws
    else
        vals = Vector{Float64}(undef, su)
        for u in 1:su
            if sv == 1
                vals[u] = if stat === :sd || stat === :var
                    0.0
                else
                    Float64(node.data[1, u, variate])
                end
            else
                col = Float64[Float64(node.data[i, u, variate]) for i in 1:sv]
                vals[u] = if prob !== nothing
                    Float64(Statistics.quantile(col, prob))
                elseif stat === :mean
                    mean(col)
                elseif stat === :median
                    median(col)
                elseif stat === :sd
                    std(col)
                elseif stat === :var
                    var(col)
                elseif stat === :min
                    minimum(col)
                elseif stat === :max
                    maximum(col)
                else
                    throw(ArgumentError("stat must be :mean, :median, :sd, :var, :min, or :max, got :$stat"))
                end
            end
        end
        vals
    end
    return su == nsu_target ? raw_u : fill(raw_u[1], nsu_target)
end

function _mc_to_sample_belief(model::MCModel;
                              inputs::Union{Nothing,AbstractVector}=nothing,
                              stat::Symbol=:mean,
                              prob::Union{Nothing,Real}=nothing,
                              threshold::Union{Nothing,Real}=nothing,
                              direction::Symbol=:gt,
                              variate::Integer=1)
    stat in (:mean, :median, :sd, :var, :min, :max) ||
        throw(ArgumentError("stat must be :mean, :median, :sd, :var, :min, or :max, got :$stat"))
    p_val = if prob === nothing
        nothing
    else
        pf = Float64(prob)
        (isfinite(pf) && 0.0 <= pf <= 1.0) ||
            throw(ArgumentError("prob must lie in [0, 1], got $prob"))
        pf
    end
    t_val = if threshold === nothing
        nothing
    else
        tf = Float64(threshold)
        isfinite(tf) || throw(ArgumentError("threshold must be finite, got $threshold"))
        tf
    end

    names = if inputs === nothing
        keys(model)
    else
        isempty(inputs) && throw(ArgumentError("inputs must be non-empty"))
        ns = Symbol[Symbol(x) for x in inputs]
        for s in ns
            haskey(model, s) || throw(KeyError(s))
        end
        ns
    end
    nsu = ndunc(model)
    vi = Int(variate)
    cols = Tuple(_collapse_mc_node_to_u(model[s], nsu, stat, p_val, t_val, direction, vi,
                                        false) for s in names)
    return SampleBelief(NamedTuple{Tuple(names)}(cols))
end

function _mc_to_sample_belief(node::MCNode;
                              name::Union{Symbol,AbstractString}=:theta,
                              stat::Symbol=:mean,
                              prob::Union{Nothing,Real}=nothing,
                              threshold::Union{Nothing,Real}=nothing,
                              direction::Symbol=:gt,
                              variate::Integer=1)
    stat in (:mean, :median, :sd, :var, :min, :max) ||
        throw(ArgumentError("stat must be :mean, :median, :sd, :var, :min, or :max, got :$stat"))
    p_val = if prob === nothing
        nothing
    else
        pf = Float64(prob)
        (isfinite(pf) && 0.0 <= pf <= 1.0) ||
            throw(ArgumentError("prob must lie in [0, 1], got $prob"))
        pf
    end
    t_val = if threshold === nothing
        nothing
    else
        tf = Float64(threshold)
        isfinite(tf) || throw(ArgumentError("threshold must be finite, got $threshold"))
        tf
    end
    col = _collapse_mc_node_to_u(node, ndunc(node), stat, p_val, t_val, direction,
                                 Int(variate), true)
    return SampleBelief(NamedTuple{(Symbol(name),)}((col,)))
end

end # module ExpertElicitationDecisionAnalysisExt
