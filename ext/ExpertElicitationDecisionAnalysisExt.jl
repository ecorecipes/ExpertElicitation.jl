module ExpertElicitationDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, AbstractRegression, AbstractStudyDesign,
    AdditiveUtility, ChanceGuardrail, CredalSet, DecisionProblem, FiniteBelief,
    GaussianApproximation, ImportanceSampling, PayoffTable, SampleAverage, SampleBelief,
    SummaryStatistics, enbs, evpi, evppi, evsi, guardrail_audit, state_labels
using Distributions: Distributions
using EcologicalInterfaces: parameter_draws
using ExpertElicitation: ExpertElicitation, AHPGroupResult, AHPResult, ElicitedPrior,
    FittedElicitation, LinearPool, LogarithmicPool, MCDAWeightResult, MCModel, MCNode,
    MCSensitivityVOI, MedianPool, ProxyTransferShift, TransferBiasEnvelope,
    _PriorityInversion, _SensVOIRow, apply_transfer_bias, mc_prob, ndunc, ndvar, nvariates,
    tornado_uncertainty, tornado_variability
using Random: AbstractRNG, Xoshiro
using Statistics: Statistics, mean, median, std, var

_unwrap(d::FittedElicitation) = d.distribution
_unwrap(d::Distributions.UnivariateDistribution) = d
function _unwrap(d)
    return throw(ArgumentError("expected a Distributions.UnivariateDistribution or FittedElicitation, got $(typeof(d))"))
end

function _discretise_dist(
        d::Distributions.UnivariateDistribution,
        grid::Vector{Float64},
        mode::Symbol,
        absorb_tails::Bool
    )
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

function _experts_to_credal_set(
        dists::AbstractVector,
        grid::AbstractVector{<:Real};
        state_labels::Union{Nothing, AbstractVector} = nothing,
        method::Symbol = :auto,
        absorb_tails::Bool = true
    )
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

function _experts_to_credal_set(
        marginals::NamedTuple,
        grids::NamedTuple;
        state_labels::Union{Nothing, AbstractVector, NamedTuple} = nothing,
        method::Symbol = :auto,
        absorb_tails::Bool = true
    )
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

function _experts_to_credal_set(
        experts::AbstractVector{<:NamedTuple},
        grids::NamedTuple;
        state_labels::Union{Nothing, AbstractVector, NamedTuple} = nothing,
        method::Symbol = :auto,
        absorb_tails::Bool = true
    )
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

function _elicited_sample_belief(
        src;
        n_draws::Integer = 1000,
        parameter::Union{Symbol, AbstractString} = :theta,
        rng::AbstractRNG = Xoshiro(1)
    )
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    draws = if src isa ElicitedPrior
        parameter_draws(src; n_draws = nd, rng)
    elseif src isa FittedElicitation
        parameter_draws(
            src; n_draws = nd,
            parameter = (parameter === :theta ? src.variable : parameter), rng
        )
    elseif src isa Union{LinearPool, LogarithmicPool, MedianPool}
        parameter_draws(src; n_draws = nd, parameter, rng)
    elseif src isa Distributions.UnivariateDistribution
        vals = Float64[Float64(rand(rng, src)) for _ in 1:nd]
        NamedTuple{(Symbol(parameter),)}((vals,))
    elseif src isa AbstractVector{<:Pair}
        parameter_draws(ElicitedPrior(src...); n_draws = nd, rng)
    elseif src isa NamedTuple
        parameter_draws(ElicitedPrior(src); n_draws = nd, rng)
    else
        throw(ArgumentError("unsupported source type $(typeof(src)) for elicited_sample_belief"))
    end
    return SampleBelief(draws)
end

function _extract_mcda_weights(weights)
    if weights isa Union{AHPResult, AHPGroupResult, MCDAWeightResult}
        return weights.criteria, copy(weights.weights)
    elseif weights isa AbstractVector{<:Real}
        return nothing, Float64[Float64(w) for w in weights]
    else
        throw(ArgumentError("weights must be an AHPResult, AHPGroupResult, MCDAWeightResult, or numeric vector, got $(typeof(weights))"))
    end
end

function _elicited_additive_utility(weights, funcs; normalize::Bool = true)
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
        lookup = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in pairs(funcs))
        Any[
            haskey(lookup, c) ? lookup[c] :
                throw(ArgumentError("missing utility function for criterion :$c"))
                for c in crit
        ]
    elseif funcs isa NamedTuple
        crit === nothing &&
            throw(ArgumentError("Dict/NamedTuple `funcs` requires named weights (AHPResult, AHPGroupResult, or MCDAWeightResult)"))
        Any[
            hasproperty(funcs, c) ? getproperty(funcs, c) :
                throw(ArgumentError("missing utility function for criterion :$c"))
                for c in crit
        ]
    elseif funcs isa Union{Tuple, AbstractVector}
        length(funcs) == length(w) ||
            throw(ArgumentError("funcs length ($(length(funcs))) must equal weights length ($(length(w)))"))
        collect(Any, funcs)
    else
        throw(ArgumentError("funcs must be a Vector, Tuple, Dict, or NamedTuple of attribute utilities"))
    end

    return AdditiveUtility(util_vec; weights = w)
end

function _collapse_mc_node_to_u(
        node::MCNode, nsu_target::Int, stat::Symbol,
        prob::Union{Nothing, Float64},
        threshold::Union{Nothing, Float64}, direction::Symbol,
        variate::Int, apply_threshold_to_u::Bool
    )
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

function _mc_to_sample_belief(
        model::MCModel;
        inputs::Union{Nothing, AbstractVector} = nothing,
        stat::Symbol = :mean,
        prob::Union{Nothing, Real} = nothing,
        threshold::Union{Nothing, Real} = nothing,
        direction::Symbol = :gt,
        variate::Integer = 1
    )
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
    cols = Tuple(
        _collapse_mc_node_to_u(
            model[s], nsu, stat, p_val, t_val, direction, vi,
            false
        ) for s in names
    )
    return SampleBelief(NamedTuple{Tuple(names)}(cols))
end

function _mc_to_sample_belief(
        node::MCNode;
        name::Union{Symbol, AbstractString} = :theta,
        stat::Symbol = :mean,
        prob::Union{Nothing, Real} = nothing,
        threshold::Union{Nothing, Real} = nothing,
        direction::Symbol = :gt,
        variate::Integer = 1
    )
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
    col = _collapse_mc_node_to_u(
        node, ndunc(node), stat, p_val, t_val, direction,
        Int(variate), true
    )
    return SampleBelief(NamedTuple{(Symbol(name),)}((col,)))
end

function _transfer_to_credal_set(
        env::TransferBiasEnvelope,
        grid::AbstractVector{<:Real};
        state_labels::Union{Nothing, AbstractVector} = nothing,
        method::Symbol = :auto,
        absorb_tails::Bool = true
    )
    return _experts_to_credal_set(
        env.distributions, grid; state_labels, method, absorb_tails
    )
end

function _transfer_to_credal_set(
        dist,
        shift::ProxyTransferShift,
        grid::AbstractVector{<:Real};
        n_grid::Integer = 5,
        state_labels::Union{Nothing, AbstractVector} = nothing,
        method::Symbol = :auto,
        absorb_tails::Bool = true
    )
    env = apply_transfer_bias(dist, shift; n_grid)
    return _transfer_to_credal_set(env, grid; state_labels, method, absorb_tails)
end

function _infer_shared_nsu(nodes::AbstractVector{MCNode})
    nsu = 1
    for nd in nodes
        su = ndunc(nd)
        if su > 1
            if nsu == 1
                nsu = su
            elseif nsu != su
                throw(DimensionMismatch("incompatible epistemic uncertainty dimensions ($nsu vs $su)"))
            end
        end
    end
    return nsu
end

function _collect_named_nodes(nt::NamedTuple, label::AbstractString)
    isempty(nt) && throw(ArgumentError("$label must contain at least 1 named MCNode"))
    ks = collect(Symbol, keys(nt))
    nds = Vector{MCNode}(undef, length(ks))
    for i in eachindex(ks)
        v = getproperty(nt, ks[i])
        v isa MCNode ||
            throw(ArgumentError("$label.$(ks[i]) must be an MCNode, got $(typeof(v))"))
        nds[i] = v
    end
    return ks, nds
end

function _mc_decision_problem(
        mc_outcomes::NamedTuple,
        u_nodes::NamedTuple;
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        variate::Integer = 1
    )
    vi = Int(variate)
    actions, out_nodes = _collect_named_nodes(mc_outcomes, "mc_outcomes")
    u_keys, u_node_vec = _collect_named_nodes(u_nodes, "u_nodes")

    all_nodes = vcat(out_nodes, u_node_vec)
    nsu = _infer_shared_nsu(all_nodes)
    for nd in all_nodes
        (1 <= vi <= nvariates(nd)) ||
            throw(ArgumentError("variate must lie in 1:$(nvariates(nd)), got $variate"))
    end

    na = length(actions)
    eu_mat = Matrix{Float64}(undef, na, nsu)
    all_multi_v = all(nd -> ndvar(nd) >= 2, out_nodes)
    se_mat = all_multi_v ? Matrix{Float64}(undef, na, nsu) : nothing
    rep_mat = all_multi_v ? Matrix{Int}(undef, na, nsu) : nothing

    for a in 1:na
        nd = out_nodes[a]
        sv = ndvar(nd)
        su = ndunc(nd)
        for u in 1:nsu
            ju = su == 1 ? 1 : u
            if sv == 1
                eu_mat[a, u] = Float64(nd.data[1, ju, vi])
            else
                col = Float64[Float64(nd.data[i, ju, vi]) for i in 1:sv]
                eu_mat[a, u] = mean(col)
                if se_mat !== nothing && rep_mat !== nothing
                    se_mat[a, u] = std(col) / sqrt(Float64(sv))
                    rep_mat[a, u] = sv
                end
            end
        end
    end

    u_cols = Tuple(
        _collapse_mc_node_to_u(u_node_vec[k], nsu, :mean, nothing, nothing, :gt, vi, false)
            for k in eachindex(u_keys)
    )
    belief = SampleBelief(NamedTuple{Tuple(u_keys)}(u_cols))
    payoff = PayoffTable(
        actions, state_labels(belief), eu_mat;
        standard_errors = se_mat, replicates = rep_mat
    )
    problem = DecisionProblem(payoff, belief; baseline)
    return (; problem, belief, expected_utilities_by_u = eu_mat)
end

function _mc_guardrail_audit(
        mc_obs::NamedTuple,
        mc_resilience::NamedTuple,
        thresholds::NamedTuple,
        min_probs::NamedTuple;
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        lim::AbstractVector{<:Real} = [0.025, 0.975],
        variate::Integer = 1,
        optimizer = nothing
    )
    vi = Int(variate)
    actions, obs_nodes = _collect_named_nodes(mc_obs, "mc_obs")
    isempty(mc_resilience) &&
        throw(ArgumentError("mc_resilience must contain at least 1 guardrail or action node"))

    res_vals = collect(values(mc_resilience))
    gnames = Symbol[]
    res_groups = Vector{Vector{MCNode}}()

    if all(v -> v isa NamedTuple, res_vals)
        gnames = collect(Symbol, keys(mc_resilience))
        for g in gnames
            hasproperty(thresholds, g) ||
                throw(ArgumentError("thresholds is missing guardrail :$g"))
            hasproperty(min_probs, g) ||
                throw(ArgumentError("min_probs is missing guardrail :$g"))
        end
        for k in keys(thresholds)
            hasproperty(mc_resilience, k) ||
                throw(ArgumentError("thresholds contains unknown guardrail :$k"))
        end
        for k in keys(min_probs)
            hasproperty(mc_resilience, k) ||
                throw(ArgumentError("min_probs contains unknown guardrail :$k"))
        end
        for g in gnames
            sub = getproperty(mc_resilience, g)::NamedTuple
            length(sub) == length(actions) ||
                throw(ArgumentError("mc_resilience.$g must have the same actions as mc_obs ($actions)"))
            g_nodes = Vector{MCNode}(undef, length(actions))
            for (ai, act) in enumerate(actions)
                hasproperty(sub, act) ||
                    throw(ArgumentError("mc_resilience.$g is missing action :$act"))
                nd = getproperty(sub, act)
                nd isa MCNode ||
                    throw(ArgumentError("mc_resilience.$g.$act must be an MCNode, got $(typeof(nd))"))
                g_nodes[ai] = nd
            end
            push!(res_groups, g_nodes)
        end
    elseif all(v -> v isa MCNode, res_vals)
        length(mc_resilience) == length(actions) ||
            throw(ArgumentError("flat mc_resilience must have the same actions as mc_obs ($actions)"))
        (length(thresholds) == 1 && length(min_probs) == 1 && keys(thresholds) == keys(min_probs)) ||
            throw(ArgumentError("flat action-keyed mc_resilience requires single-entry thresholds and min_probs with matching guardrail name"))
        gnames = Symbol[first(keys(thresholds))]
        g_nodes = Vector{MCNode}(undef, length(actions))
        for (ai, act) in enumerate(actions)
            hasproperty(mc_resilience, act) ||
                throw(ArgumentError("mc_resilience is missing action :$act"))
            g_nodes[ai] = getproperty(mc_resilience, act)::MCNode
        end
        push!(res_groups, g_nodes)
    else
        throw(ArgumentError("mc_resilience must be a NamedTuple of action-keyed NamedTuples of MCNodes or a flat action-keyed NamedTuple of MCNodes"))
    end

    all_nodes = copy(obs_nodes)
    for grp in res_groups
        append!(all_nodes, grp)
    end
    nsu = _infer_shared_nsu(all_nodes)
    for nd in all_nodes
        (1 <= vi <= nvariates(nd)) ||
            throw(ArgumentError("variate must lie in 1:$(nvariates(nd)), got $variate"))
    end

    na = length(actions)
    states = Symbol[Symbol(:s, u) for u in 1:nsu]
    probs = fill(1.0 / nsu, nsu)
    belief = FiniteBelief(states, probs)

    Q_obs = Matrix{Float64}(undef, na, nsu)
    for a in 1:na
        nd = obs_nodes[a]
        sv = ndvar(nd)
        su = ndunc(nd)
        for u in 1:nsu
            ju = su == 1 ? 1 : u
            s_acc = 0.0
            @inbounds for i in 1:sv
                s_acc += Float64(nd.data[i, ju, vi])
            end
            Q_obs[a, u] = s_acc / sv
        end
    end
    primary_payoff = PayoffTable(actions, states, Q_obs)
    problem = DecisionProblem(primary_payoff, belief; baseline)

    m = length(gnames)
    guardrails = Vector{ChanceGuardrail{Float64}}(undef, m)
    env_per_group = Vector{NamedTuple}(undef, m)
    act_tuple = Tuple(actions)

    for k in 1:m
        g = gnames[k]
        τ = Float64(getproperty(thresholds, g))
        c = Float64(getproperty(min_probs, g))
        grp = res_groups[k]
        R_mat = Matrix{Float64}(undef, na, nsu)
        act_envs = Vector{Any}(undef, na)
        for a in 1:na
            nd = grp[a]
            sv = ndvar(nd)
            su = ndunc(nd)
            for u in 1:nsu
                ju = su == 1 ? 1 : u
                s_acc = 0.0
                @inbounds for i in 1:sv
                    s_acc += Float64(nd.data[i, ju, vi])
                end
                R_mat[a, u] = s_acc / sv
            end
            act_envs[a] = mc_prob(nd, τ; direction = :lt, lim, variate = vi)
        end
        guardrails[k] = ChanceGuardrail(g, PayoffTable(actions, states, R_mat), τ, c)
        env_per_group[k] = NamedTuple{act_tuple}(Tuple(act_envs))
    end

    failure_envelopes = NamedTuple{Tuple(gnames)}(Tuple(env_per_group))
    audit = guardrail_audit(problem, guardrails; baseline, optimizer)
    return (; audit, problem, guardrails, failure_envelopes)
end

function _mc_evsi(
        mc_outcomes::NamedTuple,
        u_nodes::NamedTuple,
        design;
        method = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        rng::AbstractRNG = Xoshiro(2026),
        cost::Real = 0.0,
        population::Real = 1.0,
        datasets::Union{Nothing, Integer} = nothing,
        variate::Integer = 1
    )
    dp = _mc_decision_problem(mc_outcomes, u_nodes; baseline, variate)
    seed = Int(mod(rand(rng, UInt64), UInt64(typemax(Int) - 1)) + UInt64(1))

    study = if design isa Union{ImportanceSampling, SummaryStatistics, GaussianApproximation}
        design
    elseif design isa AbstractStudyDesign
        if method === nothing || method === :importance_sampling ||
                method === ImportanceSampling
            ImportanceSampling(dp.belief, design; seed, datasets)
        elseif method === :summary_statistics || method === SummaryStatistics
            SummaryStatistics(dp.belief, design; seed)
        elseif method isa AbstractRegression
            SummaryStatistics(dp.belief, design; seed, regression = method)
        else
            throw(ArgumentError("method must be nothing, :importance_sampling, :summary_statistics, or a DecisionAnalysis.AbstractRegression, got $(repr(method))"))
        end
    else
        throw(ArgumentError("design must be a DecisionAnalysis.AbstractStudyDesign, ImportanceSampling, SummaryStatistics, or GaussianApproximation, got $(typeof(design))"))
    end

    evsi_est = evsi(dp.problem, study; seed)
    enbs_est = enbs(evsi_est; cost, population)
    evpi_est = evpi(dp.problem, SampleAverage(); seed)
    return (;
        evsi = evsi_est,
        enbs = enbs_est,
        evpi = evpi_est,
        problem = dp.problem,
        belief = dp.belief,
        study = study,
        cost = Float64(cost),
        population = Float64(population),
    )
end

function _mc_sensitivity_vs_voi(
        mc_outcomes::NamedTuple,
        v_nodes::NamedTuple,
        u_nodes::NamedTuple;
        focal_action::Union{Symbol, AbstractString} = first(keys(mc_outcomes)),
        method = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        lim::AbstractVector{<:Real} = [0.025, 0.975],
        variate::Integer = 1
    )
    focal_sym = Symbol(focal_action)
    hasproperty(mc_outcomes, focal_sym) ||
        throw(ArgumentError("focal_action :$focal_sym is not among mc_outcomes actions $(collect(keys(mc_outcomes)))"))

    u_keys, u_node_vec = _collect_named_nodes(u_nodes, "u_nodes")
    v_keys = collect(Symbol, keys(v_nodes))
    v_node_vec = Vector{MCNode}(undef, length(v_keys))
    u_set = Set{Symbol}(u_keys)
    for i in eachindex(v_keys)
        vk = v_keys[i]
        vk in u_set &&
            throw(ArgumentError("parameter :$vk appears in both v_nodes and u_nodes"))
        nd = getproperty(v_nodes, vk)
        nd isa MCNode ||
            throw(ArgumentError("v_nodes.$vk must be an MCNode, got $(typeof(nd))"))
        (nd.type === :V || nd.type === :VU) ||
            throw(ArgumentError("v_nodes.$vk must be a :V or :VU node, got :$(nd.type)"))
        v_node_vec[i] = nd
    end
    for i in eachindex(u_keys)
        nd = u_node_vec[i]
        (nd.type === :U || nd.type === :VU) ||
            throw(ArgumentError("u_nodes.$(u_keys[i]) must be a :U or :VU node, got :$(nd.type)"))
    end

    dp = _mc_decision_problem(mc_outcomes, u_nodes; baseline, variate)
    evpi_est = evpi(dp.problem, SampleAverage())
    evpi_val = max(0.0, Float64(evpi_est.value))

    focal_nd = getproperty(mc_outcomes, focal_sym)::MCNode
    out_key = :__mc_focal_outcome__

    tornado_v = if isempty(v_keys)
        nothing
    else
        mv_names = vcat(v_keys, Symbol[out_key])
        mv_nodes = vcat(v_node_vec, MCNode[focal_nd])
        model_v = MCModel(mv_names, mv_nodes)
        tornado_variability(model_v, out_key; inputs = v_keys, method = :spearman, lim)
    end

    mu_names = vcat(u_keys, Symbol[out_key])
    mu_nodes = vcat(u_node_vec, MCNode[focal_nd])
    model_u = MCModel(mu_names, mu_nodes)
    tornado_u = tornado_uncertainty(
        model_u, out_key; inputs = u_keys, probs = Float64[],
        include_mean = true, method = :spearman
    )

    # Index tornado correlations by parameter name
    v_idx_map = Dict{Symbol, Int}()
    if tornado_v !== nothing
        for (i, nm) in enumerate(tornado_v.inputs)
            v_idx_map[nm] = i
        end
    end
    u_idx_map = Dict{Symbol, Int}()
    for (i, nm) in enumerate(tornado_u.inputs)
        u_idx_map[nm] = i
    end

    n_tot = length(v_keys) + length(u_keys)
    params = Vector{Symbol}(undef, n_tot)
    dims = Vector{Symbol}(undef, n_tot)
    r_vals = Vector{Float64}(undef, n_tot)
    r_lo = Vector{Float64}(undef, n_tot)
    r_hi = Vector{Float64}(undef, n_tot)
    evppis = Vector{Float64}(undef, n_tot)
    evppi_ses = Vector{Float64}(undef, n_tot)
    shares = Vector{Float64}(undef, n_tot)

    pos = 0
    if tornado_v !== nothing
        for vk in v_keys
            pos += 1
            ti = v_idx_map[vk]
            params[pos] = vk
            dims[pos] = :V
            r_vals[pos] = tornado_v.median[ti]
            r_lo[pos] = tornado_v.lower[ti]
            r_hi[pos] = tornado_v.upper[ti]
            evppis[pos] = 0.0
            evppi_ses[pos] = 0.0
            shares[pos] = 0.0
        end
    end

    used_method = :auto
    for uk in u_keys
        pos += 1
        ti = u_idx_map[uk]
        r_u = tornado_u.correlations[ti, 1]
        e_u = method === nothing ? evppi(dp.problem, uk) : evppi(dp.problem, uk, method)
        used_method = e_u.method
        ev_v = max(0.0, Float64(e_u.value))
        params[pos] = uk
        dims[pos] = :U
        r_vals[pos] = r_u
        r_lo[pos] = r_u
        r_hi[pos] = r_u
        evppis[pos] = ev_v
        evppi_ses[pos] = e_u.standard_error
        shares[pos] = evpi_val > 0.0 ? ev_v / evpi_val : 0.0
    end

    abs_r = Float64[abs(r) for r in r_vals]
    sens_ord = sortperm(1:n_tot; by = i -> (-abs_r[i], -evppis[i], params[i]))
    voi_ord = sortperm(1:n_tot; by = i -> (-evppis[i], -abs_r[i], params[i]))

    sens_rank = Vector{Int}(undef, n_tot)
    voi_rank = Vector{Int}(undef, n_tot)
    for rk in 1:n_tot
        sens_rank[sens_ord[rk]] = rk
        voi_rank[voi_ord[rk]] = rk
    end

    rows = Vector{_SensVOIRow}(undef, n_tot)
    for (idx, i) in enumerate(voi_ord)
        rows[idx] = (;
            parameter = params[i],
            dimension = dims[i],
            spearman_r = r_vals[i],
            abs_spearman_r = abs_r[i],
            spearman_lower = r_lo[i],
            spearman_upper = r_hi[i],
            evppi = evppis[i],
            evppi_se = evppi_ses[i],
            evppi_share = shares[i],
            sensitivity_rank = sens_rank[i],
            voi_rank = voi_rank[i],
            rank_shift = sens_rank[i] - voi_rank[i],
        )
    end

    inversions = _PriorityInversion[]
    sens_tol = 1.0e-12
    evppi_tol = max(1.0e-12, 1.0e-6 * max(evpi_val, 1.0))
    for i in 1:n_tot, j in 1:n_tot
        i == j && continue
        ri = rows[i]
        rj = rows[j]
        if ri.abs_spearman_r > rj.abs_spearman_r + sens_tol &&
                rj.evppi > ri.evppi + evppi_tol
            kind = (ri.dimension === :V && rj.dimension === :U) ?
                :aleatory_vs_epistemic : :epistemic_rank_reversal
            push!(
                inversions,
                (;
                    higher_sensitivity = ri.parameter,
                    higher_voi = rj.parameter,
                    sens_diff = ri.abs_spearman_r - rj.abs_spearman_r,
                    evppi_diff = rj.evppi - ri.evppi,
                    kind,
                )
            )
        end
    end

    return MCSensitivityVOI(
        focal_sym, evpi_val, evpi_est.standard_error, used_method,
        rows, inversions, !isempty(inversions), tornado_v, tornado_u
    )
end

end # module ExpertElicitationDecisionAnalysisExt
