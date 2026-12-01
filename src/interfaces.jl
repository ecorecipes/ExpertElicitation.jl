# Ecosystem interfaces (EcologicalInterfaces, Tables.jl), zero-overwrite weak-dependency
# extension stubs (`Base.get_extension`), and plain-text `Base.show` formatting.

# ==============================================================================
# 1. ElicitedPrior & EcologicalInterfaces Parameter-Draw Adapters
# ==============================================================================

"""
    ElicitedPrior(pairs::Pair...)
    ElicitedPrior(nt::NamedTuple)
    ElicitedPrior(dict::AbstractDict)

Immutable collection of named elicited univariate distributions (each a
`Distributions.UnivariateDistribution`, [`FittedElicitation`](@ref), [`LinearPool`](@ref),
[`LogarithmicPool`](@ref), or [`MedianPool`](@ref)) implementing
`EcologicalInterfaces.parameter_draws` and `EcologicalInterfaces.draw_weights` for direct
downstream consumption by `DecisionAnalysis.jl` and ecological simulation models.
"""
struct ElicitedPrior
    names::Vector{Symbol}
    distributions::Vector{Distributions.UnivariateDistribution}

    function ElicitedPrior(names::AbstractVector{Symbol},
                           distributions::AbstractVector{<:Distributions.UnivariateDistribution})
        isempty(names) &&
            throw(ArgumentError("ElicitedPrior requires at least 1 parameter"))
        length(names) == length(distributions) ||
            throw(ArgumentError("names length ($(length(names))) must equal distributions length ($(length(distributions)))"))
        allunique(names) || throw(ArgumentError("parameter names must be distinct: $names"))
        return new(collect(Symbol, names),
                   Distributions.UnivariateDistribution[d for d in distributions])
    end
end

function ElicitedPrior(pairs::Pair...)
    isempty(pairs) &&
        throw(ArgumentError("ElicitedPrior requires at least 1 `name => dist` pair"))
    ns = Symbol[Symbol(first(p)) for p in pairs]
    ds = Distributions.UnivariateDistribution[_unwrap_dist(last(p)) for p in pairs]
    return ElicitedPrior(ns, ds)
end

function ElicitedPrior(nt::NamedTuple)
    isempty(nt) && throw(ArgumentError("ElicitedPrior requires at least 1 parameter"))
    ns = Symbol[Symbol(k) for k in keys(nt)]
    ds = Distributions.UnivariateDistribution[_unwrap_dist(v) for v in values(nt)]
    return ElicitedPrior(ns, ds)
end

function ElicitedPrior(dict::AbstractDict)
    isempty(dict) && throw(ArgumentError("ElicitedPrior requires at least 1 parameter"))
    ks = sort!(Symbol[Symbol(k) for k in keys(dict)])
    lookup = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(dict))
    ds = Distributions.UnivariateDistribution[_unwrap_dist(lookup[k]) for k in ks]
    return ElicitedPrior(ks, ds)
end

function EcologicalInterfaces.draw_weights(::Union{ElicitedPrior,FittedElicitation,
                                                   LinearPool,LogarithmicPool,MedianPool};
                                           n_draws::Integer=1000)
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / nd, nd)
end

function EcologicalInterfaces.parameter_draws(prior::ElicitedPrior;
                                              n_draws::Integer=1000,
                                              rng::AbstractRNG=Xoshiro(1))
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    syms = Tuple(prior.names)
    cols = Tuple(Float64[Float64(rand(rng, d)) for _ in 1:nd] for d in prior.distributions)
    return NamedTuple{syms}(cols)
end

function EcologicalInterfaces.parameter_draws(fit::FittedElicitation;
                                              n_draws::Integer=1000,
                                              parameter::Union{Symbol,AbstractString}=fit.variable,
                                              rng::AbstractRNG=Xoshiro(1))
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    vals = Float64[Float64(rand(rng, fit.distribution)) for _ in 1:nd]
    return NamedTuple{(Symbol(parameter),)}((vals,))
end

function EcologicalInterfaces.parameter_draws(pool::Union{LinearPool,LogarithmicPool,
                                                          MedianPool};
                                              n_draws::Integer=1000,
                                              parameter::Union{Symbol,AbstractString}=:theta,
                                              rng::AbstractRNG=Xoshiro(1))
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    vals = Float64[Float64(rand(rng, pool)) for _ in 1:nd]
    return NamedTuple{(Symbol(parameter),)}((vals,))
end

# ==============================================================================
# 2. Zero-Overwrite Weak-Dependency Extension Stubs (`Base.get_extension`)
# ==============================================================================

"""
    experts_to_credal_set(dists, grid; state_labels=nothing, method=:auto,
                          absorb_tails=true)
    experts_to_credal_set(marginals::NamedTuple, grids::NamedTuple;
                          state_labels=nothing, method=:auto, absorb_tails=true)
    experts_to_credal_set(experts::AbstractVector{<:NamedTuple}, grids::NamedTuple;
                          state_labels=nothing, method=:auto, absorb_tails=true)

Discretise a panel of expert distributions onto a finite state space and return a
`DecisionAnalysis.CredalSet` whose generating points are the individual expert probability
vectors.

- **Univariate form (`dists`, `grid`)**: discretises each 1D expert distribution in `dists`
  onto `grid`.
- **Multivariate product-prior forms (`marginals::NamedTuple` or
  `experts::AbstractVector{<:NamedTuple}` with matching `grids::NamedTuple`)**: discretises
  each expert's 1D marginal for each factor and forms the exact independent Cartesian-product
  joint probability vector in Julia column-major order (first factor varies fastest,
  matching `CartesianIndices` / `reshape`). Default composite state labels join factor-state
  tokens with `_` (e.g. `:survival1_growth1`, `:survival2_growth1`, …); `state_labels` may
  be a flat vector of composite labels or a `NamedTuple` of per-factor label vectors.
- `method = :auto`: if `state_labels` matches bin-edge counts (`length(grid) - 1`), uses
  `:cdf_bins`; otherwise treats `grid` as ordered state midpoints and integrates exact
  Voronoi bin CDF masses (`:midpoint_cdf`). Also supports `:density` (normalised PDF
  evaluations at `grid`).
- Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function experts_to_credal_set(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:experts_to_credal_set, :DecisionAnalysis))
    return ext._experts_to_credal_set(args...; kwargs...)
end

"""
    elicited_sample_belief(pool_or_dist; n_draws=1000, parameter=:theta, rng=Xoshiro(1))

Draw deterministic seeded samples from an elicited distribution, opinion pool
([`LinearPool`](@ref), [`LogarithmicPool`](@ref), [`MedianPool`](@ref)),
[`FittedElicitation`](@ref), [`ElicitedPrior`](@ref), or vector of `:name => dist` pairs,
and wrap them into a `DecisionAnalysis.SampleBelief`.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function elicited_sample_belief(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:elicited_sample_belief, :DecisionAnalysis))
    return ext._elicited_sample_belief(args...; kwargs...)
end

"""
    elicited_additive_utility(weights, funcs; normalize=true)

Bridge elicited MCDA weights ([`AHPResult`](@ref), [`AHPGroupResult`](@ref),
[`MCDAWeightResult`](@ref), or a numeric vector) paired with attribute utilities `funcs`
(a vector/tuple of `AbstractUtility`, `Symbol`, or `Function`, or a `Dict`/`NamedTuple`
keyed by criterion name) directly into a `DecisionAnalysis.AdditiveUtility`.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function elicited_additive_utility(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:elicited_additive_utility,
                                               :DecisionAnalysis))
    return ext._elicited_additive_utility(args...; kwargs...)
end

"""
    elicited_cpt_to_factor(ecpt::ElicitedCPT)

Convert an [`ElicitedCPT`](@ref) (produced by [`cain_cpt`](@ref), [`noisy_or_cpt`](@ref),
[`noisy_max_cpt`](@ref), or [`ranked_node_cpt`](@ref)) into a validated
`BayesianNetworks.FiniteKernel`.

Requires `using BayesianNetworks` (extension `ExpertElicitationBayesianNetworksExt`).
"""
function elicited_cpt_to_factor(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationBayesianNetworksExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:elicited_cpt_to_factor, :BayesianNetworks))
    return ext._elicited_cpt_to_factor(args...; kwargs...)
end

"""
    bind_elicited_cpt(model, ecpt::ElicitedCPT; atol=1e-8, renormalize=false)

Validate compatibility of `ecpt` with a `BayesianNetworks.BayesModel` and bind it directly
to the mechanism generating `ecpt.child_name`, returning an updated `BayesModel`.

Requires `using BayesianNetworks` (extension `ExpertElicitationBayesianNetworksExt`).
"""
function bind_elicited_cpt(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationBayesianNetworksExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:bind_elicited_cpt, :BayesianNetworks))
    return ext._bind_elicited_cpt(args...; kwargs...)
end

"""
    check_bn_cpt_compatibility(model, ecpt::ElicitedCPT) -> NamedTuple

Inspect whether an [`ElicitedCPT`](@ref) matches the child variable, parent ordering,
state labels, and normalisation requirements of a `BayesianNetworks.BayesModel`, returning
`(; compatible::Bool, issues::Vector{String})`.

Requires `using BayesianNetworks` (extension `ExpertElicitationBayesianNetworksExt`).
"""
function check_bn_cpt_compatibility(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationBayesianNetworksExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:check_bn_cpt_compatibility,
                                               :BayesianNetworks))
    return ext._check_bn_cpt_compatibility(args...; kwargs...)
end

"""
    elicitation_coarsening_bound(experts_or_dist, dm_pool; metric=:tv,
                                 fine_model=:experts, coarse_model=:decision_maker,
                                 note="")

Construct a `ResilienceCore.CoarseningBound` certifying the worst-case total-variation
(or `:wasserstein` / `:l1`) discrepancy between individual expert distributions and a
pooled Decision Maker distribution (`LinearPool`, `LogarithmicPool`, or `MedianPool`).

Requires `using ResilienceCore` (extension `ExpertElicitationResilienceCoreExt`).
"""
function elicitation_coarsening_bound(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationResilienceCoreExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:elicitation_coarsening_bound,
                                               :ResilienceCore))
    return ext._elicitation_coarsening_bound(args...; kwargs...)
end

# ==============================================================================
# 3. Tables.jl Interfaces
# ==============================================================================

Tables.istable(::Type{CookeResult}) = true
Tables.rowaccess(::Type{CookeResult}) = true
function Tables.rows(r::CookeResult)
    return [(; expert=r.experts[i], calibration=r.calibration[i],
             information_seed=r.information_seed[i],
             information_all=r.information_all[i],
             unnormalized_weight=r.unnormalized_weights[i],
             global_weight=r.global_weights[i],
             equal_weight=r.equal_weights[i]) for i in eachindex(r.experts)]
end

Tables.istable(::Type{IDEASummary}) = true
Tables.rowaccess(::Type{IDEASummary}) = true
function Tables.rows(s::IDEASummary)
    if s.round2 === nothing
        return [(; expert=e.expert, round1_low=e.low, round1_best=e.best,
                 round1_high=e.high, orig_confidence=e.original_confidence)
                for e in s.round1]
    end
    n = min(length(s.round1), length(s.round2))
    return [(; expert=s.round2[i].expert, round1_low=s.round1[i].low,
             round1_best=s.round1[i].best, round1_high=s.round1[i].high,
             round2_low=s.round2[i].low, round2_best=s.round2[i].best,
             round2_high=s.round2[i].high) for i in 1:n]
end

Tables.istable(::Type{AHPResult}) = true
Tables.rowaccess(::Type{AHPResult}) = true
function Tables.rows(r::AHPResult)
    return [(; criterion=r.criteria[i], weight=r.weights[i]) for i in eachindex(r.criteria)]
end

Tables.istable(::Type{AHPGroupResult}) = true
Tables.rowaccess(::Type{AHPGroupResult}) = true
function Tables.rows(r::AHPGroupResult)
    return [(; criterion=r.criteria[i], weight=r.weights[i]) for i in eachindex(r.criteria)]
end

Tables.istable(::Type{MCDAWeightResult}) = true
Tables.rowaccess(::Type{MCDAWeightResult}) = true
function Tables.rows(r::MCDAWeightResult)
    return [(; criterion=r.criteria[i], weight=r.weights[i], raw_input=r.raw_inputs[i],
             rank=r.ranks[i]) for i in eachindex(r.criteria)]
end

Tables.istable(::Type{ExpertDisagreementMatrix}) = true
Tables.rowaccess(::Type{ExpertDisagreementMatrix}) = true
function Tables.rows(dm::ExpertDisagreementMatrix)
    E = length(dm.expert_names)
    out = NamedTuple[]
    sizehint!(out, E * E)
    for i in 1:E, j in 1:E
        push!(out,
              (; expert_i=dm.expert_names[i], expert_j=dm.expert_names[j],
               metric=dm.metric, divergence=dm.matrix[i, j]))
    end
    return out
end

Tables.istable(::Type{<:ElicitedCPT}) = true
Tables.rowaccess(::Type{<:ElicitedCPT}) = true
function Tables.rows(ecpt::ElicitedCPT)
    K = length(ecpt.parent_names)
    C = length(ecpt.child_states)
    p_dims = Tuple(length(ps) for ps in ecpt.parent_states)
    col_names = Tuple(vcat(ecpt.parent_names,
                           Symbol[Symbol(:p_, s) for s in ecpt.child_states]))
    rows = NamedTuple[]
    sizehint!(rows, prod(p_dims))
    for idx in CartesianIndices(p_dims)
        s = Tuple(idx)
        vals = vcat(Any[ecpt.parent_states[j][s[j]] for j in 1:K],
                    Any[ecpt.table[idx, c] for c in 1:C])
        push!(rows, NamedTuple{col_names}(Tuple(vals)))
    end
    return rows
end

Tables.istable(::Type{ElicitationProtocolCard}) = true
Tables.rowaccess(::Type{ElicitationProtocolCard}) = true
function Tables.rows(c::ElicitationProtocolCard)
    return [(; study_name=c.study_name, protocol=c.protocol,
             n_targets=length(c.target_variables), n_experts=length(c.experts),
             n_rounds=c.n_rounds, n_seed_questions=c.n_seed_questions,
             aggregation_method=c.aggregation_method, facilitator=c.facilitator,
             notes=c.notes)]
end

# ==============================================================================
# 4. Plain-Text Base.show Formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int=4)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    return string(round(Float64(x); digits))
end

function _print_table(io::IO, headers::Vector{String}, rows::Vector{Vector{String}})
    ncol = length(headers)
    widths = [length(h) for h in headers]
    for r in rows, j in 1:ncol
        widths[j] = max(widths[j], length(r[j]))
    end
    print(io, "  ", rpad(headers[1], widths[1]))
    for j in 2:ncol
        print(io, "  ", lpad(headers[j], widths[j]))
    end
    println(io)
    print(io, "  ", repeat("-", widths[1]))
    for j in 2:ncol
        print(io, "  ", repeat("-", widths[j]))
    end
    for r in rows
        println(io)
        print(io, "  ", rpad(r[1], widths[1]))
        for j in 2:ncol
            print(io, "  ", lpad(r[j], widths[j]))
        end
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", f::FittedElicitation)
    println(io, "FittedElicitation(:", f.family, ", expert=:", f.expert, ", variable=:",
            f.variable, ")")
    print(io, "  dist = ", f.distribution, ", SSQ = ", _fmt_num(f.ssq; digits=6))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::CookeResult)
    mode = r.item_weights ? "item-weighted" : "global-weighted"
    println(io, "CookeResult (", length(r.experts), " experts, ", length(r.seed_names),
            " seeds, ", length(r.target_names), " targets; ", mode, ", alpha*=",
            _fmt_num(r.alpha_star; digits=4), ")")
    println(io, "  PW-DM: cal=", _fmt_num(r.dm_calibration), ", info=",
            _fmt_num(r.dm_information_seed), ", combined=",
            _fmt_num(r.dm_combined_score))
    println(io, "  EW-DM: cal=", _fmt_num(r.ew_calibration), ", info=",
            _fmt_num(r.ew_information_seed), ", combined=",
            _fmt_num(r.ew_combined_score))
    rows = [[String(r.experts[i]), _fmt_num(r.calibration[i]),
             _fmt_num(r.information_seed[i]), _fmt_num(r.global_weights[i])]
            for i in eachindex(r.experts)]
    _print_table(io, ["expert", "cal", "info_seed", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", cv::CookeCrossValidation)
    println(io, "CookeCrossValidation (", length(cv.seed_names),
            " leave-one-seed-out folds)")
    println(io, "  PW-DM OOS: cal=", _fmt_num(cv.pw_oos_calibration), ", info=",
            _fmt_num(cv.pw_oos_information), ", combined=",
            _fmt_num(cv.pw_oos_combined))
    print(io, "  EW-DM OOS: cal=", _fmt_num(cv.ew_oos_calibration), ", info=",
          _fmt_num(cv.ew_oos_information), ", combined=", _fmt_num(cv.ew_oos_combined))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::LinearPool)
    vd = variance_decomposition(p)
    print(io, "LinearPool (", length(p.components), " experts; mean=",
          _fmt_num(vd.mean), ", sd=", _fmt_num(sqrt(vd.total)), ", between_frac=",
          _fmt_num(vd.disagreement_fraction; digits=3), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::LogarithmicPool)
    exact = p.closed_form === nothing ? "quadrature" : "closed-form"
    print(io, "LogarithmicPool (", length(p.components), " experts, ", exact, "; mean=",
          _fmt_num(Statistics.mean(p)), ", sd=", _fmt_num(sqrt(Statistics.var(p))), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::MedianPool)
    print(io, "MedianPool (", length(p.components), " experts; mean=",
          _fmt_num(Statistics.mean(p)), ", sd=", _fmt_num(sqrt(Statistics.var(p))), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", ecpt::ElicitedCPT)
    print(io, "ElicitedCPT(:", ecpt.child_name, " | ",
          join(string.(ecpt.parent_names), ", "),
          "; method=:", ecpt.method, ", size=", size(ecpt.table), ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::AHPResult)
    println(io, "AHPResult (", length(r.criteria), " criteria, method=:", r.method,
            ", lambda_max=", _fmt_num(r.lambda_max), ", CR=", _fmt_num(r.cr),
            ", consistent=", r.is_consistent, ")")
    rows = [[String(r.criteria[i]), _fmt_num(r.weights[i])] for i in eachindex(r.criteria)]
    _print_table(io, ["criterion", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::AHPGroupResult)
    println(io, "AHPGroupResult (", length(r.criteria), " criteria, ",
            length(r.individual_results), " experts, agg=:", r.aggregation, ", method=:",
            r.method, ", CR=", _fmt_num(r.cr), ", consistent=", r.is_consistent, ")")
    rows = [[String(r.criteria[i]), _fmt_num(r.weights[i])] for i in eachindex(r.criteria)]
    _print_table(io, ["criterion", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::MCDAWeightResult)
    println(io, "MCDAWeightResult (", length(r.criteria), " criteria, method=:", r.method,
            ", rank_consistent=", r.rank_consistent, ")")
    rows = [[String(r.criteria[i]), _fmt_num(r.weights[i]),
             _fmt_num(r.raw_inputs[i]; digits=2),
             _fmt_num(r.ranks[i]; digits=1)] for i in eachindex(r.criteria)]
    _print_table(io, ["criterion", "weight", "input", "rank"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::IDEASummary)
    n_r = s.round2 === nothing ? 1 : 2
    println(io, "IDEASummary(:", s.variable, ", ", length(s.round1), " experts, ", n_r,
            " round(s), target=", Int(round(100 * s.target_confidence)), "%, scale=:",
            s.scale, ")")
    print(io, "  group estimate: [", _fmt_num(s.group_low), ", ", _fmt_num(s.group_best),
          ", ", _fmt_num(s.group_high), "]")
    if s.spread_reduction !== nothing
        print(io, ", R1->R2 spread reduction=",
              _fmt_num(100 * s.spread_reduction; digits=1), "%")
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::ElicitationProtocolCard)
    print(io, "ElicitationProtocolCard(:", c.study_name, ", protocol=:", c.protocol, ", ",
          length(c.experts), " experts, ", length(c.target_variables), " target(s), ",
          c.n_seed_questions, " seed(s), ", c.n_rounds, " round(s))")
    return nothing
end
