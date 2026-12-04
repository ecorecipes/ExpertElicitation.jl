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

    function ElicitedPrior(
            names::AbstractVector{Symbol},
            distributions::AbstractVector{<:Distributions.UnivariateDistribution}
        )
        isempty(names) &&
            throw(ArgumentError("ElicitedPrior requires at least 1 parameter"))
        length(names) == length(distributions) ||
            throw(ArgumentError("names length ($(length(names))) must equal distributions length ($(length(distributions)))"))
        allunique(names) || throw(ArgumentError("parameter names must be distinct: $names"))
        return new(
            collect(Symbol, names),
            Distributions.UnivariateDistribution[d for d in distributions]
        )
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
    lookup = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in pairs(dict))
    ds = Distributions.UnivariateDistribution[_unwrap_dist(lookup[k]) for k in ks]
    return ElicitedPrior(ks, ds)
end

function EcologicalInterfaces.draw_weights(
        ::Union{
            ElicitedPrior, FittedElicitation,
            LinearPool, LogarithmicPool, MedianPool,
        };
        n_draws::Integer = 1000
    )
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    return fill(1.0 / nd, nd)
end

function EcologicalInterfaces.parameter_draws(
        prior::ElicitedPrior;
        n_draws::Integer = 1000,
        rng::AbstractRNG = Xoshiro(1)
    )
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    syms = Tuple(prior.names)
    cols = Tuple(Float64[Float64(rand(rng, d)) for _ in 1:nd] for d in prior.distributions)
    return NamedTuple{syms}(cols)
end

function EcologicalInterfaces.parameter_draws(
        fit::FittedElicitation;
        n_draws::Integer = 1000,
        parameter::Union{Symbol, AbstractString} = fit.variable,
        rng::AbstractRNG = Xoshiro(1)
    )
    nd = Int(n_draws)
    nd >= 1 || throw(ArgumentError("n_draws must be >= 1, got $n_draws"))
    vals = Float64[Float64(rand(rng, fit.distribution)) for _ in 1:nd]
    return NamedTuple{(Symbol(parameter),)}((vals,))
end

function EcologicalInterfaces.parameter_draws(
        pool::Union{
            LinearPool, LogarithmicPool,
            MedianPool,
        };
        n_draws::Integer = 1000,
        parameter::Union{Symbol, AbstractString} = :theta,
        rng::AbstractRNG = Xoshiro(1)
    )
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
        throw(
        MissingElicitationExtensionError(
            :elicited_additive_utility,
            :DecisionAnalysis
        )
    )
    return ext._elicited_additive_utility(args...; kwargs...)
end

"""
    mc_to_sample_belief(model::MCModel; inputs=nothing, stat=:mean, prob=nothing,
                        threshold=nothing, direction=:gt, variate=1)
    mc_to_sample_belief(node::MCNode; name=:theta, stat=:mean, prob=nothing,
                        threshold=nothing, direction=:gt, variate=1)

Collapse aleatory variability (`V`, dimension 1) within each epistemic uncertainty replicate
(`U`, `1:ndunc`) of a two-dimensional Monte Carlo [`MCModel`](@ref) or [`MCNode`](@ref)
into a `DecisionAnalysis.SampleBelief` over the epistemic draws, enabling direct epistemic
`evpi` / `evppi` / `evsi` value-of-information analysis on a 2D-MC risk model.

- If `threshold !== nothing`, collapses each node to its variability exceedance probability
  `P(X ∘ threshold)` (`direction ∈ (:gt, :ge, :lt, :le)`).
- Else if `prob !== nothing`, collapses each node to its variability quantile at `prob`.
- Otherwise collapses via `stat ∈ (:mean, :median, :sd, :var, :min, :max)`.
- Pure `:U` nodes (`ndvar == 1`) pass their epistemic draws through directly; `:V` and
  `:zero` nodes broadcast their collapsed variability statistic across `1:ndunc`.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function mc_to_sample_belief(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:mc_to_sample_belief, :DecisionAnalysis))
    return ext._mc_to_sample_belief(args...; kwargs...)
end

"""
    transfer_to_credal_set(env::TransferBiasEnvelope, grid; state_labels=nothing,
                           method=:auto, absorb_tails=true)
    transfer_to_credal_set(dist, shift::ProxyTransferShift, grid; n_grid=5,
                           state_labels=nothing, method=:auto, absorb_tails=true)

Discretise all shifted-and-inflated target-taxon distributions in a
[`TransferBiasEnvelope`](@ref) (or built directly from `dist` and a
[`ProxyTransferShift`](@ref)) onto `grid` and return a `DecisionAnalysis.CredalSet` whose
generating points span the asymmetric proxy-taxon transfer-bias envelope.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function transfer_to_credal_set(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:transfer_to_credal_set, :DecisionAnalysis))
    return ext._transfer_to_credal_set(args...; kwargs...)
end

"""
    mc_decision_problem(mc_outcomes::NamedTuple, u_nodes::NamedTuple;
                        baseline=nothing, variate=1) -> NamedTuple

Bridge a two-dimensional Monte Carlo (`mc2d`) decision evaluation directly into
`DecisionAnalysis.jl` in a single call.

Averages each action's `(nsv × nsu)` [`MCNode`](@ref) in `mc_outcomes` over aleatory
variability `V` (rows) within every epistemic replicate `U` (columns) to form conditional
expected utilities `expected_utilities_by_u::Matrix{Float64}`, wraps the epistemic parameter
nodes `u_nodes` into a `DecisionAnalysis.SampleBelief`, and constructs the corresponding
`DecisionAnalysis.DecisionProblem`.

Returns `(; problem, belief, expected_utilities_by_u)`.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function mc_decision_problem(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:mc_decision_problem, :DecisionAnalysis))
    return ext._mc_decision_problem(args...; kwargs...)
end

"""
    mc_guardrail_audit(mc_obs::NamedTuple, mc_resilience::NamedTuple,
                       thresholds::NamedTuple, min_probs::NamedTuple;
                       baseline=nothing, lim=[0.025, 0.975], variate=1,
                       optimizer=nothing) -> NamedTuple

Run a one-call second-order Monte Carlo Safe Minimum Standard guardrail audit via
`DecisionAnalysis.guardrail_audit`.

- `mc_obs`: `NamedTuple` mapping action names to primary observable payoff [`MCNode`](@ref)s.
- `mc_resilience`: either a `NamedTuple` mapping guardrail names to action-keyed
  `NamedTuple`s of resilience [`MCNode`](@ref)s (multi-guardrail form) or a flat action-keyed
  `NamedTuple` of resilience [`MCNode`](@ref)s paired with single-entry `thresholds` and
  `min_probs`.
- Computes [`mc_prob`](@ref) aleatory failure probability envelopes `[lower, median, upper]`
  (`direction = :lt`) across epistemic draws `U`, constructs exact epistemic
  `DecisionAnalysis.ChanceGuardrail`s over the `nsu` draws, and executes
  `DecisionAnalysis.guardrail_audit`.

Returns `(; audit, problem, guardrails, failure_envelopes)`.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function mc_guardrail_audit(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:mc_guardrail_audit, :DecisionAnalysis))
    return ext._mc_guardrail_audit(args...; kwargs...)
end

"""
    mc_evsi(mc_outcomes::NamedTuple, u_nodes::NamedTuple, design;
            method=nothing, baseline=nothing, rng=Xoshiro(2026),
            cost=0.0, population=1.0, datasets=nothing, variate=1) -> NamedTuple

Compute continuous second-order epistemic Expected Value of Sample Information (EVSI) and
Expected Net Benefit of Sampling (ENBS) directly from `mc2d` outcomes and epistemic nodes
by pairing [`mc_decision_problem`](@ref) with `DecisionAnalysis.evsi`.

- `design`: a `DecisionAnalysis.AbstractStudyDesign` (`BinomialStudy`, `NormalStudy`,
  `CountStudy`, `OccupancyStudy`, `CaptureRecaptureStudy`, `TwoArmBinomialStudy`,
  `MvNormalStudy`) or a pre-constructed `ImportanceSampling`, `SummaryStatistics`, or
  `GaussianApproximation` study.
- `method`: `nothing` or `:importance_sampling` (default, Menzies 2016 likelihood
  reweighting), `:summary_statistics` (Strong et al. 2015 spline regression), or any
  `DecisionAnalysis.AbstractRegression` instance.
- `cost` and `population`: study cost in payoff units and affected population multiplier for
  `DecisionAnalysis.enbs` (defaults `cost = 0.0`, `population = 1.0`).

Returns `(; evsi, enbs, evpi, problem, belief, study, cost, population)`.

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function mc_evsi(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:mc_evsi, :DecisionAnalysis))
    return ext._mc_evsi(args...; kwargs...)
end

"""
    mc_sensitivity_vs_voi(mc_outcomes::NamedTuple, v_nodes::NamedTuple,
                          u_nodes::NamedTuple; focal_action=first(keys(mc_outcomes)),
                          method=nothing, baseline=nothing,
                          lim=[0.025, 0.975], variate=1) -> MCSensitivityVOI

Contrast two-dimensional Monte Carlo tornado sensitivity analysis against continuous
epistemic Expected Value of Partial Perfect Information (EVPPI) and flag priority
inversions.

- Aleatory variability inputs (`v_nodes`) are scored via [`tornado_variability`](@ref)
  (Spearman `r` with epistemic `lim` envelope) and assigned `evppi = 0.0`,
  `evppi_share = 0.0` (aleatory variability is irreducible by data collection).
- Epistemic uncertainty inputs (`u_nodes`) are scored via [`tornado_uncertainty`](@ref)
  (Spearman `r` against the variability mean of `focal_action`) and paired with continuous
  epistemic `DecisionAnalysis.evppi` and `evppi_share = evppi / evpi`.
- Detects and classifies every sensitivity-vs-VOI priority inversion
  (`:aleatory_vs_epistemic` and `:epistemic_rank_reversal`) in `priority_inversions`.

Returns a `Tables.jl`-compatible [`MCSensitivityVOI`](@ref).

Requires `using DecisionAnalysis` (extension `ExpertElicitationDecisionAnalysisExt`).
"""
function mc_sensitivity_vs_voi(args...; kwargs...)
    ext = Base.get_extension(ExpertElicitation, :ExpertElicitationDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingElicitationExtensionError(:mc_sensitivity_vs_voi, :DecisionAnalysis))
    return ext._mc_sensitivity_vs_voi(args...; kwargs...)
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
        throw(
        MissingElicitationExtensionError(
            :check_bn_cpt_compatibility,
            :BayesianNetworks
        )
    )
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
        throw(
        MissingElicitationExtensionError(
            :elicitation_coarsening_bound,
            :ResilienceCore
        )
    )
    return ext._elicitation_coarsening_bound(args...; kwargs...)
end

# ==============================================================================
# 3. Tables.jl Interfaces
# ==============================================================================

Tables.istable(::Type{CookeResult}) = true
Tables.rowaccess(::Type{CookeResult}) = true
function Tables.rows(r::CookeResult)
    return [
        (;
            expert = r.experts[i], calibration = r.calibration[i],
            information_seed = r.information_seed[i],
            information_all = r.information_all[i],
            unnormalized_weight = r.unnormalized_weights[i],
            global_weight = r.global_weights[i],
            equal_weight = r.equal_weights[i],
        ) for i in eachindex(r.experts)
    ]
end

Tables.istable(::Type{IDEASummary}) = true
Tables.rowaccess(::Type{IDEASummary}) = true
function Tables.rows(s::IDEASummary)
    if s.round2 === nothing
        return [
            (;
                expert = e.expert, round1_low = e.low, round1_best = e.best,
                round1_high = e.high, orig_confidence = e.original_confidence,
            )
                for e in s.round1
        ]
    end
    n = min(length(s.round1), length(s.round2))
    return [
        (;
            expert = s.round2[i].expert, round1_low = s.round1[i].low,
            round1_best = s.round1[i].best, round1_high = s.round1[i].high,
            round2_low = s.round2[i].low, round2_best = s.round2[i].best,
            round2_high = s.round2[i].high,
        ) for i in 1:n
    ]
end

Tables.istable(::Type{AHPResult}) = true
Tables.rowaccess(::Type{AHPResult}) = true
function Tables.rows(r::AHPResult)
    return [(; criterion = r.criteria[i], weight = r.weights[i]) for i in eachindex(r.criteria)]
end

Tables.istable(::Type{AHPGroupResult}) = true
Tables.rowaccess(::Type{AHPGroupResult}) = true
function Tables.rows(r::AHPGroupResult)
    return [(; criterion = r.criteria[i], weight = r.weights[i]) for i in eachindex(r.criteria)]
end

Tables.istable(::Type{MCDAWeightResult}) = true
Tables.rowaccess(::Type{MCDAWeightResult}) = true
function Tables.rows(r::MCDAWeightResult)
    return [
        (;
            criterion = r.criteria[i], weight = r.weights[i], raw_input = r.raw_inputs[i],
            rank = r.ranks[i],
        ) for i in eachindex(r.criteria)
    ]
end

Tables.istable(::Type{ExpertDisagreementMatrix}) = true
Tables.rowaccess(::Type{ExpertDisagreementMatrix}) = true
function Tables.rows(dm::ExpertDisagreementMatrix)
    E = length(dm.expert_names)
    out = NamedTuple[]
    sizehint!(out, E * E)
    for i in 1:E, j in 1:E
        push!(
            out,
            (;
                expert_i = dm.expert_names[i], expert_j = dm.expert_names[j],
                metric = dm.metric, divergence = dm.matrix[i, j],
            )
        )
    end
    return out
end

Tables.istable(::Type{<:ElicitedCPT}) = true
Tables.rowaccess(::Type{<:ElicitedCPT}) = true
function Tables.rows(ecpt::ElicitedCPT)
    K = length(ecpt.parent_names)
    C = length(ecpt.child_states)
    p_dims = Tuple(length(ps) for ps in ecpt.parent_states)
    col_names = Tuple(
        vcat(
            ecpt.parent_names,
            Symbol[Symbol(:p_, s) for s in ecpt.child_states]
        )
    )
    rows = NamedTuple[]
    sizehint!(rows, prod(p_dims))
    for idx in CartesianIndices(p_dims)
        s = Tuple(idx)
        vals = vcat(
            Any[ecpt.parent_states[j][s[j]] for j in 1:K],
            Any[ecpt.table[idx, c] for c in 1:C]
        )
        push!(rows, NamedTuple{col_names}(Tuple(vals)))
    end
    return rows
end

Tables.istable(::Type{ElicitationProtocolCard}) = true
Tables.rowaccess(::Type{ElicitationProtocolCard}) = true
function Tables.rows(c::ElicitationProtocolCard)
    return [
        (;
            study_name = c.study_name, protocol = c.protocol,
            n_targets = length(c.target_variables), n_experts = length(c.experts),
            n_rounds = c.n_rounds, n_seed_questions = c.n_seed_questions,
            aggregation_method = c.aggregation_method, facilitator = c.facilitator,
            notes = c.notes,
        ),
    ]
end

Tables.istable(::Type{ElicitationWorkshop}) = true
Tables.rowaccess(::Type{ElicitationWorkshop}) = true
function Tables.rows(ws::ElicitationWorkshop)
    q_map = Dict{Symbol, ElicitationQuestion}(q.id => q for q in ws.questions)
    alias_map = Dict{Symbol, String}(
        e.id => (e.alias === nothing ? String(e.id) : e.alias)
            for e in ws.experts
    )
    out = NamedTuple[]
    sizehint!(out, length(ws.responses))
    for r in ws.responses
        q = q_map[r.variable]
        push!(
            out,
            (;
                expert = r.expert, alias = get(alias_map, r.expert, String(r.expert)),
                question_id = r.variable, prompt = q.prompt, units = q.units, is_seed = q.is_seed,
                realization = q.realization, round = r.round, low = r.low, best = r.best,
                high = r.high, confidence = r.confidence, lower = r.lower, upper = r.upper,
                rationale = get(ws.rationales, (r.expert, r.variable, r.round), ""),
            )
        )
    end
    return out
end

Tables.istable(::Type{WorkshopFeedbackReport}) = true
Tables.rowaccess(::Type{WorkshopFeedbackReport}) = true
function Tables.rows(rep::WorkshopFeedbackReport)
    return [
        (;
            question_id = rep.question_id, round = rep.round, label = rep.labels[i],
            low = rep.estimates[i].low, best = rep.estimates[i].best,
            high = rep.estimates[i].high,
            width = rep.estimates[i].high - rep.estimates[i].low,
            original_confidence = rep.estimates[i].original_confidence,
            is_outlier = rep.outlier_flags[i], rationale = rep.rationales[i],
        )
            for i in eachindex(rep.estimates)
    ]
end

Tables.istable(::Type{IDEAScorecard}) = true
Tables.rowaccess(::Type{IDEAScorecard}) = true
function Tables.rows(sc::IDEAScorecard)
    return [
        (;
            expert = es.expert, n_seeds = es.n_seeds,
            empirical_coverage = es.empirical_coverage,
            calibration_bias = es.calibration_bias,
            mean_interval_score = es.mean_interval_score,
            mean_abs_error = es.mean_abs_error, cooke_calibration = es.cooke_calibration,
            cooke_information = es.cooke_information,
            performance_weight = es.performance_weight, equal_weight = es.equal_weight,
        )
            for es in sc.expert_scores
    ]
end

Tables.istable(::Type{MCModel}) = true
Tables.rowaccess(::Type{MCModel}) = true
function Tables.rows(m::MCModel)
    col_names = Tuple(vcat(Symbol[:v, :u], m.names))
    n_tot = m.nsv * m.nsu
    out = Vector{NamedTuple}(undef, n_tot)
    idx = 0
    for u in 1:(m.nsu), v in 1:(m.nsv)
        idx += 1
        vals = Vector{Any}(undef, length(m.nodes) + 2)
        vals[1] = v
        vals[2] = u
        for k in eachindex(m.nodes)
            vals[k + 2] = _mc_elem(m.nodes[k], v, u, 1)
        end
        out[idx] = NamedTuple{col_names}(Tuple(vals))
    end
    return out
end

Tables.istable(::Type{MCSummary}) = true
Tables.rowaccess(::Type{MCSummary}) = true
function Tables.rows(s::MCSummary)
    return [
        (;
            name = s.name, stat = s.stat_names[i], median = s.median[i], mean = s.mean[i],
            lower = s.lower[i], upper = s.upper[i],
        ) for i in eachindex(s.stat_names)
    ]
end

Tables.istable(::Type{TornadoResult}) = true
Tables.rowaccess(::Type{TornadoResult}) = true
function Tables.rows(t::TornadoResult)
    return [
        (;
            output = t.output, input = t.inputs[i], method = t.method, median = t.median[i],
            mean = t.mean[i], lower = t.lower[i], upper = t.upper[i],
        )
            for i in eachindex(t.inputs)
    ]
end

Tables.istable(::Type{TornadoUncertaintyResult}) = true
Tables.rowaccess(::Type{TornadoUncertaintyResult}) = true
function Tables.rows(t::TornadoUncertaintyResult)
    out = NamedTuple[]
    sizehint!(out, length(t.inputs) * length(t.stat_names))
    for i in eachindex(t.inputs), j in eachindex(t.stat_names)
        push!(
            out,
            (;
                output = t.output, input = t.inputs[i], stat = t.stat_names[j], method = t.method,
                correlation = t.correlations[i, j],
            )
        )
    end
    return out
end

Tables.istable(::Type{IDEARoundDiagnostics}) = true
Tables.rowaccess(::Type{IDEARoundDiagnostics}) = true
function Tables.rows(d::IDEARoundDiagnostics)
    return [
        (;
            question_id = q.question_id,
            is_seed = q.is_seed,
            n_experts = q.n_experts,
            r1_width = q.r1_width,
            r2_width = q.r2_width,
            width_ratio = q.width_ratio,
            width_compression = q.width_compression,
            r1_median = q.r1_median,
            r2_median = q.r2_median,
            median_shift = q.median_shift,
            r1_iqr = q.r1_iqr,
            r2_iqr = q.r2_iqr,
            iqr_narrowing = q.iqr_narrowing,
            delta_coverage = q.delta_coverage,
            delta_winkler = q.delta_winkler,
            outlier_anchor_flagged = q.outlier_anchor_flagged,
            herding_flagged = q.herding_flagged,
        ) for q in d.questions
    ]
end

Tables.istable(::Type{TransferBiasEnvelope}) = true
Tables.rowaccess(::Type{TransferBiasEnvelope}) = true
function Tables.rows(env::TransferBiasEnvelope)
    return [
        (;
            shift = env.shifts[i],
            mean = Float64(Statistics.mean(env.distributions[i])),
            sd = sqrt(max(0.0, Float64(Statistics.var(env.distributions[i])))),
            q05 = Float64(Distributions.quantile(env.distributions[i], 0.05)),
            q50 = Float64(Distributions.quantile(env.distributions[i], 0.5)),
            q95 = Float64(Distributions.quantile(env.distributions[i], 0.95)),
        ) for i in eachindex(env.shifts)
    ]
end

Tables.istable(::Type{MCSensitivityVOI}) = true
Tables.rowaccess(::Type{MCSensitivityVOI}) = true
Tables.rows(s::MCSensitivityVOI) = copy(s.rows)

# ==============================================================================
# 4. Plain-Text Base.show Formatting (no emojis, <= 80 columns)
# ==============================================================================

function _fmt_num(x::Real; digits::Int = 4)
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
    println(
        io, "FittedElicitation(:", f.family, ", expert=:", f.expert, ", variable=:",
        f.variable, ")"
    )
    print(io, "  dist = ", f.distribution, ", SSQ = ", _fmt_num(f.ssq; digits = 6))
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::CookeResult)
    mode = r.item_weights ? "item-weighted" : "global-weighted"
    println(
        io, "CookeResult (", length(r.experts), " experts, ", length(r.seed_names),
        " seeds, ", length(r.target_names), " targets; ", mode, ", alpha*=",
        _fmt_num(r.alpha_star; digits = 4), ")"
    )
    println(
        io, "  PW-DM: cal=", _fmt_num(r.dm_calibration), ", info=",
        _fmt_num(r.dm_information_seed), ", combined=",
        _fmt_num(r.dm_combined_score)
    )
    println(
        io, "  EW-DM: cal=", _fmt_num(r.ew_calibration), ", info=",
        _fmt_num(r.ew_information_seed), ", combined=",
        _fmt_num(r.ew_combined_score)
    )
    rows = [
        [
            String(r.experts[i]), _fmt_num(r.calibration[i]),
            _fmt_num(r.information_seed[i]), _fmt_num(r.global_weights[i]),
        ]
            for i in eachindex(r.experts)
    ]
    _print_table(io, ["expert", "cal", "info_seed", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", cv::CookeCrossValidation)
    println(
        io, "CookeCrossValidation (", length(cv.seed_names),
        " leave-one-seed-out folds)"
    )
    println(
        io, "  PW-DM OOS: cal=", _fmt_num(cv.pw_oos_calibration), ", info=",
        _fmt_num(cv.pw_oos_information), ", combined=",
        _fmt_num(cv.pw_oos_combined)
    )
    print(
        io, "  EW-DM OOS: cal=", _fmt_num(cv.ew_oos_calibration), ", info=",
        _fmt_num(cv.ew_oos_information), ", combined=", _fmt_num(cv.ew_oos_combined)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::LinearPool)
    vd = variance_decomposition(p)
    print(
        io, "LinearPool (", length(p.components), " experts; mean=",
        _fmt_num(vd.mean), ", sd=", _fmt_num(sqrt(vd.total)), ", between_frac=",
        _fmt_num(vd.disagreement_fraction; digits = 3), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::LogarithmicPool)
    exact = p.closed_form === nothing ? "quadrature" : "closed-form"
    print(
        io, "LogarithmicPool (", length(p.components), " experts, ", exact, "; mean=",
        _fmt_num(Statistics.mean(p)), ", sd=", _fmt_num(sqrt(Statistics.var(p))), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", p::MedianPool)
    print(
        io, "MedianPool (", length(p.components), " experts; mean=",
        _fmt_num(Statistics.mean(p)), ", sd=", _fmt_num(sqrt(Statistics.var(p))), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", ecpt::ElicitedCPT)
    print(
        io, "ElicitedCPT(:", ecpt.child_name, " | ",
        join(string.(ecpt.parent_names), ", "),
        "; method=:", ecpt.method, ", size=", size(ecpt.table), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::AHPResult)
    println(
        io, "AHPResult (", length(r.criteria), " criteria, method=:", r.method,
        ", lambda_max=", _fmt_num(r.lambda_max), ", CR=", _fmt_num(r.cr),
        ", consistent=", r.is_consistent, ")"
    )
    rows = [[String(r.criteria[i]), _fmt_num(r.weights[i])] for i in eachindex(r.criteria)]
    _print_table(io, ["criterion", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::AHPGroupResult)
    println(
        io, "AHPGroupResult (", length(r.criteria), " criteria, ",
        length(r.individual_results), " experts, agg=:", r.aggregation, ", method=:",
        r.method, ", CR=", _fmt_num(r.cr), ", consistent=", r.is_consistent, ")"
    )
    rows = [[String(r.criteria[i]), _fmt_num(r.weights[i])] for i in eachindex(r.criteria)]
    _print_table(io, ["criterion", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", r::MCDAWeightResult)
    println(
        io, "MCDAWeightResult (", length(r.criteria), " criteria, method=:", r.method,
        ", rank_consistent=", r.rank_consistent, ")"
    )
    rows = [
        [
            String(r.criteria[i]), _fmt_num(r.weights[i]),
            _fmt_num(r.raw_inputs[i]; digits = 2),
            _fmt_num(r.ranks[i]; digits = 1),
        ] for i in eachindex(r.criteria)
    ]
    _print_table(io, ["criterion", "weight", "input", "rank"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::IDEASummary)
    n_r = s.round2 === nothing ? 1 : 2
    println(
        io, "IDEASummary(:", s.variable, ", ", length(s.round1), " experts, ", n_r,
        " round(s), target=", Int(round(100 * s.target_confidence)), "%, scale=:",
        s.scale, ")"
    )
    print(
        io, "  group estimate: [", _fmt_num(s.group_low), ", ", _fmt_num(s.group_best),
        ", ", _fmt_num(s.group_high), "]"
    )
    if s.spread_reduction !== nothing
        print(
            io, ", R1->R2 spread reduction=",
            _fmt_num(100 * s.spread_reduction; digits = 1), "%"
        )
    end
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::ElicitationProtocolCard)
    print(
        io, "ElicitationProtocolCard(:", c.study_name, ", protocol=:", c.protocol, ", ",
        length(c.experts), " experts, ", length(c.target_variables), " target(s), ",
        c.n_seed_questions, " seed(s), ", c.n_rounds, " round(s))"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", q::ElicitationQuestion)
    kind = q.is_seed ? "seed" : "target"
    print(
        io, "ElicitationQuestion(:", q.id, ", ", kind, ", bounds=[", _fmt_num(q.lower),
        ", ", _fmt_num(q.upper), "], target=",
        Int(round(100.0 * q.target_confidence)), "%, scale=:", q.scale
    )
    if q.realization !== nothing
        print(io, ", realization=", _fmt_num(q.realization))
    end
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::ExpertProfile)
    print(io, "ExpertProfile(:", e.id)
    if e.alias !== nothing
        print(io, ", alias=\"", e.alias, "\"")
    end
    if !isempty(e.domain)
        print(io, ", domain=\"", e.domain, "\"")
    end
    print(io, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", ws::ElicitationWorkshop)
    n_seed = count(q -> q.is_seed, ws.questions)
    n_tgt = length(ws.questions) - n_seed
    print(
        io, "ElicitationWorkshop(\"", ws.title, "\", protocol=:", ws.protocol, ", ",
        length(ws.questions), " question(s) [", n_seed, " seed, ", n_tgt, " target], ",
        length(ws.experts), " expert(s), ", length(ws.responses), " response(s))"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", rep::WorkshopFeedbackReport)
    pct = Int(round(100.0 * rep.target_confidence))
    println(
        io, "WorkshopFeedbackReport(:", rep.question_id, ", round=", rep.round, ", ",
        length(rep.estimates), " experts, ", pct, "% CI, scale=:", rep.scale, ")"
    )
    println(
        io, "  mean=[", _fmt_num(rep.group_mean_low), ", ",
        _fmt_num(rep.group_mean_best), ", ", _fmt_num(rep.group_mean_high),
        "], median=[", _fmt_num(rep.group_median_low), ", ",
        _fmt_num(rep.group_median_best), ", ", _fmt_num(rep.group_median_high), "]"
    )
    print(
        io, "  best_sd=", _fmt_num(rep.best_sd), ", mean_width=",
        _fmt_num(rep.mean_width), ", outliers=", count(identity, rep.outlier_flags)
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", es::ExpertIDEAScore)
    print(
        io, "ExpertIDEAScore(:", es.expert, ", cov=",
        _fmt_num(100.0 * es.empirical_coverage; digits = 1), "%, winkler=",
        _fmt_num(es.mean_interval_score), ", cal=", _fmt_num(es.cooke_calibration),
        ", weight=", _fmt_num(es.performance_weight), ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", tc::IDEATargetComparison)
    println(
        io, "IDEATargetComparison(:", tc.question_id, ", family=:",
        tc.distribution_family, ", target=", Int(round(100.0 * tc.target_confidence)),
        "%)"
    )
    println(
        io, "  equal_mean=[", _fmt_num(tc.equal_mean_low), ", ",
        _fmt_num(tc.equal_mean_best), ", ", _fmt_num(tc.equal_mean_high),
        "], median=[", _fmt_num(tc.median_low), ", ", _fmt_num(tc.median_best), ", ",
        _fmt_num(tc.median_high), "]"
    )
    print(
        io, "  perf_weighted=[", _fmt_num(tc.perf_weighted_low), ", ",
        _fmt_num(tc.perf_weighted_best), ", ", _fmt_num(tc.perf_weighted_high), "]"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", sc::IDEAScorecard)
    println(
        io, "IDEAScorecard(\"", sc.workshop_title, "\", ", length(sc.expert_scores),
        " experts, ", sc.n_seeds, " seed(s), ", sc.n_targets, " target(s), family=:",
        sc.distribution_family, ")"
    )
    rows = [
        [
            String(es.expert), _fmt_num(es.empirical_coverage; digits = 3),
            _fmt_num(es.mean_interval_score; digits = 3),
            _fmt_num(es.cooke_calibration; digits = 4),
            _fmt_num(es.performance_weight; digits = 4),
        ] for es in sc.expert_scores
    ]
    _print_table(io, ["expert", "cov", "winkler", "cal", "weight"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", n::MCNode)
    nsv, nsu, nv = size(n.data)
    vals = Float64.(vec(n.data))
    print(
        io, "MCNode{", eltype(n), "}(:", n.type, ", dims=(", nsv, ", ", nsu, ", ", nv,
        "); mean=", _fmt_num(mean(vals)), ", median=", _fmt_num(median(vals)),
        ", range=[",
        _fmt_num(minimum(vals)), ", ", _fmt_num(maximum(vals)), "])"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::MCModel)
    println(
        io, "MCModel (", length(m.names), " nodes; ndvar=", m.nsv, ", ndunc=", m.nsu,
        ")"
    )
    rows = Vector{String}[]
    for i in eachindex(m.names)
        nd = m.nodes[i]
        vals = Float64.(vec(nd.data))
        push!(
            rows,
            [
                String(m.names[i]), String(nd.type), string(size(nd.data)),
                _fmt_num(mean(vals)), _fmt_num(median(vals)),
            ]
        )
    end
    _print_table(io, ["node", "type", "dims", "mean", "median"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::MCSummary)
    println(
        io, "MCSummary(:", s.name, ", type=:", s.type, ", dims=(", s.nsv, ", ", s.nsu,
        ", ", s.nvariates, "), lim=[", _fmt_num(s.lim[1]; digits = 3), ", ",
        _fmt_num(s.lim[2]; digits = 3), "])"
    )
    rows = [
        [
            String(s.stat_names[i]), _fmt_num(s.median[i]), _fmt_num(s.mean[i]),
            _fmt_num(s.lower[i]), _fmt_num(s.upper[i]),
        ]
            for i in eachindex(s.stat_names)
    ]
    _print_table(io, ["stat", "median", "mean", "lower", "upper"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", t::TornadoResult)
    println(
        io, "TornadoResult(output=:", t.output, ", method=:", t.method, ", lim=[",
        _fmt_num(t.lim[1]; digits = 3), ", ", _fmt_num(t.lim[2]; digits = 3), "])"
    )
    rows = [
        [
            String(t.inputs[i]), _fmt_num(t.median[i]), _fmt_num(t.lower[i]),
            _fmt_num(t.upper[i]),
        ] for i in eachindex(t.inputs)
    ]
    _print_table(io, ["input", "median", "lower", "upper"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", t::TornadoUncertaintyResult)
    println(io, "TornadoUncertaintyResult(output=:", t.output, ", method=:", t.method, ")")
    headers = vcat(String["input"], String[String(s) for s in t.stat_names])
    rows = [
        vcat(
            String[String(t.inputs[i])],
            String[_fmt_num(t.correlations[i, j]) for j in eachindex(t.stat_names)]
        )
            for i in eachindex(t.inputs)
    ]
    _print_table(io, headers, rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", q::QuestionRoundDiagnostic)
    print(
        io, "QuestionRoundDiagnostic(:", q.question_id, ", n=", q.n_experts,
        ", width_ratio=", _fmt_num(q.width_ratio; digits = 3),
        ", med_shift=", _fmt_num(q.median_shift; digits = 3),
        ", iqr_narrow=", _fmt_num(q.iqr_narrowing; digits = 3),
        ", herding=", q.herding_flagged, ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", d::IDEARoundDiagnostics)
    println(
        io, "IDEARoundDiagnostics(\"", d.workshop_title, "\", R", d.round1, "->R",
        d.round2, ", ", d.n_questions, " question(s), ", d.n_seed_questions,
        " seed(s), herding=", d.herding_flagged, ")"
    )
    rows = [
        [
            String(q.question_id),
            _fmt_num(q.width_ratio; digits = 3),
            _fmt_num(q.median_shift; digits = 3),
            _fmt_num(q.iqr_narrowing; digits = 3),
            q.delta_coverage === nothing ? "-" : _fmt_num(q.delta_coverage; digits = 3),
            q.delta_winkler === nothing ? "-" : _fmt_num(q.delta_winkler; digits = 3),
            q.herding_flagged ? "FLAG" : "ok",
        ] for q in d.questions
    ]
    _print_table(io, ["question", "w_ratio", "d_med", "iqr_nar", "d_cov", "d_wink", "status"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", c::ConditionalQuantileJudgement)
    print(
        io, "ConditionalQuantileJudgement(:", c.response_variable, " | :",
        c.condition_variable, "=", _fmt_num(c.condition_value), ", ",
        length(c.judgement.probs), " quantiles, expert=:", c.expert, ")"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", m::ConditionalElicitationModel)
    println(
        io, "ConditionalElicitationModel(:", m.response_variable, " | :",
        m.condition_variable, ", ", length(m.cond_vals), " anchors, family=:",
        m.family, ", interp=:", m.interpolation, ")"
    )
    rows = [
        [
            _fmt_num(m.cond_vals[k]),
            _fmt_num(Distributions.quantile(m.distributions[k], 0.1)),
            _fmt_num(m.medians[k]),
            _fmt_num(Distributions.quantile(m.distributions[k], 0.9)),
        ] for k in eachindex(m.cond_vals)
    ]
    _print_table(io, [String(m.condition_variable), "q10", "q50", "q90"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::ProxyTransferShift)
    print(
        io, "ProxyTransferShift(shift=[", _fmt_num(s.shift_lower), ", ",
        _fmt_num(s.shift_upper), "], var_infl=", _fmt_num(s.variance_inflation; digits = 3),
        ", bounds=[", _fmt_num(s.bounds[1]), ", ", _fmt_num(s.bounds[2]), "])"
    )
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", env::TransferBiasEnvelope)
    println(
        io, "TransferBiasEnvelope(", length(env.shifts), " grid points, shift=[",
        _fmt_num(env.shift.shift_lower), ", ", _fmt_num(env.shift.shift_upper),
        "], var_infl=", _fmt_num(env.shift.variance_inflation; digits = 3), ")"
    )
    rows = [
        [
            _fmt_num(env.shifts[i]),
            _fmt_num(Statistics.mean(env.distributions[i])),
            _fmt_num(sqrt(max(0.0, Statistics.var(env.distributions[i])))),
        ] for i in eachindex(env.shifts)
    ]
    _print_table(io, ["shift", "mean", "sd"], rows)
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", s::MCSensitivityVOI)
    println(
        io, "MCSensitivityVOI(focal=:", s.focal_action, ", EVPI=", _fmt_num(s.evpi),
        ", method=:", s.method, ", inversions=", length(s.priority_inversions), ")"
    )
    rows = [
        [
            String(r.parameter),
            String(r.dimension),
            _fmt_num(r.spearman_r; digits = 3),
            _fmt_num(r.evppi; digits = 4),
            _fmt_num(r.evppi_share; digits = 3),
            string(r.sensitivity_rank),
            string(r.voi_rank),
        ] for r in s.rows
    ]
    _print_table(io, ["param", "dim", "r", "evppi", "share", "s_rk", "v_rk"], rows)
    return nothing
end
