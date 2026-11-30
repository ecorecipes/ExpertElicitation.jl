module ExpertElicitationResilienceCoreExt

using Distributions: Distributions
using ExpertElicitation: ExpertElicitation, AHPGroupResult, AHPResult, CookeResult,
                         ElicitationProtocolCard, ElicitedCPT, FittedElicitation,
                         IDEASummary, LinearPool, LogarithmicPool, MCDAWeightResult,
                         MedianPool, RescaledIDEAEstimate, distribution_divergence
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, ModelLedger,
                      VALID_COARSENING_METRICS
using Statistics: mean

const _PoolType = Union{LinearPool,LogarithmicPool,MedianPool}

# ==============================================================================
# 1. Derivation Events & ModelLedger Provenance Bridges
# ==============================================================================

function ResilienceCore.derivation_events(r::CookeResult;
                                          name::Symbol=:cooke_classical_dm,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:n_experts => length(r.experts),
                               :n_seeds => length(r.seed_names),
                               :n_targets => length(r.target_names),
                               :overshoot => r.overshoot,
                               :item_weights => r.item_weights,
                               :alpha_star => r.alpha_star,
                               :global_weights => copy(r.global_weights),
                               :dm_calibration => r.dm_calibration,
                               :dm_information_seed => r.dm_information_seed,
                               :dm_combined_score => r.dm_combined_score,
                               :ew_calibration => r.ew_calibration,
                               :ew_information_seed => r.ew_information_seed,
                               :ew_combined_score => r.ew_combined_score)
    summary = isempty(note) ?
              "Cooke Classical Model ($(length(r.experts)) experts, $(length(r.seed_names)) seeds, " *
              "alpha*=$(round(r.alpha_star; digits=4)), PW cal=$(round(r.dm_calibration; digits=4)), " *
              "info=$(round(r.dm_information_seed; digits=4)))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(r.experts), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(r::CookeResult;
                                          name::Symbol=:cooke_classical_dm,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(r; name, note)
    meta = Dict{Symbol,Any}(:protocol => :cooke_classical,
                            :n_experts => length(r.experts),
                            :n_seeds => length(r.seed_names),
                            :alpha_star => r.alpha_star)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(s::IDEASummary;
                                          name::Symbol=s.variable,
                                          note::AbstractString="")
    exps = Symbol[e.expert for e in s.round1]
    n_rounds = s.round2 === nothing ? 1 : 2
    witness = Dict{Symbol,Any}(:n_experts => length(exps),
                               :n_rounds => n_rounds,
                               :target_confidence => s.target_confidence,
                               :scale => s.scale,
                               :method => s.method,
                               :group_low => s.group_low,
                               :group_best => s.group_best,
                               :group_high => s.group_high,
                               :round1_best_sd => s.round1_best_sd,
                               :round2_best_sd => s.round2_best_sd,
                               :spread_reduction => s.spread_reduction)
    summary = isempty(note) ?
              "IDEA four-step elicitation for :$(s.variable) ($(length(exps)) experts, " *
              "$n_rounds round(s), $(Int(round(100 * s.target_confidence)))% CI " *
              "[$(round(s.group_low; digits=3)), $(round(s.group_best; digits=3)), $(round(s.group_high; digits=3))])" :
              String(note)
    ev = DerivationEvent(:parameterize, name; inputs=exps, witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(s::IDEASummary;
                                          name::Symbol=s.variable,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(s; name, note)
    meta = Dict{Symbol,Any}(:protocol => :idea_four_step,
                            :target_confidence => s.target_confidence,
                            :n_rounds => s.round2 === nothing ? 1 : 2)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(e::RescaledIDEAEstimate;
                                          name::Symbol=e.variable,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:expert => e.expert,
                               :original_confidence => e.original_confidence,
                               :target_confidence => e.target_confidence,
                               :scale => e.scale,
                               :low => e.low,
                               :best => e.best,
                               :high => e.high,
                               :clamped => e.clamped)
    summary = isempty(note) ?
              "IDEA four-step rescaling for :$(e.expert) ($(round(100 * e.original_confidence; digits=1))% -> " *
              "$(round(100 * e.target_confidence; digits=1))%, scale=:$(e.scale))" :
              String(note)
    ev = DerivationEvent(:parameterize, name; inputs=Symbol[e.expert], witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(e::RescaledIDEAEstimate;
                                          name::Symbol=e.variable,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(e; name, note)
    meta = Dict{Symbol,Any}(:protocol => :idea_four_step, :expert => e.expert)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(f::FittedElicitation;
                                          name::Symbol=f.variable,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:expert => f.expert,
                               :family => f.family,
                               :ssq => f.ssq,
                               :lower => f.lower,
                               :upper => f.upper,
                               :params => f.params)
    summary = isempty(note) ?
              "SHELF distribution fit (:$(f.family)) for :$(f.variable) from :$(f.expert) " *
              "(SSQ=$(round(f.ssq; sigdigits=4)))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=Symbol[f.expert], witness=witness,
                         verification=:checked_runtime, error_bound=sqrt(max(0.0, f.ssq)),
                         note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(f::FittedElicitation;
                                          name::Symbol=f.variable,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(f; name, note)
    meta = Dict{Symbol,Any}(:protocol => :shelf_fit, :family => f.family,
                            :expert => f.expert)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(r::AHPResult;
                                          name::Symbol=:ahp_weights,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:method => r.method,
                               :criteria => copy(r.criteria),
                               :weights => copy(r.weights),
                               :lambda_max => r.lambda_max,
                               :ci => r.ci,
                               :ri => r.ri,
                               :cr => r.cr,
                               :is_consistent => r.is_consistent)
    tier = r.is_consistent ? :checked_runtime : :heuristic
    summary = isempty(note) ?
              "AHP pairwise weighting ($(length(r.criteria)) criteria, method=:$(r.method), " *
              "CR=$(round(r.cr; digits=4)), consistent=$(r.is_consistent))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(r.criteria), witness=witness,
                         verification=tier, error_bound=r.cr, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(r::AHPResult;
                                          name::Symbol=:ahp_weights,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(r; name, note)
    meta = Dict{Symbol,Any}(:protocol => :ahp, :cr => r.cr,
                            :is_consistent => r.is_consistent)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(r::AHPGroupResult;
                                          name::Symbol=:ahp_group_weights,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:aggregation => r.aggregation,
                               :method => r.method,
                               :n_experts => length(r.individual_results),
                               :criteria => copy(r.criteria),
                               :weights => copy(r.weights),
                               :cr => r.cr,
                               :is_consistent => r.is_consistent)
    tier = r.is_consistent ? :checked_runtime : :heuristic
    summary = isempty(note) ?
              "Group AHP ($(length(r.individual_results)) experts, agg=:$(r.aggregation), " *
              "CR=$(round(r.cr; digits=4)), consistent=$(r.is_consistent))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(r.criteria), witness=witness,
                         verification=tier, error_bound=r.cr, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(r::AHPGroupResult;
                                          name::Symbol=:ahp_group_weights,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(r; name, note)
    meta = Dict{Symbol,Any}(:protocol => :ahp_group, :aggregation => r.aggregation,
                            :cr => r.cr)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(r::MCDAWeightResult;
                                          name::Symbol=:mcda_weights,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:method => r.method,
                               :criteria => copy(r.criteria),
                               :weights => copy(r.weights),
                               :ranks => copy(r.ranks),
                               :rank_consistent => r.rank_consistent)
    tier = r.rank_consistent ? :checked_runtime : :heuristic
    summary = isempty(note) ?
              "MCDA :$(r.method) weights ($(length(r.criteria)) criteria, " *
              "rank_consistent=$(r.rank_consistent))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(r.criteria), witness=witness,
                         verification=tier, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(r::MCDAWeightResult;
                                          name::Symbol=:mcda_weights,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(r; name, note)
    meta = Dict{Symbol,Any}(:protocol => r.method, :n_criteria => length(r.criteria))
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(ecpt::ElicitedCPT;
                                          name::Symbol=ecpt.child_name,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:method => ecpt.method,
                               :parents => copy(ecpt.parent_names),
                               :child_states => copy(ecpt.child_states),
                               :table_size => size(ecpt.table),
                               :metadata => copy(ecpt.metadata))
    summary = isempty(note) ?
              "Structured CPT (:$(ecpt.method)) for :$(ecpt.child_name) | $(ecpt.parent_names) " *
              "(size=$(size(ecpt.table)))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(ecpt.parent_names),
                         witness=witness, verification=:checked_runtime, error_bound=0.0,
                         note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(ecpt::ElicitedCPT;
                                          name::Symbol=ecpt.child_name,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(ecpt; name, note)
    meta = Dict{Symbol,Any}(:protocol => ecpt.method, :child => ecpt.child_name)
    return ModelLedger(name, evs, meta)
end

function ResilienceCore.derivation_events(card::ElicitationProtocolCard;
                                          name::Symbol=card.study_name,
                                          note::AbstractString="")
    witness = Dict{Symbol,Any}(:protocol => card.protocol,
                               :target_variables => copy(card.target_variables),
                               :experts => copy(card.experts),
                               :facilitator => card.facilitator,
                               :n_rounds => card.n_rounds,
                               :n_seed_questions => card.n_seed_questions,
                               :aggregation_method => card.aggregation_method,
                               :diagnostics => copy(card.diagnostics))
    summary = isempty(note) ?
              "Elicitation protocol card :$(card.study_name) (protocol=:$(card.protocol), " *
              "$(length(card.experts)) experts, $(card.n_rounds) round(s), " *
              "$(card.n_seed_questions) seed(s))" : String(note)
    ev = DerivationEvent(:parameterize, name; inputs=copy(card.experts), witness=witness,
                         verification=:checked_runtime, error_bound=0.0, note=summary)
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(card::ElicitationProtocolCard;
                                          name::Symbol=card.study_name,
                                          note::AbstractString="")
    evs = ResilienceCore.derivation_events(card; name, note)
    meta = Dict{Symbol,Any}(:protocol => card.protocol, :study => card.study_name,
                            :aggregation_method => card.aggregation_method)
    return ModelLedger(name, evs, meta)
end

# ==============================================================================
# 2. CoarseningBound: Individual Experts vs. Pooled Decision Maker (DM)
# ==============================================================================

function _dist_distance(d1, d2, metric::Symbol)
    if metric === :tv
        return distribution_divergence(d1, d2; metric=:tv)
    elseif metric === :l1
        return 2.0 * distribution_divergence(d1, d2; metric=:tv)
    elseif metric === :wasserstein
        return distribution_divergence(d1, d2; metric=:wasserstein)
    else
        throw(ArgumentError("elicitation coarsening_bound supports metric in (:tv, :l1, :wasserstein), got :$metric"))
    end
end

function ResilienceCore.coarsening_bound(expert::Union{FittedElicitation,
                                                       Distributions.UnivariateDistribution},
                                         dm::_PoolType;
                                         metric::Symbol=:tv,
                                         fine_model::Symbol=(expert isa FittedElicitation ?
                                                             expert.expert : :expert),
                                         coarse_model::Symbol=:decision_maker,
                                         note::AbstractString="")
    metric in VALID_COARSENING_METRICS ||
        throw(ArgumentError("metric must be one of $(VALID_COARSENING_METRICS), got :$metric"))
    eb = _dist_distance(expert, dm, metric)
    witness = Dict{Symbol,Any}(:expert => fine_model,
                               :pool_type => nameof(typeof(dm)),
                               :metric => metric,
                               :distance => eb)
    summary = isempty(note) ?
              "expert-to-DM coarsening bound (:$fine_model -> :$coarse_model, " *
              "$metric=$(round(eb; digits=4)))" : String(note)
    return CoarseningBound(fine_model, coarse_model, eb, metric, :aggregation, witness,
                           summary)
end

function ResilienceCore.coarsening_bound(dm::_PoolType;
                                         metric::Symbol=:tv,
                                         fine_model::Symbol=:expert_ensemble,
                                         coarse_model::Symbol=:decision_maker,
                                         note::AbstractString="")
    return ResilienceCore.coarsening_bound(dm.components, dm; metric, fine_model,
                                           coarse_model, note)
end

function ResilienceCore.coarsening_bound(experts::AbstractVector,
                                         dm::_PoolType;
                                         metric::Symbol=:tv,
                                         fine_model::Symbol=:expert_ensemble,
                                         coarse_model::Symbol=:decision_maker,
                                         note::AbstractString="")
    isempty(experts) && throw(ArgumentError("experts must contain at least 1 distribution"))
    metric in VALID_COARSENING_METRICS ||
        throw(ArgumentError("metric must be one of $(VALID_COARSENING_METRICS), got :$metric"))
    dists = Float64[_dist_distance(e, dm, metric) for e in experts]
    max_d = maximum(dists)
    mean_d = mean(dists)
    w_mean = length(dists) == length(dm.weights) ?
             sum(dm.weights[i] * dists[i] for i in eachindex(dists)) : mean_d
    enms = Symbol[e isa FittedElicitation ? e.expert :
                  (i <= length(dm.expert_names) ? dm.expert_names[i] : Symbol(:expert_, i))
                  for (i, e) in enumerate(experts)]
    witness = Dict{Symbol,Any}(:n_experts => length(experts),
                               :experts => enms,
                               :pool_type => nameof(typeof(dm)),
                               :per_expert_distances => dists,
                               :max_distance => max_d,
                               :mean_distance => mean_d,
                               :weighted_mean_distance => w_mean)
    summary = isempty(note) ?
              "expert-ensemble-to-DM bound ($(length(experts)) experts -> $(nameof(typeof(dm))), " *
              "max $metric=$(round(max_d; digits=4)), mean=$(round(mean_d; digits=4)))" :
              String(note)
    return CoarseningBound(fine_model, coarse_model, max_d, metric, :aggregation, witness,
                           summary)
end

function _elicitation_coarsening_bound(args...; kwargs...)
    return ResilienceCore.coarsening_bound(args...; kwargs...)
end

end # module ExpertElicitationResilienceCoreExt
