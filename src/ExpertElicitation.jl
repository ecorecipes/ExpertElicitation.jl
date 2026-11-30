"""
    ExpertElicitation

Structured expert elicitation, Cooke's Classical Model, SHELF/IDEA distribution fitting,
opinion pooling, structured Bayesian-network CPT construction, and MCDA weight elicitation
in Julia 1.13 for the `ecorecipes` ecosystem.

Provides:
- **Individual distribution fitting (SHELF & IDEA)**: [`QuantileJudgement`](@ref),
  [`RouletteJudgement`](@ref), [`roulette_to_quantiles`](@ref),
  [`fit_elicited_distribution`](@ref), closed-form [`fit_beta_pert`](@ref), and Hemming
  et al. (2018) four-step [`IDEAEstimate`](@ref), [`idea_four_step_rescale`](@ref), and
  [`idea_aggregate`](@ref).
- **Cooke's Classical Model (Cooke 1991)**: [`SeedQuestion`](@ref),
  [`TargetQuestion`](@ref), [`ExpertAssessment`](@ref), [`cooke_calibration_score`](@ref),
  [`cooke_information_score`](@ref), [`cooke_classical_model`](@ref), and leave-one-seed-out
  [`cooke_cross_validate`](@ref).
- **Opinion pooling & inter-expert disagreement**: [`LinearPool`](@ref) (with exact Law of
  Total Variance [`variance_decomposition`](@ref)), [`LogarithmicPool`](@ref) (with exact
  exponential-family pooling and external Bayesianity via [`bayesian_update`](@ref)),
  [`MedianPool`](@ref), [`pool_experts`](@ref), [`distribution_divergence`](@ref), and
  [`expert_disagreement_matrix`](@ref).
- **Structured CPT elicitation**: [`ElicitedCPT`](@ref), Cain (2001) [`cain_cpt`](@ref),
  Henrion (1989) [`noisy_or_cpt`](@ref), Díez (1993) [`noisy_max_cpt`](@ref), and Fenton,
  Neil & Caballero (2007) [`ranked_node_cpt`](@ref).
- **MCDA weight elicitation & provenance**: Saaty (1980) [`ahp_weights`](@ref) and
  [`ahp_group_weights`](@ref) (AIJ/AIP, [`SAATY_RI`](@ref), [`ALONSO_LAMATA_RI`](@ref)),
  von Winterfeldt & Edwards (1986) [`swing_weights`](@ref), Edwards & Barron (1994)
  [`smart_weights`](@ref) (SMART/SMARTS/SMARTER ROC), and [`ElicitationProtocolCard`](@ref).
- **Ecosystem interfaces & weak-dependency extensions**: [`ElicitedPrior`](@ref)
  implementing `EcologicalInterfaces.parameter_draws` and `draw_weights`, plus optional
  extensions for `DecisionAnalysis`, `BayesianNetworks`, and `ResilienceCore`.

Strictly Catlab-free core (ADR 0009).
"""
module ExpertElicitation

using Distributions: Distributions, Beta, Chisq, Exponential, Gamma, LocationScale,
                     LogNormal, Normal, TDist, TriangularDist
using EcologicalInterfaces: EcologicalInterfaces, draw_weights, parameter_draws
using LinearAlgebra: SymTridiagonal, dot, eigen
using Logging: @warn
using Optim: Optim
using Random: AbstractRNG, Xoshiro
using SpecialFunctions: loggamma
using Statistics: Statistics, mean, median, std, var
using Tables: Tables

# Exceptions (ADR 0013)
export ElicitationError, QuantileOrderError, AHPConsistencyError, ElicitationFitError,
       MissingElicitationExtensionError

# Individual distribution fitting & IDEA four-step protocol
export QuantileJudgement, RouletteJudgement, FittedElicitation, IDEAEstimate,
       RescaledIDEAEstimate, IDEASummary
export roulette_to_quantiles, fit_elicited_distribution, fit_beta_pert,
       idea_four_step_rescale, idea_aggregate

# Cooke's Classical Model
export SeedQuestion, TargetQuestion, ExpertAssessment, CookeAlphaTrace, CookeResult,
       CookeCrossValidation
export cooke_calibration_score, cooke_information_score, cooke_classical_model,
       cooke_cross_validate

# Opinion pooling, Bayesian updating & inter-expert disagreement
export LinearPool, LogarithmicPool, MedianPool, PosteriorDistribution,
       ExpertDisagreementMatrix
export pool_experts, variance_decomposition, bayesian_update, distribution_divergence,
       expert_disagreement_matrix

# Structured CPT elicitation
export ElicitedCPT
export cain_cpt, noisy_or_cpt, noisy_max_cpt, ranked_node_cpt

# MCDA weight elicitation & protocol card
export SAATY_RI, ALONSO_LAMATA_RI, AHPResult, AHPGroupResult, MCDAWeightResult,
       ElicitationProtocolCard
export ahp_weights, ahp_group_weights, swing_weights, smart_weights

# Ecosystem adapters & weak-dependency extension stubs
export ElicitedPrior
export experts_to_credal_set, elicited_sample_belief, elicited_additive_utility,
       elicited_cpt_to_factor, bind_elicited_cpt, check_bn_cpt_compatibility,
       elicitation_coarsening_bound

include("errors.jl")
include("fitting.jl")
include("cooke.jl")
include("pooling.jl")
include("cpt.jl")
include("mcda_weights.jl")
include("interfaces.jl")

end # module ExpertElicitation
