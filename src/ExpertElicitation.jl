"""
    ExpertElicitation

Structured expert elicitation, Cooke's Classical Model, SHELF/IDEA distribution fitting,
opinion pooling, structured Bayesian-network CPT construction, and MCDA weight elicitation
in Julia 1.13 for the `ecorecipes` ecosystem.

Provides:
- **First-class elicitation distributions**: [`PERT`](@ref) / [`ModifiedPERT`](@ref) (with
  exact credible-interval matching via [`fit_pert_quantiles`](@ref)), Keelin (2016)
  [`Metalog`](@ref) ([`is_feasible_metalog`](@ref), [`fit_metalog`](@ref)),
  [`BoundedKumaraswamy`](@ref), [`Trapezoidal`](@ref), [`BoundedLogitNormal`](@ref),
  [`SplitNormal`](@ref) ([`fit_split_normal`](@ref)), and CRAN `mc2d`-compatible
  [`EmpiricalContinuous`](@ref) and [`EmpiricalDiscrete`](@ref).
- **Two-dimensional (second-order) Monte Carlo (`mc2d`)**: [`MCNode`](@ref),
  [`MCModel`](@ref), [`mc_data`](@ref), [`mc_stoc`](@ref) (LHS & truncation),
  [`mc_probtree`](@ref), [`mc_apply`](@ref), Iman–Conover (1982) [`cor_nodes`](@ref),
  [`mc_summary`](@ref) ([`MCSummary`](@ref)), [`mc_ecdf_envelope`](@ref),
  [`mc_prob`](@ref), [`tornado_variability`](@ref) ([`TornadoResult`](@ref)),
  [`tornado_uncertainty`](@ref) ([`TornadoUncertaintyResult`](@ref)),
  [`MCSensitivityVOI`](@ref), and one-call `DecisionAnalysis.jl` bridges
  ([`mc_to_sample_belief`](@ref), [`mc_decision_problem`](@ref),
  [`mc_guardrail_audit`](@ref), [`mc_evsi`](@ref), [`mc_sensitivity_vs_voi`](@ref)).
- **Conditional-quantile elicitation & proxy-taxon transfer-bias shifts**:
  [`ConditionalQuantileJudgement`](@ref), [`ConditionalElicitationModel`](@ref),
  [`fit_conditional_quantiles`](@ref), [`conditional_quantile`](@ref),
  [`sample_conditional`](@ref), [`ProxyTransferShift`](@ref),
  [`TransferBiasEnvelope`](@ref), [`apply_transfer_bias`](@ref),
  [`sample_transfer_draws`](@ref), and [`transfer_to_credal_set`](@ref).
- **Individual distribution fitting (SHELF & IDEA)**: [`QuantileJudgement`](@ref),
  [`RouletteJudgement`](@ref), [`roulette_to_quantiles`](@ref),
  [`fit_elicited_distribution`](@ref), closed-form [`fit_beta_pert`](@ref), and Hemming
  et al. (2018) four-step [`IDEAEstimate`](@ref), [`idea_four_step_rescale`](@ref), and
  [`idea_aggregate`](@ref).
- **IDEA / SHELF workshop collection, feedback, calibration scoring & herding diagnostics**:
  [`ElicitationQuestion`](@ref), [`ExpertProfile`](@ref), [`ElicitationWorkshop`](@ref),
  [`record_response!`](@ref), [`workshop_responses`](@ref), RFC-4180 CSV / dual-version
  JSON / `Tables.jl` I/O ([`write_idea_template_csv`](@ref),
  [`read_idea_responses_csv`](@ref), [`import_idea_csv!`](@ref),
  [`write_idea_responses_csv`](@ref), [`write_workshop_json`](@ref),
  [`read_workshop_json`](@ref), [`idea_estimates_from_table`](@ref)), Round 1 → Round 2
  facilitator feedback ([`WorkshopFeedbackReport`](@ref),
  [`facilitator_feedback_report`](@ref), [`render_feedback_markdown`](@ref)), Hemming
  et al. (2018) *PLOS ONE* calibration & performance-weighted IDEA scoring
  ([`ExpertIDEAScore`](@ref), [`IDEATargetComparison`](@ref), [`IDEAScorecard`](@ref),
  [`score_idea_panel`](@ref)), and Round 1 → Round 2 behavioral convergence & herding
  diagnostics ([`QuestionRoundDiagnostic`](@ref), [`IDEARoundDiagnostics`](@ref),
  [`idea_round_diagnostics`](@ref)).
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
"""
module ExpertElicitation

using Distributions: Distributions, Beta, Chisq, Exponential, Gamma, LocationScale,
    LogNormal, Normal, TDist, TriangularDist
using EcologicalInterfaces: EcologicalInterfaces, draw_weights, parameter_draws
using JSON: JSON
using LinearAlgebra: SymTridiagonal, Symmetric, cholesky, dot, eigen, issuccess
using Logging: @warn
using Optim: Optim
using Random: AbstractRNG, Xoshiro, randperm
using SpecialFunctions: loggamma
using Statistics: Statistics, mean, median, std, var
using Tables: Tables

# Exceptions
export ElicitationError, QuantileOrderError, AHPConsistencyError, ElicitationFitError,
    MissingElicitationExtensionError

# First-class three-point, bounded, empirical & quantile-parameterised elicitation distributions
export PERT, ModifiedPERT, Metalog, BoundedKumaraswamy, Trapezoidal, BoundedLogitNormal,
    SplitNormal, EmpiricalContinuous, EmpiricalDiscrete
export fit_pert_quantiles, is_feasible_metalog, fit_metalog, fit_split_normal

# Two-dimensional (second-order) Monte Carlo (CRAN mc2d)
export MCNode, MCModel, MCSummary, TornadoResult, TornadoUncertaintyResult, MCSensitivityVOI
export mc_type, mc_dims, ndvar, ndunc, nvariates
export mc_data, mc_stoc, mc_probtree, mc_apply, cor_nodes
export mc_summary, mc_ecdf_envelope, mc_prob, tornado_variability, tornado_uncertainty

# Conditional-quantile elicitation & asymmetric proxy-taxon transfer-bias shifts
export ConditionalQuantileJudgement, ConditionalElicitationModel
export fit_conditional_quantiles, conditional_quantile, sample_conditional
export ProxyTransferShift, TransferBiasEnvelope
export apply_transfer_bias, sample_transfer_draws

# Individual distribution fitting & IDEA four-step protocol
export QuantileJudgement, RouletteJudgement, FittedElicitation, IDEAEstimate,
    RescaledIDEAEstimate, IDEASummary
export roulette_to_quantiles, fit_elicited_distribution, fit_beta_pert,
    idea_four_step_rescale, idea_aggregate

# IDEA / SHELF workshop collection, facilitator feedback, calibration scoring, herding & I/O
export ElicitationQuestion, ExpertProfile, ElicitationWorkshop, WorkshopFeedbackReport,
    ExpertIDEAScore, IDEATargetComparison, IDEAScorecard,
    QuestionRoundDiagnostic, IDEARoundDiagnostics
export record_response!, workshop_responses, write_idea_template_csv,
    read_idea_responses_csv, import_idea_csv!, write_idea_responses_csv,
    write_workshop_json, read_workshop_json, idea_estimates_from_table,
    facilitator_feedback_report, render_feedback_markdown, score_idea_panel,
    idea_round_diagnostics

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
    mc_to_sample_belief, transfer_to_credal_set, mc_decision_problem, mc_guardrail_audit,
    mc_evsi, mc_sensitivity_vs_voi, elicited_cpt_to_factor, bind_elicited_cpt,
    check_bn_cpt_compatibility, elicitation_coarsening_bound

include("errors.jl")
include("fitting.jl")
include("distributions.jl")
include("cooke.jl")
include("pooling.jl")
include("cpt.jl")
include("mcda_weights.jl")
include("workshop.jl")
include("mc2d.jl")
include("conditional.jl")
include("transfer.jl")
include("interfaces.jl")

end # module ExpertElicitation
