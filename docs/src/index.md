# ExpertElicitation.jl

Structured expert elicitation, Cooke's Classical Model, SHELF and IDEA four-step
distribution fitting, opinion pooling, structured Bayesian-network CPT construction, and
multi-criteria weight elicitation in Julia 1.13 for the `ecorecipes` ecosystem.

## Architecture and Design

- **Individual distribution fitting & IDEA protocol**: [`QuantileJudgement`](@ref),
  [`RouletteJudgement`](@ref), [`fit_elicited_distribution`](@ref) (matching
  `SHELF::fitdist`), closed-form Modified Beta-PERT ([`fit_beta_pert`](@ref)), and
  Hemming et al. (2018) four-step [`IDEAEstimate`](@ref), [`idea_four_step_rescale`](@ref),
  and [`idea_aggregate`](@ref).
- **Cooke's Classical Model**: [`SeedQuestion`](@ref), [`TargetQuestion`](@ref),
  [`ExpertAssessment`](@ref), [`cooke_calibration_score`](@ref),
  [`cooke_information_score`](@ref), [`cooke_classical_model`](@ref) (global-weight,
  item-weight, and equal-weight Decision Makers with optimal `α*`), and leave-one-seed-out
  [`cooke_cross_validate`](@ref).
- **Opinion pooling & inter-expert disagreement**: [`LinearPool`](@ref) (with exact
  Law of Total Variance [`variance_decomposition`](@ref)), [`LogarithmicPool`](@ref) (with
  exact exponential-family pooling and exact external Bayesianity via
  [`bayesian_update`](@ref)), [`MedianPool`](@ref), [`pool_experts`](@ref),
  [`distribution_divergence`](@ref), and [`expert_disagreement_matrix`](@ref).
- **Structured CPT elicitation**: [`ElicitedCPT`](@ref) from Cain (2001)
  [`cain_cpt`](@ref), Henrion (1989) [`noisy_or_cpt`](@ref), Díez (1993)
  [`noisy_max_cpt`](@ref), and Fenton, Neil & Caballero (2007) [`ranked_node_cpt`](@ref).
- **MCDA weight elicitation & provenance**: Saaty (1980) [`ahp_weights`](@ref) and
  [`ahp_group_weights`](@ref) (AIJ/AIP), von Winterfeldt & Edwards (1986)
  [`swing_weights`](@ref), Edwards & Barron (1994) [`smart_weights`](@ref) (SMART, SMARTS,
  and SMARTER ROC centroid weights), and [`ElicitationProtocolCard`](@ref).
- **Strictly Catlab-free core (ADR 0009)**: zero dependency on `Catlab`, `GATlab`, or
  `ACSets`, and zero definition or export of reserved categorical or regret identifiers;
  see the [Categorical Blueprint](categorical.md).
- **Ecosystem weak-dependency extensions**:
  - `DecisionAnalysis`: [`experts_to_credal_set`](@ref), [`elicited_sample_belief`](@ref),
    and [`elicited_additive_utility`](@ref).
  - `BayesianNetworks`: [`elicited_cpt_to_factor`](@ref), [`bind_elicited_cpt`](@ref), and
    [`check_bn_cpt_compatibility`](@ref).
  - `ResilienceCore`: `derivation_events`, `derivation_ledger`, and
    [`elicitation_coarsening_bound`](@ref).

## Quick Start

```jldoctest
julia> using ExpertElicitation

julia> pert = fit_beta_pert(0.1, 0.4, 0.9; lambda=4.0);

julia> round(pert.params.mean; digits=4)
0.4333

julia> ahp = ahp_weights([1.0 2.0 4.0; 0.5 1.0 2.0; 0.25 0.5 1.0];
                         criteria=[:biodiversity, :connectivity, :cost]);

julia> round.(ahp.weights; digits=4)
3-element Vector{Float64}:
 0.5714
 0.2857
 0.1429

julia> ahp.cr < 1e-12
true

julia> nor = noisy_or_cpt([0.2, 0.5]; leak=0.05);

julia> round(nor.table[2, 2, 2]; digits=4)
0.905
```
