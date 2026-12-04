# ExpertElicitation.jl

Structured expert elicitation, Cooke's Classical Model, SHELF and IDEA four-step
distribution fitting, opinion pooling, structured Bayesian-network CPT construction, and
multi-criteria weight elicitation in Julia 1.13 for the `ecorecipes` ecosystem.

## Architecture and Design

- **First-class elicitation distributions**: [`PERT`](@ref) / [`ModifiedPERT`](@ref) (with
  exact credible-interval quantile matching via [`fit_pert_quantiles`](@ref)), Keelin
  (2016) [`Metalog`](@ref) ([`is_feasible_metalog`](@ref), [`fit_metalog`](@ref)),
  [`BoundedKumaraswamy`](@ref), [`Trapezoidal`](@ref), [`BoundedLogitNormal`](@ref),
  [`SplitNormal`](@ref) ([`fit_split_normal`](@ref)), and CRAN `mc2d`-compatible
  [`EmpiricalContinuous`](@ref) and [`EmpiricalDiscrete`](@ref).
- **Two-dimensional (second-order) Monte Carlo (`mc2d`)**: [`MCNode`](@ref),
  [`MCModel`](@ref), [`mc_data`](@ref), [`mc_stoc`](@ref) (with LHS and truncation),
  [`mc_probtree`](@ref), [`mc_apply`](@ref), Iman–Conover (1982) [`cor_nodes`](@ref),
  [`mc_summary`](@ref), [`mc_ecdf_envelope`](@ref), [`mc_prob`](@ref),
  [`tornado_variability`](@ref), [`tornado_uncertainty`](@ref),
  [`MCSensitivityVOI`](@ref), and one-call `DecisionAnalysis.jl` bridges
  ([`mc_to_sample_belief`](@ref), [`mc_decision_problem`](@ref),
  [`mc_guardrail_audit`](@ref), [`mc_evsi`](@ref), [`mc_sensitivity_vs_voi`](@ref)).
- **Conditional-quantile elicitation & proxy-taxon transfer-bias shifts**:
  [`ConditionalQuantileJudgement`](@ref), [`ConditionalElicitationModel`](@ref),
  [`fit_conditional_quantiles`](@ref), [`conditional_quantile`](@ref),
  [`sample_conditional`](@ref), [`ProxyTransferShift`](@ref),
  [`TransferBiasEnvelope`](@ref), [`apply_transfer_bias`](@ref),
  [`sample_transfer_draws`](@ref), and [`transfer_to_credal_set`](@ref).
- **Individual distribution fitting & IDEA protocol**: [`QuantileJudgement`](@ref),
  [`RouletteJudgement`](@ref), [`fit_elicited_distribution`](@ref) (matching
  `SHELF::fitdist`), closed-form Modified Beta-PERT ([`fit_beta_pert`](@ref)), and
  Hemming et al. (2018) four-step [`IDEAEstimate`](@ref), [`idea_four_step_rescale`](@ref),
  and [`idea_aggregate`](@ref).
- **IDEA / SHELF workshops, facilitator feedback, calibration scoring, herding diagnostics & I/O**:
  [`ElicitationWorkshop`](@ref), [`ElicitationQuestion`](@ref), [`ExpertProfile`](@ref),
  [`record_response!`](@ref), RFC-4180 CSV / dual-version JSON / `Tables.jl` I/O
  ([`write_idea_template_csv`](@ref), [`import_idea_csv!`](@ref),
  [`write_workshop_json`](@ref), [`read_workshop_json`](@ref),
  [`idea_estimates_from_table`](@ref)), anonymised Round 1 → Round 2 discussion handouts
  ([`facilitator_feedback_report`](@ref), [`render_feedback_markdown`](@ref)), Hemming
  et al. (2018) *PLOS ONE* Winkler/Cooke calibration scoring & performance-weighted IDEA
  ([`score_idea_panel`](@ref), [`IDEAScorecard`](@ref)), and behavioral convergence &
  herding diagnostics ([`QuestionRoundDiagnostic`](@ref), [`IDEARoundDiagnostics`](@ref),
  [`idea_round_diagnostics`](@ref)).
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

## Case Studies & Tutorials

- [Vignette 01 — Cooke's Classical Model and the IDEA four-step protocol](tutorials/01_ecology_cooke_classical_and_idea_elicitation.md):
  calibration seed scoring, global/item/equal-weight Decision Makers, leave-one-seed-out
  cross-validation, Round 1 → Round 2 logit-scale IDEA convergence, and `ResilienceCore`
  provenance ledgers.
- [Vignette 02 — SHELF elicitation, external Bayesianity, and catchment BN CPTs](tutorials/02_ecology_shelf_pooling_and_cpt_elicitation.md):
  quantile, chips-and-bins roulette, and Beta-PERT fitting, Law of Total Variance
  decomposition, exact external Bayesianity of `LogarithmicPool`, and Cain, Noisy-OR/MAX,
  and Ranked-Node CPT binding in `BayesianNetworks.jl`.
- [Vignette 03 — AHP, Swing, and SMARTER weights with credal decision analysis](tutorials/03_ecology_ahp_swing_and_credal_decisions.md):
  consistency-checked group MCDA weights (`AIJ`/`AIP`, Swing, ROC), `AdditiveUtility`,
  `CredalSet` ambiguity rules (`GammaMaximin`, `SmoothAmbiguity`, `EAdmissible`), and
  total-variation coarsening certificates.
- [Vignette 04 — IDEA workshop, PERT/Metalog fitting, 2D-MC QMRA, and epistemic EVPPI](tutorials/04_ecology_idea_workshop_and_mc2d_qmra.md):
  end-to-end IDEA workshop CSV/JSON I/O, anonymised facilitator handouts, Winkler & Cooke
  calibration scoring, quantile-anchored `PERT`/`Metalog`/`SplitNormal` and empirical
  distributions, CRAN `mc2d` two-dimensional Monte Carlo QMRA with Iman–Conover rank
  correlation and `mc_probtree`, decoupled `tornado_variability` vs.
  `tornado_uncertainty`, and `DecisionAnalysis.jl` epistemic EVPI & EVPPI via
  `mc_to_sample_belief`.
