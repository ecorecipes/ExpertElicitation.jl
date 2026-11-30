# ExpertElicitation.jl

Structured expert elicitation, Cooke's Classical Model, SHELF and IDEA four-step
distribution fitting, opinion pooling, Bayesian-network CPT construction, and
multi-criteria weight elicitation in Julia 1.13 for the `ecorecipes` ecosystem.

## Overview

When ecological data are scarce, decisions on invasive-species risk, threatened-species
management, catchment health, and conservation prioritisation depend on structured expert
judgement. `ExpertElicitation.jl` implements the core peer-reviewed elicitation protocols
in a lean, Catlab-free Julia package with zero-overwrite weak-dependency bridges into
`DecisionAnalysis.jl`, `BayesianNetworks.jl`, and `ResilienceCore.jl`:

1. **Individual Distribution Fitting & IDEA Four-Step Protocol (`src/fitting.jl`)**:
   - SHELF quantile (`QuantileJudgement`) and chips-and-bins roulette (`RouletteJudgement`)
     least-squares CDF fitting (`fit_elicited_distribution`) across `:normal`, `:t`,
     `:lognormal`, `:gamma`, `:beta`, `:pert`, `:triangular`, and automatic `:auto`
     selection (matching `SHELF::fitdist`; Oakley & O'Hagan 2019).
   - Exact closed-form Modified Beta-PERT (`fit_beta_pert`; Clark 1962; Vose 2008).
   - Hemming et al. (2018) IDEA four-step credible interval rescaling
     (`idea_four_step_rescale`, linear and log-odds scales) and Round 1 -> Round 2
     convergence aggregation (`idea_aggregate`).
2. **Cooke's Classical Model (`src/cooke.jl`)**:
   - Exact statistical accuracy (`cooke_calibration_score`) via upper-tail chi-squared
     probabilities and Shannon relative information (`cooke_information_score`, uniform and
     log-uniform background measures on `k`-percent overshoot intrinsic ranges; Cooke 1991).
   - Global-weight, item-weight, and equal-weight Decision Makers with optimal significance
     threshold `alpha*` (`cooke_classical_model`) and leave-one-seed-out cross-validation
     (`cooke_cross_validate`).
3. **Opinion Pooling & Inter-Expert Disagreement (`src/pooling.jl`)**:
   - `LinearPool` (exact mixture CDF, bracketed quantile inversion, and Law of Total
     Variance `variance_decomposition` into within-expert vs between-expert variance).
   - `LogarithmicPool` (exact closed-form natural-parameter pooling for exponential
     families, composite Gauss–Legendre quadrature for heterogeneous panels, and exact
     external Bayesianity with `bayesian_update`).
   - `MedianPool` (robust weighted quantile-median pooling) and pairwise
     `expert_disagreement_matrix` (`:kl`, `:js`, `:tv`, `:wasserstein`).
4. **Structured CPT Elicitation (`src/cpt.jl`)**:
   - Cain (2001) anchor-and-interpolation calculator (`cain_cpt`).
   - Henrion (1989) leaky Noisy-OR (`noisy_or_cpt`) and Díez (1993) Noisy-MAX
     (`noisy_max_cpt`).
   - Fenton, Neil & Caballero (2007) truncated-normal ranked nodes (`ranked_node_cpt` with
     `:wmean`, `:wmin`, `:wmax`, `:mixminmax`).
5. **MCDA Weight Elicitation & Provenance (`src/mcda_weights.jl`)**:
   - Saaty (1980) AHP (`ahp_weights`, `ahp_group_weights` via AIJ and AIP, `SAATY_RI`,
     `ALONSO_LAMATA_RI`, CI/CR diagnostics).
   - von Winterfeldt & Edwards (1986) `swing_weights` and Edwards & Barron (1994)
     `smart_weights` (`:smart`, `:smarts`, `:smarter` ROC centroid weights).
   - Auditable `ElicitationProtocolCard` compatible with `Tables.jl` and
     `ResilienceCore.ModelLedger`.

## Weak-Dependency Extensions

- **`DecisionAnalysis.jl`**: `experts_to_credal_set`, `elicited_sample_belief`, and
  `elicited_additive_utility` propagate inter-expert disagreement into `CredalSet`,
  `GammaMaximin`, `SmoothAmbiguity`, `AdditiveUtility`, and `evpi`.
- **`BayesianNetworks.jl`**: `elicited_cpt_to_factor`, `check_bn_cpt_compatibility`, and
  `bind_elicited_cpt` bind Cain, Noisy-OR/MAX, and Ranked-Node CPTs directly into a
  `BayesModel`.
- **`ResilienceCore.jl`**: `derivation_events`, `derivation_ledger`, and
  `coarsening_bound` / `elicitation_coarsening_bound` emit auditable `ModelLedger` trails
  and worst-case total-variation fidelity certificates between individual experts and the
  pooled Decision Maker.

## Quick Example

```julia
using ExpertElicitation, Distributions

# Fit an expert's elicited survival quartiles on [0, 1]
qj = QuantileJudgement([0.25, 0.50, 0.75], [0.22, 0.35, 0.52]; lower=0.0, upper=1.0)
fit = fit_elicited_distribution(qj; family=:auto)

# Pool three experts and decompose within- vs between-expert variance
pool = pool_experts([Beta(3, 6), Beta(5, 5), Beta(7, 3)], [0.4, 0.35, 0.25]; method=:linear)
variance_decomposition(pool)

# Saaty AHP weights and consistency check
A = [1.0 2.0 4.0; 0.5 1.0 2.0; 0.25 0.5 1.0]
ahp = ahp_weights(A; criteria=[:biodiversity, :connectivity, :cost])
```

## License

MIT License (see [LICENSE](LICENSE)).
