# ExpertElicitation.jl

Structured expert elicitation, Cooke's Classical Model, SHELF and IDEA four-step
distribution fitting, linear/logarithmic/quantile-median opinion pooling, structured
Bayesian-network CPT elicitation (Cain, Noisy-OR/MAX, Ranked Nodes), and MCDA weight
elicitation (AHP, Swing, SMART/SMARTS/SMARTER) in Julia 1.13 for the `ecorecipes`
ecosystem.

## Place in the ecosystem

`ExpertElicitation.jl` is the Catlab-free structured expert-judgement core of the
`ecorecipes` ecosystem.

- Hard dependencies: `Distributions`, `EcologicalInterfaces` (via `[sources]` GitHub URL),
  `JSON` (`"0.21, 1"`), `Optim`, `SpecialFunctions`, `Tables`, and Julia standard libraries
  (`LinearAlgebra`, `Logging`, `Random`, `Statistics`).
- Weak-dependency extensions (`ext/`):
  - `DecisionAnalysis` -> `ExpertElicitationDecisionAnalysisExt`
    (`experts_to_credal_set`, `elicited_sample_belief`, `elicited_additive_utility`,
    `mc_to_sample_belief`, `transfer_to_credal_set`, `mc_decision_problem`,
    `mc_guardrail_audit`, `mc_evsi`, `mc_sensitivity_vs_voi`).
  - `BayesianNetworks` -> `ExpertElicitationBayesianNetworksExt`
    (`elicited_cpt_to_factor`, `bind_elicited_cpt`, `check_bn_cpt_compatibility`).
  - `ResilienceCore` -> `ExpertElicitationResilienceCoreExt`
    (`derivation_events`, `derivation_ledger`, `coarsening_bound`,
    `elicitation_coarsening_bound`).
- A planned `CategoricalExpertElicitation.jl` companion lifts opinion-pooling barycentres,
  external-Bayesianity homomorphisms, AHP reciprocal groupoids, and Noisy-OR/MAX monoid
  homomorphisms into categorical structures (`docs/src/categorical.md`).

## Invariants that must not be broken

- **Strictly Catlab-free (ADR 0009)**: zero `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export `:compose`,
  `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, `:regrets`,
  or `:ConvergenceError` (enforced by `test/test_docstrings.jl`).
- **Keep every `[sources]` entry a GitHub URL** (except `{path = ".."}` in `docs/` and
  `vignettes/` for the package itself).
- **Zero precompilation method overwrites**: public extension stubs dispatch via
  `Base.get_extension(ExpertElicitation, ...)` and throw `MissingElicitationExtensionError`
  when unloaded.
- **Immutability**: all judgement, assessment, CPT, pool, weight, and result structs are
  immutable and copy caller arrays on construction.
- **Exact external Bayesianity**: `bayesian_update(LogarithmicPool(dists, w), ll)` matches
  `LogarithmicPool([bayesian_update(d, ll) for d in dists], w)` identically, whereas
  `LinearPool` is strictly non-externally-Bayesian when experts disagree.
- **Exact AHP 1-cocycle law**: whenever `A[i,j] * A[j,k] == A[i,k]`, eigenvector and
  geometric mean weights agree to `< 1e-13` and `CR == 0`.
- **Exact Noisy-OR/MAX commutative monoid law**: parent permutations permute CPT axes
  identically; adding a dummy parent (`q = 1`) leaves probabilities invariant.
- **No `Core.Box` closures**: no method in `ExpertElicitation` may box a captured variable
  (enforced by `test/test_docstrings.jl`).
- **Deterministic randomness**: all stochastic sampling (`parameter_draws`,
  `elicited_sample_belief`) uses seeded `Random.Xoshiro`.
- **Typed exceptions (ADR 0013)**: domain errors raise concrete subtypes of
  `ElicitationError` (`QuantileOrderError`, `AHPConsistencyError`, `ElicitationFitError`,
  `MissingElicitationExtensionError`); invalid arguments raise `ArgumentError`; never call
  bare `error(...)`.

## Cross-language validation

- `validation/elicitation_reference.R` (R `SHELF` 1.13.0, `ahpsurvey` 0.4.3) and
  `validation/scipy_elicitation_reference.py` (Python `numpy` 2.0.2 / `scipy` 1.13.1)
  generate provenance-stamped JSON fixtures under `test/fixtures/validation/`.
- `test/test_validation.jl` reads only those JSON fixtures, so `Pkg.test()` requires
  neither R nor Python. Never copy GPL R source code into the package; compare numerical
  outputs only (see `validation/README.md`).

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl [--check]
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`Runic.jl` (`julia +1.13 --project=@runic -m Runic --inplace .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Every exported name owned by `ExpertElicitation` has a docstring (`test/test_docstrings.jl`)
and appears in `docs/src/api/*.md` (strict Documenter build).
