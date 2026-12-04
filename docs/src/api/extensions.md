# Ecosystem Interfaces, Extensions and Exceptions

```@meta
CurrentModule = ExpertElicitation
```

## Package Module

```@docs
ExpertElicitation
```

## `EcologicalInterfaces` Prior Adapter

```@docs
ElicitedPrior
```

## Weak-Dependency Extension Entry Points

```@docs
experts_to_credal_set
elicited_sample_belief
elicited_additive_utility
mc_to_sample_belief
transfer_to_credal_set
mc_decision_problem
mc_guardrail_audit
mc_evsi
mc_sensitivity_vs_voi
elicited_cpt_to_factor
bind_elicited_cpt
check_bn_cpt_compatibility
elicitation_coarsening_bound
```

## Typed Exception Hierarchy

```@docs
ElicitationError
QuantileOrderError
AHPConsistencyError
ElicitationFitError
MissingElicitationExtensionError
```
