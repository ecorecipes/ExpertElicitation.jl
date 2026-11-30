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
elicited_cpt_to_factor
bind_elicited_cpt
check_bn_cpt_compatibility
elicitation_coarsening_bound
```

## Typed Exception Hierarchy (ADR 0013)

```@docs
ElicitationError
QuantileOrderError
AHPConsistencyError
ElicitationFitError
MissingElicitationExtensionError
```
