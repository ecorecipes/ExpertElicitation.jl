# Elicitation Distributions (PERT, Metalog, Bounded & Empirical Families)

```@meta
CurrentModule = ExpertElicitation
```

## Standard & Modified Beta-PERT (Clark 1962; Vose 2008)

```@docs
PERT
ModifiedPERT
fit_pert_quantiles
```

## Metalog Distributions (Keelin 2016)

```@docs
Metalog
is_feasible_metalog
fit_metalog
```

## Bounded & Asymmetric Three-Point Families

```@docs
BoundedKumaraswamy
Trapezoidal
BoundedLogitNormal
SplitNormal
fit_split_normal
```

## Empirical Distributions (CRAN `mc2d`)

```@docs
EmpiricalContinuous
EmpiricalDiscrete
```

## Conditional-Quantile Elicitation

```@docs
ConditionalQuantileJudgement
ConditionalElicitationModel
fit_conditional_quantiles
conditional_quantile
sample_conditional
```

## Asymmetric Proxy-Taxon Transfer-Bias Shifts

```@docs
ProxyTransferShift
TransferBiasEnvelope
apply_transfer_bias
sample_transfer_draws
```
