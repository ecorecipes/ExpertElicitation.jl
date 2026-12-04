# Two-Dimensional (Second-Order) Monte Carlo (`mc2d`)

```@meta
CurrentModule = ExpertElicitation
```

Separates aleatory variability (`V`, dimension 1) from epistemic uncertainty (`U`,
dimension 2), matching CRAN `mc2d` (Pouillot & Delignette-Muller 2010). To bridge an
[`MCModel`](@ref) or [`MCNode`](@ref) directly into `DecisionAnalysis.SampleBelief` for
epistemic value-of-information analysis (`evpi` / `evppi`), see
[`mc_to_sample_belief`](@ref).

## Node & Model Containers

```@docs
MCNode
MCModel
mc_type
mc_dims
ndvar
ndunc
nvariates
```

## Construction, Probability Trees, Arithmetic & Rank Correlation

```@docs
mc_data
mc_stoc
mc_probtree
mc_apply
cor_nodes
```

## 2D Summaries, ECDF Envelopes, Exceedance & Tornado Sensitivity

```@docs
MCSummary
mc_summary
mc_ecdf_envelope
mc_prob
TornadoResult
tornado_variability
TornadoUncertaintyResult
tornado_uncertainty
MCSensitivityVOI
```
