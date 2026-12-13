# SHELF elicitation, external Bayesianity of opinion pooling, and catchment ecological health Bayesian network CPTs
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: SHELF quantile, roulette, and Modified Beta-PERT
  fitting](#part-1-shelf-quantile-roulette-and-modified-beta-pert-fitting)
- [Part 2: Opinion pooling, Law of Total Variance, and inter-expert
  disagreement](#part-2-opinion-pooling-law-of-total-variance-and-inter-expert-disagreement)
- [Part 3: Exact external Bayesianity — LogarithmicPool
  vs. LinearPool](#part-3-exact-external-bayesianity--logarithmicpool-vs-linearpool)
- [Part 4: Structured CPT elicitation and binding into
  `BayesianNetworks.jl`](#part-4-structured-cpt-elicitation-and-binding-into-bayesiannetworksjl)

## About this case study

Probabilistic ecological models — especially Bayesian belief networks
(BNs) for catchment and freshwater ecosystem management — require two
distinct forms of expert judgement:

1.  **Continuous parameter priors** elicited via the **SHELF**
    (Sheffield Elicitation Framework; **Oakley & O’Hagan 2019**)
    quantile and chips-and-bins roulette protocols, fitted by
    least-squares CDF matching and combined across experts via linear,
    logarithmic, or quantile-median pooling.
2.  **Structured conditional probability tables (CPTs)** whose raw size
    grows exponentially in the number of parents, made tractable via
    **Cain (2001)** anchor-and-interpolation, **Henrion (1989)** leaky
    Noisy-OR, **Díez (1993)** Noisy-MAX, and **Fenton, Neil & Caballero
    (2007)** truncated-normal ranked nodes.

This case study demonstrates both workflows end to end in
`ExpertElicitation.jl` for a temperate catchment ecological health
assessment:

- Fitting individual experts’ quantile and roulette judgements across
  candidate parametric families (`:auto`), plus Modified Beta-PERT
  priors.
- Decomposing linear-pool uncertainty via the exact Law of Total
  Variance and quantifying pairwise inter-expert divergence (`TV`, `JS`,
  `Wasserstein-1`).
- Demonstrating **exact external Bayesianity** of `LogarithmicPool`
  versus strict non-external-Bayesianity of `LinearPool` under field
  monitoring data.
- Building all four structured CPT families and binding them directly
  into `BayesianNetworks.jl` for exact posterior and `do`-intervention
  inference.

## Part 1: SHELF quantile, roulette, and Modified Beta-PERT fitting

Four freshwater ecologists (`hydro_1`, `eco_2`, `chem_3`, `field_4`)
assess the probability $p \in [0, 1]$ that a restored riparian buffer
reduces agricultural nitrate loading by at least 40% during wet winters:

- `hydro_1` and `eco_2` provide five quantiles
  (`[0.05, 0.25, 0.50, 0.75, 0.95]`).
- `chem_3` uses the **SHELF roulette** method, placing 20 chips across
  ten 0.1-wide bins on $[0, 1]$.
- `field_4` provides a **Modified Beta-PERT** assessment
  `(min=0.20, mode=0.58, max=0.90)` with shape concentration
  $\lambda = 4$.

``` julia
using ExpertElicitation
using BayesianNetworks
using Distributions
using LinearAlgebra
using Plots
using Random
using Statistics
using Tables
include(joinpath("..", "_common.jl"))

q_hydro = QuantileJudgement([0.05, 0.25, 0.50, 0.75, 0.95],
                            [0.24, 0.36, 0.46, 0.57, 0.73];
                            expert=:hydro_1, lower=0.0, upper=1.0,
                            variable=:nitrate_reduction_prob)
q_eco = QuantileJudgement([0.05, 0.25, 0.50, 0.75, 0.95],
                          [0.36, 0.50, 0.61, 0.72, 0.85];
                          expert=:eco_2, lower=0.0, upper=1.0,
                          variable=:nitrate_reduction_prob)
r_chem = RouletteJudgement(collect(0.0:0.1:1.0),
                           [0, 0, 1, 3, 5, 6, 3, 2, 0, 0];
                           expert=:chem_3, lower=0.0, upper=1.0,
                           variable=:nitrate_reduction_prob)

fit_hydro = fit_elicited_distribution(q_hydro; family=:auto)
fit_eco   = fit_elicited_distribution(q_eco; family=:auto)
fit_chem  = fit_elicited_distribution(r_chem; family=:beta)
fit_field = fit_beta_pert(0.20, 0.58, 0.90; lambda=4.0,
                          expert=:field_4, variable=:nitrate_reduction_prob)

# Compare SSQ across all candidate families for hydro_1
ssq_rows = [[fam, fit_hydro.all_ssq[fam]] for fam in sort(collect(keys(fit_hydro.all_ssq)))]
md_table(["Candidate family (hydro_1)", "CDF SSQ"], ssq_rows; digits=6)
```

| Candidate family (hydro_1) |  CDF SSQ |
|:---------------------------|---------:|
| `beta`                     | 0.000369 |
| `gamma`                    |  0.00038 |
| `lognormal`                | 0.001519 |
| `normal`                   | 0.000681 |
| `pert`                     | 0.014436 |
| `t`                        | 0.002234 |
| `triangular`               | 0.021397 |

``` julia
# Refit all four experts on [0, 1] with Beta (including Beta-PERT for field_4) so every
# expert has exact unit-interval support for pooling and Bayesian updating
fits_beta = [
    fit_elicited_distribution(q_hydro; family=:beta),
    fit_elicited_distribution(q_eco; family=:beta),
    fit_chem,
    fit_field,
]

exp_rows = [
    [f.expert, f.family, mean(f.distribution), std(f.distribution),
     quantile(f.distribution, 0.05), quantile(f.distribution, 0.95), f.ssq]
    for f in fits_beta
]
md_table(["Expert", "Family", "Mean", "SD", "5%", "95%", "SSQ"], exp_rows; digits=4)
```

| Expert    | Family |   Mean |     SD |     5% |    95% |    SSQ |
|:----------|-------:|-------:|-------:|-------:|-------:|-------:|
| `hydro_1` | `beta` | 0.4655 | 0.1467 | 0.2275 | 0.7113 | 0.0004 |
| `eco_2`   | `beta` | 0.6055 | 0.1517 | 0.3424 | 0.8417 | 0.0003 |
| `chem_3`  | `beta` | 0.5144 | 0.1307 | 0.2976 | 0.7288 | 0.0007 |
| `field_4` | `pert` |   0.57 | 0.1321 | 0.3488 | 0.7831 |      0 |

## Part 2: Opinion pooling, Law of Total Variance, and inter-expert disagreement

We combine the four experts with equal weights using `LinearPool`,
`LogarithmicPool`, and `MedianPool`, and compute the exact Law of Total
Variance decomposition plus pairwise divergences:

``` julia
w_eq = fill(0.25, 4)
p_lin = pool_experts(fits_beta, w_eq; method=:linear)
p_log = pool_experts(fits_beta, w_eq; method=:logarithmic)
p_med = pool_experts(fits_beta, w_eq; method=:median)

vd = variance_decomposition(p_lin)
pool_rows = [
    [:LinearPool, mean(p_lin), std(p_lin), quantile(p_lin, 0.05), quantile(p_lin, 0.50), quantile(p_lin, 0.95)],
    [:LogarithmicPool, mean(p_log), std(p_log), quantile(p_log, 0.05), quantile(p_log, 0.50), quantile(p_log, 0.95)],
    [:MedianPool, mean(p_med), std(p_med), quantile(p_med, 0.05), quantile(p_med, 0.50), quantile(p_med, 0.95)],
]
md_table(["Pool", "Mean", "SD", "5%", "50%", "95%"], pool_rows; digits=4)
```

| Pool              |   Mean |     SD |     5% |    50% |    95% |
|:------------------|-------:|-------:|-------:|-------:|-------:|
| `LinearPool`      | 0.5389 | 0.1504 | 0.2897 | 0.5398 | 0.7846 |
| `LogarithmicPool` | 0.5397 | 0.1363 | 0.3141 | 0.5398 | 0.7648 |
| `MedianPool`      | 0.5415 | 0.1329 |   0.32 | 0.5438 | 0.7559 |

``` julia
println("LinearPool Law of Total Variance:")
println("  Within-expert variance  = ", round(vd.within; digits=5))
println("  Between-expert variance = ", round(vd.between; digits=5))
println("  Total variance          = ", round(vd.total; digits=5),
        " (between fraction = ", round(100 * vd.disagreement_fraction; digits=1), "%)")

dm_tv = expert_disagreement_matrix(fits_beta; metric=:tv)
dm_js = expert_disagreement_matrix(fits_beta; metric=:js)
dm_w1 = expert_disagreement_matrix(fits_beta; metric=:wasserstein)

dis_rows = [
    [:TotalVariation, dm_tv.mean_off_diagonal, dm_tv.max_off_diagonal],
    [:JensenShannon, dm_js.mean_off_diagonal, dm_js.max_off_diagonal],
    [:Wasserstein1, dm_w1.mean_off_diagonal, dm_w1.max_off_diagonal],
]
md_table(["Disagreement metric", "Mean pairwise", "Max pairwise"], dis_rows; digits=4)
```

    LinearPool Law of Total Variance:
      Within-expert variance  = 0.01977
      Between-expert variance = 0.00285
      Total variance          = 0.02261 (between fraction = 12.6%)

| Disagreement metric | Mean pairwise | Max pairwise |
|:--------------------|--------------:|-------------:|
| `TotalVariation`    |        0.2231 |        0.358 |
| `JensenShannon`     |        0.0487 |       0.0992 |
| `Wasserstein1`      |        0.0797 |         0.14 |

``` julia
xs = collect(0.01:0.005:0.99)
plt_pool = plot(; xlabel="Nitrate reduction success probability p", ylabel="Density",
                title="Individual SHELF fits vs. Linear, Logarithmic, and Median pools")
for f in fits_beta
    plot!(plt_pool, xs, [pdf(f.distribution, x) for x in xs];
          linestyle=:dot, linewidth=1.6, label=String(f.expert))
end
plot!(plt_pool, xs, [pdf(p_lin, x) for x in xs]; color=:black, linewidth=2.6, label="LinearPool")
plot!(plt_pool, xs, [pdf(p_log, x) for x in xs]; color=:crimson, linewidth=2.6, label="LogarithmicPool")
plot!(plt_pool, xs, [pdf(p_med, x) for x in xs]; color=:teal, linewidth=2.2,
      linestyle=:dash, label="MedianPool")
png_figure(plt_pool)
```

![](02_ecology_shelf_pooling_and_cpt_elicitation_files/figure-commonmark/cell-6-output-1.png)

`LinearPool` retains the full spread of expert disagreement
(between-expert variance accounts for 12.6% of total variance), whereas
`LogarithmicPool` reinforces the region of shared support where all four
experts agree, yielding a sharper unimodal density.

## Part 3: Exact external Bayesianity — LogarithmicPool vs. LinearPool

Suppose a one-winter pilot study monitors $n = 12$ riparian
sub-catchments and observes $y = 10$ achieving the $\ge 40\%$ nitrate
reduction target (Binomial log-likelihood
$\ell(p) = 10 \ln p + 2 \ln(1 - p)$).

A pooling rule is **externally Bayesian** (Genest 1984) if pooling the
experts first and updating the pool with data gives the **exact same
posterior** as updating each expert individually and then pooling their
posteriors:

$$\mathrm{Upd}_L\bigl(\mathrm{Pool}(f_1, \dots, f_E)\bigr) \stackrel{?}{=} \mathrm{Pool}\bigl(\mathrm{Upd}_L(f_1), \dots, \mathrm{Upd}_L(f_E)\bigr).$$

Let us test both `LogarithmicPool` and `LinearPool` live:

``` julia
ll_pilot = p -> 10.0 * log(p) + 2.0 * log(1.0 - p)

# LogarithmicPool: Pool -> Update vs Update -> Pool
log_pool_then_upd = bayesian_update(p_log, ll_pilot)
upd_indiv = [bayesian_update(f, ll_pilot) for f in fits_beta]
log_upd_then_pool = pool_experts(upd_indiv, w_eq; method=:logarithmic)

# LinearPool: Pool -> Update vs Update -> Pool
lin_pool_then_upd = bayesian_update(p_lin, ll_pilot)
lin_upd_then_pool = pool_experts(upd_indiv, w_eq; method=:linear)

tv_log = distribution_divergence(log_pool_then_upd, log_upd_then_pool; metric=:tv)
tv_lin = distribution_divergence(lin_pool_then_upd, lin_upd_then_pool; metric=:tv)

eb_rows = [
    [:LogarithmicPool, mean(log_pool_then_upd), mean(log_upd_then_pool),
     abs(mean(log_pool_then_upd) - mean(log_upd_then_pool)), tv_log],
    [:LinearPool, mean(lin_pool_then_upd), mean(lin_upd_then_pool),
     abs(mean(lin_pool_then_upd) - mean(lin_upd_then_pool)), tv_lin],
]
md_table(["Pooling rule", "Mean (Pool->Update)", "Mean (Update->Pool)", "Abs Delta mean", "TV discrepancy"],
         eb_rows; digits=6)
```

| Pooling rule | Mean (Pool-\>Update) | Mean (Update-\>Pool) | Abs Delta mean | TV discrepancy |
|:---|---:|---:|---:|---:|
| `LogarithmicPool` | 0.687429 | 0.687429 | 0 | 0 |
| `LinearPool` | 0.7008 | 0.689295 | 0.011506 | 0.048471 |

``` julia
plt_eb = plot(; xlabel="Nitrate reduction success probability p", ylabel="Posterior density",
              title="External Bayesianity after pilot data (10/12 successes)")
plot!(plt_eb, xs, [pdf(log_pool_then_upd, x) for x in xs]; color=:crimson, linewidth=3.0,
      label="LogPool -> Update")
plot!(plt_eb, xs, [pdf(log_upd_then_pool, x) for x in xs]; color=:gold, linewidth=2.0,
      linestyle=:dash, label="Update -> LogPool (coincides!)")
plot!(plt_eb, xs, [pdf(lin_pool_then_upd, x) for x in xs]; color=:navy, linewidth=2.5,
      label="LinearPool -> Update")
plot!(plt_eb, xs, [pdf(lin_upd_then_pool, x) for x in xs]; color=:steelblue, linewidth=2.5,
      linestyle=:dashdot, label="Update -> LinearPool (diverges!)")
png_figure(plt_eb)
```

![](02_ecology_shelf_pooling_and_cpt_elicitation_files/figure-commonmark/cell-8-output-1.png)

The two `LogarithmicPool` posteriors overlap to machine quadrature
precision (`TV < 1e-7`), confirming exact external Bayesianity. By
contrast, `LinearPool -> Update` shifts weight automatically toward the
more optimistic experts (`eco_2`, `field_4`) whose priors gave higher
marginal likelihood to the 10/12 pilot outcome, diverging visibly from
`Update -> LinearPool`.

## Part 4: Structured CPT elicitation and binding into `BayesianNetworks.jl`

We now assemble a 10-node **Catchment Ecological Health Bayesian
Network** using all four structured CPT elicitation methods:

1.  **`cain_cpt`** (`StreamHealth | Flow, Riparian, Runoff`): reduces
    $3 \times 2 \times 2 = 12$ full probability rows to 6 anchor
    questions (50% reduction).
2.  **`noisy_or_cpt`** (`AlgalBloom | Runoff, SummerWarmth`, leak
    $= 0.04$): causal independence of eutrophication triggers.
3.  **`noisy_max_cpt`** (`MacroStress | Sediment, Pesticide`, 3 graded
    severity levels `:low`, `:medium`, `:high` + background leak):
    ordinal causal independence.
4.  **`ranked_node_cpt`**
    (`CatchmentCondition | StreamHealth, MacroStress`): Fenton, Neil &
    Caballero (2007) truncated-normal ranked node on $[0, 1]$, comparing
    `:wmean` against limiting-factor ecology (`:wmax` on the shared
    best-to-worst degradation scale).

``` julia
# 1. Cain (2001) CPT for StreamHealth
ec_health = cain_cpt([:Flow => [:high, :medium, :low],
                      :Riparian => [:intact, :degraded],
                      :Runoff => [:low, :high]],
                     [:good, :moderate, :poor],
                     [0.86, 0.11, 0.03],
                     [0.06, 0.24, 0.70],
                     [[[0.64, 0.26, 0.10], [0.40, 0.36, 0.24]],
                      [0.52, 0.30, 0.18],
                      [0.58, 0.28, 0.14]];
                     child_name=:StreamHealth)

# 2. Henrion (1989) leaky Noisy-OR for AlgalBloom
ec_bloom = noisy_or_cpt([0.25, 0.45]; leak=0.04,
                        parent_names=[:Runoff, :SummerWarmth],
                        parent_states=[[:low, :high], [:cool, :warm]],
                        child_name=:AlgalBloom,
                        child_states=[:absent, :present])

# 3. Diez (1993) 3-state Noisy-MAX for MacroStress
m_sed = [1.0 0.0 0.0; 0.35 0.50 0.15; 0.10 0.30 0.60]
m_pes = [1.0 0.0 0.0; 0.45 0.40 0.15; 0.15 0.35 0.50]
ec_stress = noisy_max_cpt([m_sed, m_pes]; leak_dist=[0.88, 0.10, 0.02],
                          parent_names=[:Sediment, :Pesticide],
                          parent_states=[[:low, :medium, :high], [:low, :medium, :high]],
                          child_name=:MacroStress,
                          child_states=[:low, :medium, :high])

# 4. Fenton et al. (2007) Ranked Node for CatchmentCondition.
# Both parents and the child share a best->worst orientation on [0, 1]
# (index 1 = best: :good health, :low stress, :high condition;
#  index 3 = worst: :poor health, :high stress, :low condition).
# Hence :wmean is symmetric in direction, while limiting-factor ecology
# (worst parent drags condition down toward index 3 / :low) uses :wmax on this scale.
ec_cond_mean = ranked_node_cpt([2.0, 1.5], [3, 3], 3;
                               function_type=:wmean, variance=0.04,
                               parent_names=[:StreamHealth, :MacroStress],
                               parent_states=[[:good, :moderate, :poor],
                                              [:low, :medium, :high]],
                               child_name=:CatchmentCondition,
                               child_states=[:high, :moderate, :low])

ec_cond_lim = ranked_node_cpt([2.0, 1.5], [3, 3], 3;
                              function_type=:wmax, variance=0.04,
                              parent_names=[:StreamHealth, :MacroStress],
                              parent_states=[[:good, :moderate, :poor],
                                             [:low, :medium, :high]],
                              child_name=:CatchmentCondition,
                              child_states=[:high, :moderate, :low])

# Construct BayesianNetworks.BayesModel and bind all elicited CPTs directly!
bn = bayesnet(:Flow => [:high, :medium, :low],
              :Riparian => [:intact, :degraded],
              :Runoff => [:low, :high],
              :SummerWarmth => [:cool, :warm],
              :Sediment => [:low, :medium, :high],
              :Pesticide => [:low, :medium, :high],
              :StreamHealth => [:good, :moderate, :poor],
              :AlgalBloom => [:absent, :present],
              :MacroStress => [:low, :medium, :high],
              :CatchmentCondition => [:high, :moderate, :low];
              mechanisms=[:StreamHealth => [:Flow, :Riparian, :Runoff],
                          :AlgalBloom => [:Runoff, :SummerWarmth],
                          :MacroStress => [:Sediment, :Pesticide],
                          :CatchmentCondition => [:StreamHealth, :MacroStress]])

m_base = BayesModel(bn)
# Check exact structural compatibility before binding
for ec in (ec_health, ec_bloom, ec_stress, ec_cond_mean)
    chk = check_bn_cpt_compatibility(m_base, ec)
    println("Compatibility for :", ec.child_name, " -> ", chk.compatible)
end

m_base = bind_cpt(m_base, [:Flow => [0.35, 0.40, 0.25],
                           :Riparian => [0.40, 0.60],
                           :Runoff => [0.45, 0.55],
                           :SummerWarmth => [0.55, 0.45],
                           :Sediment => [0.35, 0.40, 0.25],
                           :Pesticide => [0.50, 0.35, 0.15]])
m_base = bind_elicited_cpt(m_base, ec_health)
m_base = bind_elicited_cpt(m_base, ec_bloom)
m_base = bind_elicited_cpt(m_base, ec_stress)
m_base = bind_elicited_cpt(m_base, ec_cond_mean)

# Compare baseline vs. management intervention do(Riparian = :intact, Runoff = :low)
m_restore = do_intervention(do_intervention(m_base, :Riparian => :intact), :Runoff => :low)

# Also compare against the limiting-factor (:wmax on best->worst scale) CatchmentCondition CPT
m_base_lim = bind_elicited_cpt(m_base, ec_cond_lim)
m_restore_lim = do_intervention(do_intervention(m_base_lim, :Riparian => :intact), :Runoff => :low)

p_h_base = marginal(m_base, :StreamHealth)
p_h_rest = marginal(m_restore, :StreamHealth)
p_b_base = marginal(m_base, :AlgalBloom)
p_b_rest = marginal(m_restore, :AlgalBloom)
p_c_base = marginal(m_base, :CatchmentCondition)
p_c_rest = marginal(m_restore, :CatchmentCondition)
p_c_lim_base = marginal(m_base_lim, :CatchmentCondition)
p_c_lim_rest = marginal(m_restore_lim, :CatchmentCondition)

bn_rows = [
    ["P(StreamHealth = good)", probability(p_h_base, :good), probability(p_h_rest, :good)],
    ["P(StreamHealth = poor)", probability(p_h_base, :poor), probability(p_h_rest, :poor)],
    ["P(AlgalBloom = present)", probability(p_b_base, :present), probability(p_b_rest, :present)],
    ["P(CatchmentCondition = high) [wmean]", probability(p_c_base, :high), probability(p_c_rest, :high)],
    ["P(CatchmentCondition = low) [wmean]", probability(p_c_base, :low), probability(p_c_rest, :low)],
    ["P(CatchmentCondition = high) [limiting-factor]", probability(p_c_lim_base, :high), probability(p_c_lim_rest, :high)],
]
md_table(["Catchment query", "Baseline", "do(Riparian=intact, Runoff=low)"], bn_rows; digits=4)
```

    Compatibility for :StreamHealth -> true
    Compatibility for :AlgalBloom -> true
    Compatibility for :MacroStress -> true
    Compatibility for :CatchmentCondition -> true

| Catchment query | Baseline | do(Riparian=intact, Runoff=low) |
|:---|---:|---:|
| P(StreamHealth = good) | 0.3855 | 0.657 |
| P(StreamHealth = poor) | 0.3509 | 0.1105 |
| P(AlgalBloom = present) | 0.5756 | 0.2776 |
| P(CatchmentCondition = high) \[wmean\] | 0.2764 | 0.3926 |
| P(CatchmentCondition = low) \[wmean\] | 0.2661 | 0.152 |
| P(CatchmentCondition = high) \[limiting-factor\] | 0.2288 | 0.3278 |

``` julia
M_bn = [probability(p_h_base, :good)    probability(p_h_rest, :good);
        probability(p_b_base, :present) probability(p_b_rest, :present);
        probability(p_c_base, :high)    probability(p_c_rest, :high)]
plt_bn = grouped_bars(["StreamHealth=good", "AlgalBloom=present", "Condition=high"],
                      ["Baseline", "Riparian + Runoff intervention"], M_bn;
                      ylabel="Posterior probability",
                      title="Catchment BN inference from elicited Cain, Noisy-OR & Ranked-Node CPTs")
png_figure(plt_bn)
```

![](02_ecology_shelf_pooling_and_cpt_elicitation_files/figure-commonmark/cell-10-output-1.png)

Restoring intact riparian buffers and reducing agricultural runoff
raises `P(StreamHealth = good)` from 0.386 to 0.657, more than halves
algal bloom risk from 0.576 to 0.278, and lifts
`P(CatchmentCondition = high)` from 0.276 to 0.393 under `:wmean`
(versus 0.229 to 0.328 under limiting-factor aggregation, where
unresolved macroinvertebrate stress caps overall catchment recovery) —
all inferred directly in `BayesianNetworks.jl` from compact, auditable
structured expert CPTs.
