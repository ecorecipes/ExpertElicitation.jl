# AHP, Swing, and SMARTER conservation weights with credal decision analysis and coarsening certificates
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Stakeholder MCDA weight elicitation (AHP, Swing,
  SMARTER)](#part-1-stakeholder-mcda-weight-elicitation-ahp-swing-smarter)
- [Part 2: Bridging MCDA weights to
  `DecisionAnalysis.AdditiveUtility`](#part-2-bridging-mcda-weights-to-decisionanalysisadditiveutility)
- [Part 3: Propagating inter-expert disagreement into
  `DecisionAnalysis.CredalSet`](#part-3-propagating-inter-expert-disagreement-into-decisionanalysiscredalset)
- [Part 4: Coarsening fidelity certificates and provenance ledger
  (`ResilienceCore`)](#part-4-coarsening-fidelity-certificates-and-provenance-ledger-resiliencecore)

## About this case study

Conservation decisions combine **value judgements** (how stakeholders
weigh biodiversity, connectivity, water quality, and budget) with
**epistemic uncertainty** (where ecological experts disagree on species
recovery probabilities). Collapsing expert disagreement into a single
averaged prior hides deep uncertainty that can invert optimal management
choices.

This case study links `ExpertElicitation.jl` directly to
`DecisionAnalysis.jl` and `ResilienceCore.jl` across four integrated
stages:

1.  **Multi-criteria weight elicitation**: **Saaty (1980) AHP**
    (individual consistency diagnostics, repairing an inconsistent
    matrix with $\mathrm{CR} > 0.10$, and group AIJ vs. AIP
    aggregation), **von Winterfeldt & Edwards (1986) Swing weighting**,
    and **Edwards & Barron (1994) SMARTER** Rank Order Centroid (ROC)
    weights.
2.  **Multi-attribute additive utility**: bridging elicited stakeholder
    weights straight into `DecisionAnalysis.AdditiveUtility`
    (`elicited_additive_utility`).
3.  **Credal decision analysis under inter-expert disagreement**:
    mapping a five-expert panel directly into a
    `DecisionAnalysis.CredalSet` (`experts_to_credal_set`) and
    contrasting **$\Gamma$-Maximin**, **Smooth Ambiguity**
    (Klibanoff–Marinacci–Mukerji 2005), and **E-Admissibility** against
    pooled `FiniteBelief` / `SampleBelief` (`elicited_sample_belief`)
    expectations and exact **EVPI**.
4.  **Fidelity certificates & provenance ledgers**: emitting
    `ResilienceCore.CoarseningBound` total-variation certificates
    quantifying the worst-case fidelity loss of replacing the
    five-expert credal ensemble with a single pooled Decision Maker,
    plus a consolidated `ResilienceCore.ModelLedger`.

## Part 1: Stakeholder MCDA weight elicitation (AHP, Swing, SMARTER)

Four stakeholders (`ecologist`, `hydrologist`, `land_manager`,
`economist`) evaluate four catchment conservation criteria:
`:biodiversity`, `:connectivity`, `:water_quality`, and
`:cost_efficiency`.

First, we inspect an initially inconsistent AHP matrix
($\mathrm{CR} > 0.10$) submitted by one participant, verify how
`ahp_weights(...; strict=true)` flags it with `AHPConsistencyError`, and
compare all four consistent stakeholder matrices under AIJ (Aggregation
of Individual Judgments) and AIP (Aggregation of Individual Priorities):

``` julia
using ExpertElicitation
using DecisionAnalysis
using Distributions
using LinearAlgebra
using Plots
using Random
using ResilienceCore
using Statistics
using Tables
include(joinpath("..", "_common.jl"))

criteria = [:biodiversity, :connectivity, :water_quality, :cost_efficiency]

# An inconsistent draft matrix (circular preference bio > conn > water > bio)
A_inconsistent = [
    1.0   4.0   1/3   5.0;
    1/4   1.0   5.0   2.0;
    3.0   1/5   1.0   4.0;
    1/5   1/2   1/4   1.0
]
res_bad = ahp_weights(A_inconsistent; criteria)
println("Draft matrix: lambda_max = ", round(res_bad.lambda_max; digits=4),
        ", CR = ", round(res_bad.cr; digits=4),
        ", consistent = ", res_bad.is_consistent)

# Four consistent stakeholder matrices (all CR < 0.06)
A_eco = [
    1.0   2.0   3.0   6.0;
    1/2   1.0   2.0   4.0;
    1/3   1/2   1.0   3.0;
    1/6   1/4   1/3   1.0
]
A_hyd = [
    1.0   2.0   1/2   4.0;
    1/2   1.0   1/3   3.0;
    2.0   3.0   1.0   5.0;
    1/4   1/3   1/5   1.0
]
A_mgr = [
    1.0   2.0   2.0   2.0;
    1/2   1.0   1.0   1.0;
    1/2   1.0   1.0   1.0;
    1/2   1.0   1.0   1.0
]
A_ecn = [
    1.0   2.0   1.0   1/2;
    1/2   1.0   1/2   1/3;
    1.0   2.0   1.0   1/2;
    2.0   3.0   2.0   1.0
]

stakeholders = [:ecologist, :hydrologist, :land_manager, :economist]
mats = [A_eco, A_hyd, A_mgr, A_ecn]

ahp_aij = ahp_group_weights(mats; aggregation=:aij, method=:eigenvector, criteria)
ahp_aip = ahp_group_weights(mats; aggregation=:aip, method=:eigenvector, criteria)

# Compare against Swing weighting and SMARTER ROC weights from the consensus ranking
sw = swing_weights([:biodiversity => 100, :water_quality => 78,
                    :connectivity => 55, :cost_efficiency => 48];
                   expected_order=[:biodiversity, :water_quality, :connectivity,
                                   :cost_efficiency])
# Reorder criteria to match AHP order for table comparison
sw_ordered = swing_weights([100, 55, 78, 48]; criteria,
                           expected_order=[:biodiversity, :water_quality, :connectivity,
                                           :cost_efficiency])
roc = smart_weights([1, 3, 2, 4]; method=:smarter, criteria)

w_rows = [
    [criteria[i], ahp_aij.weights[i], ahp_aip.weights[i],
     sw_ordered.weights[i], roc.weights[i]]
    for i in 1:4
]
md_table(["Criterion", "AHP (AIJ)", "AHP (AIP)", "Swing", "SMARTER (ROC)"], w_rows; digits=4)
```

    Draft matrix: lambda_max = 5.8955, CR = 0.702, consistent = false

| Criterion         | AHP (AIJ) | AHP (AIP) |  Swing | SMARTER (ROC) |
|:------------------|----------:|----------:|-------:|--------------:|
| `biodiversity`    |    0.3694 |    0.3688 | 0.3559 |        0.5208 |
| `connectivity`    |    0.2037 |    0.2036 | 0.1957 |        0.1458 |
| `water_quality`   |    0.2693 |    0.2697 | 0.2776 |        0.2708 |
| `cost_efficiency` |    0.1576 |    0.1579 | 0.1708 |        0.0625 |

``` julia
println("Group AHP (AIJ): lambda_max = ", round(ahp_aij.lambda_max; digits=4),
        ", CR = ", round(ahp_aij.cr; digits=4), ", consistent = ", ahp_aij.is_consistent)
println("Individual CRs:  ",
        join(["$(stakeholders[i])=$(round(ahp_aij.individual_results[i].cr; digits=4))"
              for i in 1:4], ", "))

W_mat = hcat(ahp_aij.weights, ahp_aip.weights, sw_ordered.weights, roc.weights)
plt_mcda = grouped_bars(String.(criteria),
                        ["AHP (AIJ)", "AHP (AIP)", "Swing", "SMARTER (ROC)"], W_mat;
                        ylabel="Normalised criterion weight",
                        title="Stakeholder conservation priority weights across MCDA protocols")
png_figure(plt_mcda)
```

    Group AHP (AIJ): lambda_max = 4.0059, CR = 0.0022, consistent = true
    Individual CRs:  ecologist=0.0115, hydrologist=0.0189, land_manager=0.0, economist=0.0038

![](03_ecology_ahp_swing_and_credal_decisions_files/figure-commonmark/cell-3-output-2.png)

Notice the close structural agreement between AHP AIJ (`CR = 0.0022`),
AHP AIP, and Swing weighting on `:biodiversity` (~`0.36`),
`:water_quality` (~`0.27`), `:connectivity` (~`0.20`), and
`:cost_efficiency` (~`0.16`), whereas SMARTER’s pure rank-order centroid
assigns steeper weight (`0.521`) to the top-ranked criterion because it
uses ordinal rank information alone.

## Part 2: Bridging MCDA weights to `DecisionAnalysis.AdditiveUtility`

We evaluate four candidate catchment management actions — `:status_quo`,
`:riparian_buffer`, `:wetland_corridor`, and `:intensive_restoration` —
across five discrete states of endangered-species recovery probability
(`:very_low`, `:low`, `:moderate`, `:high`, `:very_high`). Using
`elicited_additive_utility`, the AHP AIJ weights combine scaled
attribute utilities (`LinearUtility` on `[0, 1]`) into a single
multi-attribute payoff table:

``` julia
u_funcs = Dict(
    :biodiversity    => LinearUtility(:biodiversity; worst=0.0, best=100.0),
    :connectivity    => LinearUtility(:connectivity; worst=0.0, best=100.0),
    :water_quality   => LinearUtility(:water_quality; worst=0.0, best=100.0),
    :cost_efficiency => LinearUtility(:cost_efficiency; worst=0.0, best=100.0),
)

u_ahp   = elicited_additive_utility(ahp_aij, u_funcs)
u_swing = elicited_additive_utility(sw_ordered, u_funcs)

# Ecological outcomes (biodiversity, connectivity, water_quality, cost_efficiency) across
# 5 recovery-rate states s ∈ {0.10, 0.30, 0.50, 0.70, 0.90}
state_names = [:very_low, :low, :moderate, :high, :very_high]
state_grid  = [0.10, 0.30, 0.50, 0.70, 0.90]
actions     = [:status_quo, :riparian_buffer, :wetland_corridor, :intensive_restoration]

function action_outcomes(a::Symbol, r::Float64)
    if a === :status_quo
        return (; biodiversity=15.0 + 35.0 * r, connectivity=20.0 + 15.0 * r,
                water_quality=25.0 + 10.0 * r, cost_efficiency=98.0)
    elseif a === :riparian_buffer
        # Robust hedge: highest floor under grim recovery, steady moderate upside
        return (; biodiversity=50.0 + 20.0 * r, connectivity=55.0 + 15.0 * r,
                water_quality=68.0 + 14.0 * r, cost_efficiency=76.0)
    elseif a === :wetland_corridor
        # High-upside ecological wager: vulnerable if recovery fails, strongest if recovery succeeds
        return (; biodiversity=20.0 + 88.0 * r, connectivity=35.0 + 70.0 * r,
                water_quality=45.0 + 55.0 * r, cost_efficiency=66.0)
    else
        # :intensive_restoration: strong ecological gains across the board, expensive
        return (; biodiversity=45.0 + 48.0 * r, connectivity=60.0 + 30.0 * r,
                water_quality=64.0 + 26.0 * r, cost_efficiency=24.0)
    end
end

Q = [u_ahp(action_outcomes(a, r)) for a in actions, r in state_grid]
pt = PayoffTable(actions, state_names, Q)

q_rows = [vcat([actions[i]], [Q[i, j] for j in 1:5]) for i in 1:4]
md_table(vcat(["Action"], String.(state_names)), q_rows; digits=3)
```

| Action                  | very_low |   low | moderate |  high | very_high |
|:------------------------|---------:|------:|---------:|------:|----------:|
| `status_quo`            |    0.337 | 0.374 |    0.411 | 0.449 |     0.486 |
| `riparian_buffer`       |    0.614 | 0.642 |    0.671 | 0.699 |     0.728 |
| `wetland_corridor`      |    0.432 | 0.555 |    0.678 | 0.801 |     0.925 |
| `intensive_restoration` |    0.529 | 0.591 |    0.653 | 0.715 |     0.776 |

## Part 3: Propagating inter-expert disagreement into `DecisionAnalysis.CredalSet`

Five amphibian conservation experts disagree sharply on the
post-restoration recovery probability $r \in (0, 1)$: two pessimistic
field biologists (`exp_1`, `exp_2`), one moderate modeller (`exp_3`),
and two optimistic habitat specialists (`exp_4`, `exp_5`).

Rather than collapsing this disagreement prematurely,
`experts_to_credal_set` discretises every expert’s elicited Beta
distribution onto the 5-state grid as an extreme-point generator of a
`DecisionAnalysis.CredalSet`:

``` julia
expert_dists = [
    Beta(2.2, 7.5),   # exp_1: pessimistic (mean 0.23)
    Beta(3.0, 6.5),   # exp_2: cautious    (mean 0.32)
    Beta(5.0, 5.0),   # exp_3: moderate    (mean 0.50)
    Beta(7.0, 3.5),   # exp_4: optimistic  (mean 0.67)
    Beta(8.5, 2.5),   # exp_5: bullish     (mean 0.77)
]
expert_ids = [:exp_1, :exp_2, :exp_3, :exp_4, :exp_5]

credal = experts_to_credal_set(expert_dists, state_grid; state_labels=state_names)
dp_credal = DecisionProblem(pt, credal)

# Compare against the single equal-weighted linear pool & logarithmic pool
dm_lin = pool_experts(expert_dists; method=:linear, expert_names=expert_ids)
dm_log = pool_experts(expert_dists; method=:logarithmic, expert_names=expert_ids)

bel_lin = FiniteBelief(state_names,
                       extreme_points(experts_to_credal_set([dm_lin], state_grid;
                                                            state_labels=state_names))[1])
bel_log = FiniteBelief(state_names,
                       extreme_points(experts_to_credal_set([dm_log], state_grid;
                                                            state_labels=state_names))[1])

dp_lin = DecisionProblem(pt, bel_lin)
dp_log = DecisionProblem(pt, bel_log)

res_meu_lin = decide(dp_lin, MaxExpectedUtility())
res_meu_log = decide(dp_log, MaxExpectedUtility())
res_gmm     = decide(dp_credal, GammaMaximin())
res_sa_low  = decide(dp_credal, DecisionRule(SmoothAmbiguity(2.0)))
res_sa_high = decide(dp_credal, DecisionRule(SmoothAmbiguity(40.0)))
res_eadm    = decide(dp_credal, EAdmissible())

evpi_lin = evpi(dp_lin)
evpi_log = evpi(dp_log)

dec_rows = [
    ["MEU (LinearPool DM)", first_choice(res_meu_lin), maximum(res_meu_lin.scores)],
    ["MEU (LogarithmicPool DM)", first_choice(res_meu_log), maximum(res_meu_log.scores)],
    ["Smooth Ambiguity (eta = 2)", first_choice(res_sa_low), maximum(res_sa_low.scores)],
    ["Smooth Ambiguity (eta = 40)", first_choice(res_sa_high), maximum(res_sa_high.scores)],
    ["Gamma-Maximin (CredalSet)", first_choice(res_gmm), maximum(res_gmm.scores)],
    ["E-Admissible set", res_eadm.chosen, "-"],
]
md_table(["Decision rule", "Chosen action(s)", "Top score"], dec_rows; digits=4)
```

| Decision rule | Chosen action(s) | Top score |
|:---|---:|---:|
| MEU (LinearPool DM) | `wetland_corridor` | 0.6762 |
| MEU (LogarithmicPool DM) | `wetland_corridor` | 0.6825 |
| Smooth Ambiguity (eta = 2) | `riparian_buffer` | 0.6694 |
| Smooth Ambiguity (eta = 40) | `riparian_buffer` | 0.6555 |
| Gamma-Maximin (CredalSet) | `riparian_buffer` | 0.6319 |
| E-Admissible set | `riparian_buffer`, `wetland_corridor` | \- |

``` julia
println("EVPI under LinearPool DM:      ", round(evpi_lin; digits=5), " utility units")
println("EVPI under LogarithmicPool DM: ", round(evpi_log; digits=5), " utility units")

# Continuous SampleBelief directly from the LinearPool for Monte Carlo verification
sb = elicited_sample_belief(dm_lin; n_draws=2000, parameter=:recovery, rng=Xoshiro(42))
mc_means = [mean(u_ahp(action_outcomes(a, r)) for r in sb.draws.recovery) for a in actions]
println("Monte Carlo EU (2000 draws from LinearPool): ",
        join(["$(actions[i])=$(round(mc_means[i]; digits=4))" for i in 1:4], ", "))
```

    EVPI under LinearPool DM:      0.04752 utility units
    EVPI under LogarithmicPool DM: 0.0234 utility units
    Monte Carlo EU (2000 draws from LinearPool): status_quo=0.4113, riparian_buffer=0.6707, wetland_corridor=0.6783, intensive_restoration=0.6529

``` julia
# Visualise expected utility of every action across the 5 individual expert priors
E_mat = [dot(Q[a, :], extreme_points(credal)[e]) for a in 1:4, e in 1:5]
plt_eu = plot(; xticks=(1:5, String.(expert_ids)), xlabel="Individual expert prior in CredalSet",
              ylabel="Expected multi-attribute utility",
              title="Action rankings shift across individual experts in the CredalSet")
for a in 1:4
    plot!(plt_eu, 1:5, E_mat[a, :]; marker=:circle, markersize=5, label=String(actions[a]))
end
png_figure(plt_eu)
```

![](03_ecology_ahp_swing_and_credal_decisions_files/figure-commonmark/cell-7-output-1.png)

The credal sensitivity plot exposes what a single averaged prior
conceals: pessimistic experts (`exp_1`, `exp_2`) strongly favour
`:riparian_buffer` (or `:intensive_restoration` under heavy downside
protection), while optimistic experts (`exp_4`, `exp_5`) favour
`:wetland_corridor`. Consequently, `EAdmissible` preserves the genuine
policy contention, and increasing ambiguity aversion $\eta$ in
`SmoothAmbiguity` smoothly transitions from the pooled optimum toward
the $\Gamma$-Maximin choice.

## Part 4: Coarsening fidelity certificates and provenance ledger (`ResilienceCore`)

When a decision-maker collapses the five-expert credal ensemble into a
single pooled Decision Maker (`dm_lin` or `dm_log`),
`elicitation_coarsening_bound` (and `ResilienceCore.coarsening_bound`)
certifies the exact worst-case total-variation distance
$\max_e \mathrm{TV}(f_e, f_{\mathrm{DM}})$ incurred by that reduction —
and chains subsequent simplifications
(e.g. `LinearPool -> LogarithmicPool`) via `compose_bounds`:

``` julia
cb_lin = elicitation_coarsening_bound(expert_dists, dm_lin; metric=:tv,
                                      fine_model=:five_experts,
                                      coarse_model=:linear_dm)
cb_log = elicitation_coarsening_bound(expert_dists, dm_log; metric=:tv,
                                      fine_model=:five_experts,
                                      coarse_model=:log_dm)
cb_pool_shift = coarsening_bound(dm_lin, dm_log; metric=:tv,
                                 fine_model=:linear_dm,
                                 coarse_model=:log_dm)
cb_chain = compose_bounds(cb_lin, cb_pool_shift)

bound_rows = [
    ["`five_experts -> linear_dm`", cb_lin.error_bound, cb_lin.witness[:mean_distance]],
    ["`five_experts -> log_dm` (direct)", cb_log.error_bound, cb_log.witness[:mean_distance]],
    ["`linear_dm -> log_dm`", cb_pool_shift.error_bound, cb_pool_shift.error_bound],
    ["chained triangle bound (`experts -> lin -> log`)", cb_chain.error_bound, "-"],
]
md_table(["Coarsening step", "Max TV bound", "Mean TV across experts"], bound_rows; digits=4)
```

| Coarsening step | Max TV bound | Mean TV across experts |
|:---|---:|---:|
| `five_experts -> linear_dm` | 0.5248 | 0.4264 |
| `five_experts -> log_dm` (direct) | 0.6705 | 0.4481 |
| `linear_dm -> log_dm` | 0.3312 | 0.3312 |
| chained triangle bound (`experts -> lin -> log`) | 0.8559 | \- |

``` julia
card = ElicitationProtocolCard(; protocol=:ahp_swing_credal,
                               study_name=:catchment_conservation_mcda,
                               target_variables=[:recovery_prob, :mcda_weights],
                               experts=vcat(stakeholders, expert_ids),
                               facilitator="Conservation Decision Team",
                               n_rounds=2,
                               n_seed_questions=0,
                               aggregation_method=:credal_set,
                               notes="AHP AIJ + Swing MCDA weights coupled with 5-expert CredalSet",
                               diagnostics=Dict(:ahp_aij_cr => ahp_aij.cr,
                                                :max_tv_linear_dm => cb_lin.error_bound,
                                                :max_tv_log_dm => cb_log.error_bound))

led_ahp = derivation_ledger(ahp_aij; name=:stakeholder_ahp_aij)
led_sw  = derivation_ledger(sw_ordered; name=:stakeholder_swing)
led_card = derivation_ledger(card)
final_ledger = merge_ledgers(:conservation_decision_audit, [led_ahp, led_sw, led_card],
                             DerivationEvent(:coarsen, :conservation_decision_audit;
                                             inputs=[:stakeholder_ahp_aij, :stakeholder_swing,
                                                     card.study_name],
                                             witness=cb_lin,
                                             verification=:checked_runtime,
                                             error_bound=cb_lin.error_bound,
                                             note="Credal-to-DM TV fidelity certificate attached"))
println(final_ledger)
println("Total certified error bound: ", round(total_error_bound(final_ledger); digits=4))
```

    ModelLedger(:conservation_decision_audit, 4 events)
    Total certified error bound: 0.527

Notice how `cb_log.error_bound` exceeds `cb_lin.error_bound`: collapsing
disagreeing experts via logarithmic pooling discards tail support faster
(larger worst-case TV from extreme experts) than linear pooling,
quantifying exactly why credal rules (`CredalSet` + `GammaMaximin` /
`SmoothAmbiguity`) are essential whenever worst-case TV exceeds ~`0.4`.
