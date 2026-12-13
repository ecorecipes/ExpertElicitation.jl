# Cooke’s Classical Model (1991) and the IDEA four-step protocol (Hemming et al. 2018) in conservation ecology
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Calibration seed questions and the eight-expert panel (Cooke
  1991)](#part-1-calibration-seed-questions-and-the-eight-expert-panel-cooke-1991)
  - [Target predictions: Performance-Weighted vs. Equal-Weight
    DM](#target-predictions-performance-weighted-vs-equal-weight-dm)
- [Part 2: Leave-one-seed-out
  cross-validation](#part-2-leave-one-seed-out-cross-validation)
- [Part 3: IDEA four-step protocol — Round 1 to Round 2 convergence
  (Hemming et
  al. 2018)](#part-3-idea-four-step-protocol--round-1-to-round-2-convergence-hemming-et-al-2018)
- [Part 4: Auditable provenance ledger
  (`ResilienceCore`)](#part-4-auditable-provenance-ledger-resiliencecore)

## About this case study

Structured expert elicitation is routinely required in conservation
biology and biosecurity whenever management decisions cannot wait for
multi-year field trials. Two gold-standard protocols dominate ecological
practice:

1.  **Cooke’s Classical Model** (**Cooke 1991**, *Experts in
    Uncertainty*, Oxford University Press), which scores experts
    empirically on domain-relevant **seed (calibration) questions** with
    known realizations, combining a chi-squared statistical accuracy
    score $C(e)$ with a Shannon relative information score $I(e)$ into
    optimal performance weights
    $w_e(\alpha^*) \propto \mathbb{1}[C(e) \ge \alpha^*]\, C(e)\, I(e)$.
2.  **The IDEA four-step protocol** (**Hemming, Burgman, Hanea, McBride
    & Wintle 2018**, *“A practical guide to structured expert
    elicitation using the IDEA protocol”*, *Methods in Ecology and
    Evolution* 9:169–180,
    [doi:10.1111/2041-210X.12857](https://doi.org/10.1111/2041-210X.12857)),
    which reduces overconfidence and groupthink through **Investigate,
    Discuss, Estimate, Aggregate** rounds, rescaling each expert’s
    stated credible interval to a common target confidence level before
    equal-weighted aggregation.

This case study executes both protocols live in `ExpertElicitation.jl`
on an eight-expert conservation panel assessing (a) 5-year establishment
probability of an invasive wetland predator and (b) annual adult
survival of a reintroduced endangered amphibian, comparing Cooke’s
global-weight, item-weight, and equal-weight Decision Makers,
leave-one-seed-out cross-validation, Round 1 to Round 2 IDEA
convergence, and `ResilienceCore` provenance ledgers.

## Part 1: Calibration seed questions and the eight-expert panel (Cooke 1991)

Eight ecological experts (`e1`–`e8`) provide 5th, 50th, and 95th
percentiles (`[0.05, 0.50, 0.95]`) for ten calibration seed questions
spanning invasive-species spread rates, amphibian demography, and
wetland hydrology, plus two unknown management targets:

- `:invader_estab_5yr`: 5-year probability of invasive predator
  establishment without biosecurity intervention.
- `:amphibian_survival`: annual adult survival probability of a
  reintroduced endangered frog population.

The panel intentionally represents realistic calibration diversity
observed across Cooke’s empirical database (Colson & Cooke 2018): three
well-calibrated and informative experts (`e1`, `e2`, `e3`), two
broad/underconfident generalists (`e4`, `e5`), one mildly biased expert
(`e6`), and two severely overconfident experts (`e7`, `e8`) whose narrow
90% intervals miss most true realizations.

``` julia
using ExpertElicitation
using Distributions
using Plots
using Random
using ResilienceCore
using Statistics
using Tables
include(joinpath("..", "_common.jl"))

seeds = [
    SeedQuestion(:juve_surv,     0.42; support_low=0.0, support_high=1.0),
    SeedQuestion(:dispersal_km, 18.5;  support_low=0.0),
    SeedQuestion(:clutch_size, 320.0;  support_low=0.0),
    SeedQuestion(:meta_days,    64.0;  support_low=0.0),
    SeedQuestion(:hydro_days,  135.0;  support_low=0.0),
    SeedQuestion(:detect_prob,   0.28; support_low=0.0, support_high=1.0),
    SeedQuestion(:pred_mort,     0.56; support_low=0.0, support_high=1.0),
    SeedQuestion(:pop_growth,    1.14; support_low=0.0),
    SeedQuestion(:colon_dist,    4.2;  support_low=0.0),
    SeedQuestion(:winter_surv,   0.71; support_low=0.0, support_high=1.0),
]

targets = [
    TargetQuestion(:invader_estab_5yr; support_low=0.0, support_high=1.0),
    TargetQuestion(:amphibian_survival; support_low=0.0, support_high=1.0),
]

# Seed quantile matrices (10 x 3) and target quantile matrices (2 x 3)
q_e1_s = [0.28 0.41 0.58; 12.0 19.0 27.0; 240.0 315.0 410.0; 48.0 66.0 84.0; 100.0 132.0 175.0;
          0.16 0.29 0.44; 0.40 0.55 0.72; 0.96 1.16 1.38; 2.8 4.1 6.0; 0.56 0.72 0.85]
q_e2_s = [0.30 0.44 0.56; 13.0 18.0 25.0; 255.0 325.0 400.0; 50.0 63.0 80.0; 105.0 140.0 170.0;
          0.18 0.27 0.40; 0.44 0.58 0.70; 0.98 1.12 1.32; 3.0 4.4 5.8; 0.58 0.70 0.83]
q_e3_s = [0.25 0.40 0.60; 11.0 17.5 28.0; 220.0 310.0 420.0; 46.0 65.0 86.0; 95.0 130.0 180.0;
          0.15 0.26 0.46; 0.38 0.54 0.74; 0.92 1.15 1.42; 2.6 4.0 6.2; 0.54 0.69 0.86]
q_e4_s = [0.10 0.38 0.78;  5.0 16.0 42.0; 120.0 300.0 620.0; 30.0 60.0 115.0; 60.0 125.0 240.0;
          0.05 0.25 0.65; 0.18 0.50 0.86; 0.70 1.10 1.75; 1.2 3.8 9.5; 0.35 0.68 0.94]
q_e5_s = [0.12 0.45 0.80;  6.0 20.0 45.0; 140.0 340.0 600.0; 32.0 68.0 110.0; 65.0 145.0 235.0;
          0.06 0.30 0.62; 0.20 0.58 0.88; 0.75 1.18 1.70; 1.4 4.5 9.0; 0.38 0.74 0.93]
q_e6_s = [0.35 0.50 0.66; 16.0 24.0 34.0; 280.0 380.0 480.0; 58.0 74.0 92.0; 120.0 160.0 205.0;
          0.22 0.36 0.52; 0.48 0.64 0.78; 1.05 1.25 1.48; 3.5 5.2 7.2; 0.62 0.78 0.90]
q_e7_s = [0.50 0.55 0.60; 22.0 25.0 28.0; 360.0 390.0 420.0; 72.0 78.0 84.0; 155.0 170.0 185.0;
          0.34 0.40 0.46; 0.64 0.70 0.76; 1.24 1.32 1.40; 5.0 5.6 6.2; 0.76 0.81 0.86]
q_e8_s = [0.38 0.40 0.43; 17.0 17.8 18.2; 300.0 310.0 318.0; 58.0 61.0 63.0; 124.0 129.0 133.0;
          0.24 0.26 0.27; 0.50 0.53 0.55; 1.06 1.10 1.13; 3.6 3.9 4.1; 0.64 0.67 0.70]

# Target assessments: row 1 = invader_estab_5yr, row 2 = amphibian_survival
q_targets = [
    [0.18 0.31 0.48; 0.56 0.69 0.81],  # e1
    [0.20 0.33 0.47; 0.58 0.71 0.82],  # e2
    [0.16 0.29 0.50; 0.54 0.68 0.83],  # e3
    [0.06 0.28 0.68; 0.36 0.64 0.89],  # e4
    [0.08 0.34 0.72; 0.40 0.66 0.90],  # e5
    [0.32 0.46 0.62; 0.48 0.61 0.74],  # e6
    [0.56 0.64 0.72; 0.38 0.45 0.52],  # e7 (biased & overconfident)
    [0.26 0.30 0.34; 0.62 0.66 0.70],  # e8 (narrow & overconfident)
]

experts = [
    ExpertAssessment(Symbol(:e, i), sq, q_targets[i]; probs=[0.05, 0.50, 0.95])
    for (i, sq) in enumerate((q_e1_s, q_e2_s, q_e3_s, q_e4_s, q_e5_s, q_e6_s, q_e7_s, q_e8_s))
]

ck_global = cooke_classical_model(seeds, experts; targets, overshoot=0.10, item_weights=false)
ck_item   = cooke_classical_model(seeds, experts; targets, overshoot=0.10, item_weights=true)

rows_exp = [
    [ck_global.experts[i], ck_global.calibration[i], ck_global.information_seed[i],
     ck_global.unnormalized_weights[i], ck_global.global_weights[i],
     ck_global.equal_weights[i]]
    for i in eachindex(ck_global.experts)
]
push!(rows_exp,
      [:PW_DM_global, ck_global.dm_calibration, ck_global.dm_information_seed,
       ck_global.dm_combined_score, 1.0, 0.0])
push!(rows_exp,
      [:PW_DM_item, ck_item.dm_calibration, ck_item.dm_information_seed,
       ck_item.dm_combined_score, 1.0, 0.0])
push!(rows_exp,
      [:EW_DM, ck_global.ew_calibration, ck_global.ew_information_seed,
       ck_global.ew_combined_score, 0.0, 1.0])

md_table(["Expert / DM", "Calibration C(e)", "Info I_seed(e)", "C * I", "PW weight", "EW weight"],
         rows_exp; digits=4)
```

| Expert / DM    | Calibration C(e) | Info I_seed(e) | C \* I | PW weight | EW weight |
|:---------------|-----------------:|---------------:|-------:|----------:|----------:|
| `e1`           |           0.5505 |         0.6776 |  0.373 |    0.4491 |     0.125 |
| `e2`           |           0.5505 |         0.8311 | 0.4575 |    0.5509 |     0.125 |
| `e3`           |           0.1135 |         0.5776 |      0 |         0 |     0.125 |
| `e4`           |           0.0012 |          0.061 |      0 |         0 |     0.125 |
| `e5`           |           0.0012 |         0.0621 |      0 |         0 |     0.125 |
| `e6`           |           0.0012 |         0.6261 |      0 |         0 |     0.125 |
| `e7`           |                0 |         1.5366 |      0 |         0 |     0.125 |
| `e8`           |                0 |         2.4518 |      0 |         0 |     0.125 |
| `PW_DM_global` |           0.4735 |         0.6849 | 0.3243 |         1 |         0 |
| `PW_DM_item`   |           0.4735 |         0.6852 | 0.3244 |         1 |         0 |
| `EW_DM`        |           0.0012 |         0.1623 | 0.0002 |         0 |         1 |

Notice how Cooke’s Classical Model cleanly separates statistical
accuracy from sheer sharpness: overconfident experts `e7` and `e8`
attain the **highest raw information scores** (narrowest intervals), yet
their calibration scores collapse below $10^{-4}$, earning zero weight
under the optimal significance threshold $\alpha^* =$ 0.5505. Meanwhile,
only e1 and e2 exceed $\alpha^*$ and carry all of the weight in the
performance-weighted Decision Maker (`PW-DM`), outperforming the
Equal-Weight Decision Maker (`EW-DM`) in combined score, while e3, e4,
e5, e6, e7, e8 receive zero weight (including `e3`, whose calibration
score $C =$ 0.1135 falls below $\alpha^*$).

``` julia
plt_cal = scatter(ck_global.information_seed, ck_global.calibration;
                  xlabel="Mean seed relative information I_seed(e)",
                  ylabel="Calibration score C(e)",
                  title="Cooke calibration vs. information (optimal alpha* = $(round(ck_global.alpha_star; digits=3)))",
                  markersize=7, color=:steelblue, label="Individual experts",
                  ylims=(-0.05, 1.05))
for i in eachindex(ck_global.experts)
    annotate!(plt_cal, ck_global.information_seed[i] + 0.03,
              ck_global.calibration[i] + 0.02,
              text(String(ck_global.experts[i]), 8, :left))
end
scatter!(plt_cal, [ck_global.dm_information_seed], [ck_global.dm_calibration];
         markersize=10, markershape=:star5, color=:crimson, label="PW-DM (global)")
scatter!(plt_cal, [ck_global.ew_information_seed], [ck_global.ew_calibration];
         markersize=9, markershape=:diamond, color=:darkorange, label="EW-DM")
hline!(plt_cal, [ck_global.alpha_star]; linestyle=:dash, color=:black,
       label="Optimal threshold alpha*")
png_figure(plt_cal)
```

![](01_ecology_cooke_classical_and_idea_elicitation_files/figure-commonmark/cell-3-output-1.png)

### Target predictions: Performance-Weighted vs. Equal-Weight DM

Comparing the pooled 90% credible intervals on the two unknown
ecological targets shows the practical management consequence: including
overconfident outlier `e7` under equal weighting drags the upper tail of
invasive establishment probability upward and pulls amphibian survival
downward, whereas `PW-DM` remains tightly centred on the calibrated
consensus.

``` julia
target_rows = []
for (t, tname) in enumerate(ck_global.target_names)
    push!(target_rows, [tname, :PW_DM_global, ck_global.dm_target_quantiles[t, 1],
                        ck_global.dm_target_quantiles[t, 2], ck_global.dm_target_quantiles[t, 3],
                        ck_global.dm_target_quantiles[t, 3] - ck_global.dm_target_quantiles[t, 1]])
    push!(target_rows, [tname, :PW_DM_item, ck_item.dm_target_quantiles[t, 1],
                        ck_item.dm_target_quantiles[t, 2], ck_item.dm_target_quantiles[t, 3],
                        ck_item.dm_target_quantiles[t, 3] - ck_item.dm_target_quantiles[t, 1]])
    push!(target_rows, [tname, :EW_DM, ck_global.ew_target_quantiles[t, 1],
                        ck_global.ew_target_quantiles[t, 2], ck_global.ew_target_quantiles[t, 3],
                        ck_global.ew_target_quantiles[t, 3] - ck_global.ew_target_quantiles[t, 1]])
end
md_table(["Target", "DM", "5%", "50% (median)", "95%", "90% width"], target_rows; digits=3)
```

| Target               |             DM |    5% | 50% (median) |   95% | 90% width |
|:---------------------|---------------:|------:|-------------:|------:|----------:|
| `invader_estab_5yr`  | `PW_DM_global` | 0.182 |        0.322 | 0.479 |     0.298 |
| `invader_estab_5yr`  |   `PW_DM_item` | 0.182 |        0.322 | 0.479 |     0.298 |
| `invader_estab_5yr`  |        `EW_DM` | 0.111 |        0.349 | 0.695 |     0.583 |
| `amphibian_survival` | `PW_DM_global` | 0.561 |        0.701 | 0.819 |     0.258 |
| `amphibian_survival` |   `PW_DM_item` | 0.561 |          0.7 | 0.819 |     0.258 |
| `amphibian_survival` |        `EW_DM` | 0.396 |        0.648 | 0.857 |     0.462 |

## Part 2: Leave-one-seed-out cross-validation

In-sample optimization of $\alpha^*$ can overfit when few seed questions
are available. `cooke_cross_validate` re-runs the entire calibration and
$\alpha^*$ selection leaving out each seed question in turn, providing
an unbiased out-of-sample comparison of `PW-DM` vs. `EW-DM`:

``` julia
cv = cooke_cross_validate(seeds, experts; overshoot=0.10, item_weights=false)

cv_rows = [
    [:PW_DM_OOS, cv.pw_oos_calibration, cv.pw_oos_information, cv.pw_oos_combined],
    [:EW_DM_OOS, cv.ew_oos_calibration, cv.ew_oos_information, cv.ew_oos_combined],
]
md_table(["Out-of-sample DM", "OOS Calibration", "OOS Information", "OOS Combined"],
         cv_rows; digits=4)
```

| Out-of-sample DM | OOS Calibration | OOS Information | OOS Combined |
|:-----------------|----------------:|----------------:|-------------:|
| `PW_DM_OOS`      |          0.5505 |          0.7674 |       0.4224 |
| `EW_DM_OOS`      |          0.0012 |          0.1623 |       0.0002 |

``` julia
mean_fw = vec(mean(cv.fold_weights; dims=1))
sd_fw = vec(std(cv.fold_weights; dims=1))
plt_cv = bar(1:length(cv.experts), mean_fw; yerror=sd_fw,
             xticks=(1:length(cv.experts), String.(cv.experts)),
             xlabel="Expert", ylabel="Leave-one-seed-out weight (mean +/- SD)",
             title="Expert weight stability across 10 leave-one-seed-out folds",
             color=:teal, legend=false, ylims=(0, maximum(mean_fw .+ sd_fw) + 0.08))
png_figure(plt_cv)
```

![](01_ecology_cooke_classical_and_idea_elicitation_files/figure-commonmark/cell-6-output-1.png)

Across all ten held-out folds, `PW-DM` retains substantially higher
out-of-sample combined score (0.4224 vs. 0.0002) than `EW-DM`, and the
weight-stability bars confirm that positive weight stays concentrated on
e1 and e2, while zero weight is consistently assigned to e3, e4, e5, e6,
e7, e8 across every leave-one-seed-out fold.

## Part 3: IDEA four-step protocol — Round 1 to Round 2 convergence (Hemming et al. 2018)

When calibration seed questions are unavailable, **Hemming et
al. (2018)** recommend the structured **IDEA** protocol: experts
independently record `[Low, High, Best, Confidence%]` in Round 1,
receive anonymised visual feedback during a facilitated discussion, and
submit revised Round 2 estimates. Because individual experts report
different stated confidences (here 60%–90%), every interval is rescaled
to a common **80% credible interval** before aggregation.

For probabilities bounded on $(0, 1)$, log-odds (`scale = :logit`)
rescaling prevents rescaled intervals from colliding with 0 or 1,
whereas linear rescaling clamps at the boundary.

``` julia
# Round 1 estimates for 5-year invasive establishment probability (varied stated confidence)
r1_idea = [
    IDEAEstimate(0.18, 0.45, 0.30, 0.70; expert=:e1, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.22, 0.48, 0.34, 0.80; expert=:e2, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.15, 0.46, 0.28, 0.75; expert=:e3, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.10, 0.55, 0.26, 0.60; expert=:e4, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.14, 0.62, 0.36, 0.65; expert=:e5, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.30, 0.64, 0.48, 0.80; expert=:e6, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.52, 0.70, 0.62, 0.90; expert=:e7, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.24, 0.36, 0.30, 0.55; expert=:e8, round=1, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
]

# Round 2 post-discussion revised estimates
r2_idea = [
    IDEAEstimate(0.20, 0.46, 0.32, 0.80; expert=:e1, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.21, 0.47, 0.33, 0.80; expert=:e2, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.18, 0.48, 0.31, 0.80; expert=:e3, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.16, 0.52, 0.32, 0.80; expert=:e4, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.18, 0.54, 0.35, 0.80; expert=:e5, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.24, 0.54, 0.39, 0.80; expert=:e6, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.32, 0.58, 0.44, 0.80; expert=:e7, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
    IDEAEstimate(0.21, 0.44, 0.32, 0.80; expert=:e8, round=2, lower=0.0, upper=1.0, variable=:invader_estab_5yr),
]

idea_logit = idea_aggregate(r1_idea; round2=r2_idea, target=0.80, scale=:logit, method=:mean)
idea_lin   = idea_aggregate(r1_idea; round2=r2_idea, target=0.80, scale=:linear, method=:mean)

idea_summary_rows = [
    [:logit_80pct, idea_logit.group_low, idea_logit.group_best, idea_logit.group_high,
     idea_logit.round1_best_sd, idea_logit.round2_best_sd, 100 * idea_logit.spread_reduction],
    [:linear_80pct, idea_lin.group_low, idea_lin.group_best, idea_lin.group_high,
     idea_lin.round1_best_sd, idea_lin.round2_best_sd, 100 * idea_lin.spread_reduction],
]
md_table(["Rescaling", "Group 10%", "Group Best", "Group 90%", "R1 SD", "R2 SD", "Spread reduction (%)"],
         idea_summary_rows; digits=3)
```

| Rescaling      | Group 10% | Group Best | Group 90% | R1 SD | R2 SD | Spread reduction (%) |
|:---------------|----------:|-----------:|----------:|------:|------:|---------------------:|
| `logit_80pct`  |     0.212 |      0.348 |     0.504 | 0.123 | 0.045 |               63.128 |
| `linear_80pct` |     0.213 |      0.348 |     0.504 | 0.123 | 0.045 |               63.128 |

``` julia
n_e = length(r1_idea)
y_pos = collect(1:n_e)
plt_idea = plot(; xlabel="5-year invasive establishment probability",
                yticks=(vcat(y_pos, n_e + 1.2), vcat(String.(ck_global.experts), "IDEA Group")),
                title="IDEA four-step rescaled 80% credible intervals (Round 1 vs. Round 2)",
                xlims=(0.0, 0.85))
for i in 1:n_e
    e1 = idea_logit.round1[i]
    e2 = idea_logit.round2[i]
    plot!(plt_idea, [e1.low, e1.high], [i + 0.16, i + 0.16]; color=:gray65, linewidth=2.5,
          label=(i == 1 ? "Round 1 (80% rescaled)" : ""))
    scatter!(plt_idea, [e1.best], [i + 0.16]; color=:gray50, markersize=4, label="")
    plot!(plt_idea, [e2.low, e2.high], [i - 0.16, i - 0.16]; color=:steelblue, linewidth=3.0,
          label=(i == 1 ? "Round 2 (80% rescaled)" : ""))
    scatter!(plt_idea, [e2.best], [i - 0.16]; color=:navy, markersize=5, label="")
end
plot!(plt_idea, [idea_logit.group_low, idea_logit.group_high], [n_e + 1.2, n_e + 1.2];
      color=:crimson, linewidth=4.0, label="IDEA Group 80% CI")
scatter!(plt_idea, [idea_logit.group_best], [n_e + 1.2]; color=:crimson, markershape=:diamond,
         markersize=6, label="")
png_figure(plt_idea)
```

![](01_ecology_cooke_classical_and_idea_elicitation_files/figure-commonmark/cell-8-output-1.png)

Facilitated discussion between Round 1 and Round 2 cuts the inter-expert
standard deviation of best estimates by 63.1%, bringing the IDEA group
best estimate (`0.348`) into close alignment with Cooke’s
performance-weighted median (`0.322`) while preserving realistic
uncertainty width.

## Part 4: Auditable provenance ledger (`ResilienceCore`)

Every elicitation run can be paired with an `ElicitationProtocolCard`
and converted into a deterministic, JSON-serialisable
`ResilienceCore.ModelLedger` for ecological model auditing:

``` julia
card = ElicitationProtocolCard(; protocol=:cooke_and_idea,
                               study_name=:invasive_predator_amphibian_workshop,
                               target_variables=[:invader_estab_5yr, :amphibian_survival],
                               experts=ck_global.experts,
                               facilitator="Conservation Elicitation Panel",
                               n_rounds=2,
                               n_seed_questions=length(seeds),
                               aggregation_method=:cooke_global_weights,
                               notes="Combined Cooke 10-seed calibration and IDEA R1->R2 workshop",
                               diagnostics=Dict(:alpha_star => ck_global.alpha_star,
                                                :pw_oos_cal => cv.pw_oos_calibration,
                                                :idea_spread_reduction => idea_logit.spread_reduction))

led_ck = derivation_ledger(ck_global; name=:cooke_classical_dm)
led_idea = derivation_ledger(idea_logit; name=:idea_estab_5yr)
led_card = derivation_ledger(card)
merged = merge_ledgers(:elicitation_audit, [led_ck, led_idea, led_card],
                       DerivationEvent(:derive, :elicitation_audit;
                                       inputs=[:cooke_classical_dm, :idea_estab_5yr,
                                               card.study_name],
                                       verification=:checked_runtime, error_bound=0.0,
                                       note="Consolidated Cooke + IDEA elicitation provenance"))
println(merged)
println("Verification summary: ", verification_summary(merged))
```

    ModelLedger(:elicitation_audit, 4 events)
    Verification summary: Dict(:heuristic => 0, :unverified => 0, :proved_lean => 0, :checked_runtime => 4)

See [Vignette
02](../02_ecology_shelf_pooling_and_cpt_elicitation/02_ecology_shelf_pooling_and_cpt_elicitation.md)
for SHELF distribution fitting, exact external Bayesianity of
logarithmic pooling, and Bayesian-network CPT elicitation, and [Vignette
03](../03_ecology_ahp_swing_and_credal_decisions/03_ecology_ahp_swing_and_credal_decisions.md)
for MCDA weight elicitation and credal decision analysis.
