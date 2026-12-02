# From an IDEA expert workshop to two-dimensional Monte Carlo QMRA and epistemic EVPPI
Simon Frost

- [About this case study](#about-this-case-study)
- [Part 1: Structured IDEA workshop, CSV/JSON I/O, facilitator feedback,
  and calibration
  scoring](#part-1-structured-idea-workshop-csvjson-io-facilitator-feedback-and-calibration-scoring)
- [Part 2: Quantile-anchored PERT, Metalog, bounded, and empirical
  distributions](#part-2-quantile-anchored-pert-metalog-bounded-and-empirical-distributions)
- [Part 3: Two-dimensional (second-order) Monte Carlo QMRA
  (`mc2d`)](#part-3-two-dimensional-second-order-monte-carlo-qmra-mc2d)
- [Part 4: Decoupled sensitivity (`tornado_variability`
  vs. `tornado_uncertainty`) and `DecisionAnalysis` epistemic
  EVPPI](#part-4-decoupled-sensitivity-tornado_variability-vs-tornado_uncertainty-and-decisionanalysis-epistemic-evppi)
- [References](#references)

## About this case study

Quantitative Microbial Risk Assessment (QMRA) in coastal shellfish
biosecurity must keep two fundamentally distinct kinds of uncertainty
separate (**Pouillot & Delignette-Muller 2010**, *International Journal
of Food Microbiology* 142:330–340):

1.  **Aleatory variability ($V$)**: irreducible heterogeneity across
    individual oyster servings, retail cold-chain storage durations,
    post-harvest ambient temperature regimes, and oyster-to-oyster
    microbial loads. Better science cannot eliminate $V$; only
    operational interventions (chilling, depuration, harvest rules) can
    reshape it.
2.  **Epistemic uncertainty ($U$)**: reducible scientific ignorance
    regarding post-storm mean pathogen concentration, 48-hour
    recirculating ultraviolet (UV) depuration efficacy, single-hit human
    oral infectivity, and harvest-program compliance. Targeted research,
    monitoring, and structured expert elicitation shrink $U$.

Collapsing $V$ and $U$ into a single one-dimensional Monte Carlo
simulation obscures both the epistemic confidence band around population
risk quantiles and which scientific uncertainties actually warrant
research investment. This case study demonstrates the complete
end-to-end workflow in `ExpertElicitation.jl` — loading `Distributions`,
`ExpertElicitation`, and `DecisionAnalysis` together with zero export
clashes — across four integrated stages:

1.  **Structured IDEA workshop management, file I/O, facilitator
    feedback, and calibration scoring** (**Hemming et al. 2018**,
    *Methods in Ecology and Evolution* 9:169–180 and *PLOS ONE*
    13(6):e0198468; **Cooke 1991**; **Winkler 1972**; **Gneiting &
    Raftery 2007**): collecting Round 1 and Round 2 judgements via
    RFC-4180 CSV templates, printing anonymised facilitator handouts
    with Tukey outlier flags and ASCII interval plots, verifying
    lossless JSON archiving, and scoring six experts on six estuarine
    calibration seeds.
2.  **First-class quantile-anchored and empirical elicitation
    distributions**: fitting modified Beta-PERT (`PERT` /
    `fit_pert_quantiles`; **Clark 1962**; **Vose 2008**), bounded and
    unbounded **Metalog** (`fit_metalog`, `is_feasible_metalog`;
    **Keelin 2016**), `SplitNormal` (`fit_split_normal`), `Trapezoidal`,
    `BoundedKumaraswamy`, and `BoundedLogitNormal` to elicited group
    estimates, alongside CRAN `mc2d`-compatible `EmpiricalContinuous`
    and `EmpiricalDiscrete` variability distributions.
3.  **Two-dimensional (second-order) Monte Carlo QMRA (`mc2d`)**:
    propagating epistemic (`:U`, Latin Hypercube) and aleatory (`:V`)
    nodes with **Iman & Conover (1982)** rank correlation (`cor_nodes`),
    hierarchical `:VU` dose–response nodes, a compliance probability
    tree (`mc_probtree`), ECDF uncertainty envelopes
    (`mc_ecdf_envelope`), and risk-threshold exceedance probabilities
    (`mc_prob`).
4.  **Decoupled sensitivity and epistemic value of information**:
    contrasting `tornado_variability` and `tornado_uncertainty` against
    exact `DecisionAnalysis.jl` **EVPI** and **EVPPI** via
    `mc_to_sample_belief`, illustrating why rank correlation on log-risk
    can invert research priorities relative to monetary value of
    information.

## Part 1: Structured IDEA workshop, CSV/JSON I/O, facilitator feedback, and calibration scoring

Following a heavy summer coastal storm (40 mm rainfall in 24 hours), a
shellfish biosecurity authority must decide whether to leave estuarine
Pacific oyster (*Crassostrea gigas*) beds open, mandate 48-hour
recirculating UV depuration, or impose a precautionary harvest closure
during a 100,000-serving harvest window.

A six-expert panel (`e1`–`e6`, automatically assigned anonymous aliases
`"E01"`–`"E06"`) completes a structured two-round **IDEA**
(*Investigate, Discuss, Estimate, Aggregate*) workshop covering **six
estuarine calibration seed questions** (`is_seed = true` with known
physical or microbiological realisations) and **three unknown epistemic
target parameters**:

- `:mean_log_conc`: mean $\log_{10}(\text{CFU/g})$ of pathogenic *Vibrio
  parahaemolyticus* in harvested oysters 24 hours post-storm (bounded on
  $[0, 6]$).
- `:depuration_log_red`: mean $\log_{10}$ pathogen reduction achieved by
  48-hour recirculating UV depuration (bounded on $[0, 4]$).
- `:dose_response_log10_r`: $\log_{10}(r)$ single-hit exponential oral
  dose–response infectivity parameter (bounded on $[-7, -2]$).

We construct the `ElicitationWorkshop`, generate a blank Round 1 CSV
questionnaire template (`write_idea_template_csv`), ingest the returned
Round 1 spreadsheets via `import_idea_csv!`, and produce an anonymised
facilitator handout for the IDEA *Discuss* phase
(`facilitator_feedback_report` and `render_feedback_markdown`):

``` julia
using Distributions
using ExpertElicitation
using DecisionAnalysis
using Plots
using Random
using Statistics
using Tables
include(joinpath("..", "_common.jl"))

seed_questions = [
    ElicitationQuestion(:oyster_filtration_l_h,
                        "Peak filtration rate of an adult Pacific oyster (Crassostrea gigas) at 20 C";
                        units="L/h", lower=0.0, upper=15.0,
                        target_confidence=0.80, scale=:linear,
                        is_seed=true, realization=4.8),
    ElicitationQuestion(:salinity_recovery_h,
                        "Estuarine salinity recovery time above 25 PSU after a 40 mm coastal storm";
                        units="hours", lower=0.0, upper=120.0,
                        target_confidence=0.80, scale=:linear,
                        is_seed=true, realization=36.0),
    ElicitationQuestion(:vibrio_doubling_min,
                        "Vibrio parahaemolyticus doubling time in raw oyster tissue at 24 C";
                        units="minutes", lower=10.0, upper=240.0,
                        target_confidence=0.80, scale=:linear,
                        is_seed=true, realization=42.0),
    ElicitationQuestion(:uv_transmittance_pct,
                        "UV-C (254 nm) transmittance through 1 cm of filtered depuration seawater";
                        units="%", lower=0.0, upper=100.0,
                        target_confidence=0.80, scale=:linear,
                        is_seed=true, realization=88.0),
    ElicitationQuestion(:shellstock_cooling_h,
                        "Time for sacked harvest oysters to cool from 22 C to below 10 C on ice";
                        units="hours", lower=0.5, upper=24.0,
                        target_confidence=0.80, scale=:linear,
                        is_seed=true, realization=6.5),
    ElicitationQuestion(:baseline_prev_pct,
                        "Summer baseline prevalence of pathogenic Vibrio spp. in unmonitored temperate beds";
                        units="%", lower=0.0, upper=100.0,
                        target_confidence=0.80, scale=:linear,
                        is_seed=true, realization=18.0),
]

target_questions = [
    ElicitationQuestion(:mean_log_conc,
                        "Mean log10(CFU/g) of pathogenic Vibrio in harvested oysters 24 h post-storm";
                        units="log10(CFU/g)", lower=0.0, upper=6.0,
                        target_confidence=0.80, scale=:linear, is_seed=false),
    ElicitationQuestion(:depuration_log_red,
                        "Mean log10 pathogen reduction from 48-h recirculating UV depuration";
                        units="log10 reduction", lower=0.0, upper=4.0,
                        target_confidence=0.80, scale=:linear, is_seed=false),
    ElicitationQuestion(:dose_response_log10_r,
                        "log10(r) single-hit exponential oral dose-response infectivity parameter";
                        units="log10(1/CFU)", lower=-7.0, upper=-2.0,
                        target_confidence=0.80, scale=:linear, is_seed=false),
]

experts = [
    ExpertProfile(:e1; domain="Estuarine microbiology"),
    ExpertProfile(:e2; domain="Shellfish depuration engineering"),
    ExpertProfile(:e3; domain="Coastal hydrology"),
    ExpertProfile(:e4; domain="Food-safety risk assessment"),
    ExpertProfile(:e5; domain="Aquaculture operations"),
    ExpertProfile(:e6; domain="Regional fisheries analysis"),
]

ws = ElicitationWorkshop("Post-Storm Shellfish Biosecurity IDEA Workshop",
                         vcat(seed_questions, target_questions);
                         experts=experts,
                         protocol=:IDEA,
                         metadata=Dict("estuary" => "Temperate Tidal Inlet",
                                       "pathogen" => "Vibrio parahaemolyticus",
                                       "facilitator" => "Coastal Biosecurity Unit"))

# Round 1 seed judgements (6 experts x 6 calibration seeds)
r1_seed_rows = [
    (:e1, :oyster_filtration_l_h, 3.8, 6.0, 4.9, 0.80, ""),
    (:e1, :salinity_recovery_h,   27.0, 43.0, 34.5, 0.80, ""),
    (:e1, :vibrio_doubling_min,   44.5, 66.0, 54.0, 0.80, ""),
    (:e1, :uv_transmittance_pct,  82.0, 93.0, 87.0, 0.80, ""),
    (:e1, :shellstock_cooling_h,  5.0, 8.6, 6.7, 0.80, ""),
    (:e1, :baseline_prev_pct,     12.0, 23.0, 17.0, 0.80, ""),

    (:e2, :oyster_filtration_l_h, 3.2, 6.6, 4.6, 0.85, ""),
    (:e2, :salinity_recovery_h,   23.0, 52.0, 38.5, 0.80, ""),
    (:e2, :vibrio_doubling_min,   29.0, 66.0, 46.0, 0.80, ""),
    (:e2, :uv_transmittance_pct,  72.0, 85.0, 79.0, 0.80, ""),
    (:e2, :shellstock_cooling_h,  4.2, 9.2, 6.1, 0.80, ""),
    (:e2, :baseline_prev_pct,     11.0, 29.0, 20.0, 0.85, ""),

    (:e3, :oyster_filtration_l_h, 2.2, 8.4, 5.2, 0.75, ""),
    (:e3, :salinity_recovery_h,   15.0, 62.0, 34.0, 0.80, ""),
    (:e3, :vibrio_doubling_min,   20.0, 84.0, 48.0, 0.80, ""),
    (:e3, :uv_transmittance_pct,  68.0, 96.0, 84.0, 0.80, ""),
    (:e3, :shellstock_cooling_h,  7.4, 14.5, 10.2, 0.80, ""),
    (:e3, :baseline_prev_pct,     7.5, 36.0, 19.5, 0.75, ""),

    (:e4, :oyster_filtration_l_h, 1.2, 11.0, 5.5, 0.80, ""),
    (:e4, :salinity_recovery_h,   10.0, 82.0, 42.0, 0.80, ""),
    (:e4, :vibrio_doubling_min,   16.0, 118.0, 50.0, 0.80, ""),
    (:e4, :uv_transmittance_pct,  52.0, 98.0, 82.0, 0.80, ""),
    (:e4, :shellstock_cooling_h,  2.0, 16.0, 7.5, 0.80, ""),
    (:e4, :baseline_prev_pct,     4.0, 52.0, 22.0, 0.80, ""),

    (:e5, :oyster_filtration_l_h, 5.4, 8.2, 6.8, 0.80, ""),
    (:e5, :salinity_recovery_h,   14.0, 30.0, 22.0, 0.80, ""),
    (:e5, :vibrio_doubling_min,   34.0, 62.0, 46.0, 0.80, ""),
    (:e5, :uv_transmittance_pct,  82.0, 95.0, 90.0, 0.80, ""),
    (:e5, :shellstock_cooling_h,  3.2, 5.8, 4.4, 0.85, ""),
    (:e5, :baseline_prev_pct,     10.0, 22.0, 15.0, 0.80, ""),

    (:e6, :oyster_filtration_l_h, 6.2, 8.4, 7.2, 0.90, ""),
    (:e6, :salinity_recovery_h,   12.0, 24.0, 18.0, 0.90, ""),
    (:e6, :vibrio_doubling_min,   65.0, 95.0, 80.0, 0.90, ""),
    (:e6, :uv_transmittance_pct,  68.0, 80.0, 74.0, 0.85, ""),
    (:e6, :shellstock_cooling_h,  2.0, 4.2, 3.0, 0.90, ""),
    (:e6, :baseline_prev_pct,     14.0, 22.0, 18.5, 0.80, ""),
]

# Round 1 target judgements (including qualitative rationales for discussion)
r1_target_rows = [
    (:e1, :mean_log_conc, 0.90, 2.00, 1.42, 0.80,
     "Post-storm sediment resuspension lifts virulent Vibrio above 1.2 log10 CFU/g."),
    (:e2, :mean_log_conc, 0.85, 1.95, 1.38, 0.85,
     "Post-rainfall depuration intake assays average 1.3-1.5 log10 CFU/g."),
    (:e3, :mean_log_conc, 0.75, 2.15, 1.40, 0.75,
     "Freshwater plume briefly lowers salinity, moderating peak Vibrio growth."),
    (:e4, :mean_log_conc, 0.50, 2.55, 1.50, 0.80,
     "Wide inter-storm variability across catchment runoff events."),
    (:e5, :mean_log_conc, 0.45, 1.30, 0.85, 0.80,
     "Tidal flushing clears suspended loads rapidly on our outer leases."),
    (:e6, :mean_log_conc, 0.25, 0.85, 0.55, 0.90,
     "Commercial harvest monitoring rarely exceeds 0.8 log10 CFU/g."),

    (:e1, :depuration_log_red, 0.95, 2.10, 1.50, 0.80,
     "Vibrio adheres to oyster digestive tubules and clears slower than E. coli."),
    (:e2, :depuration_log_red, 1.05, 2.25, 1.65, 0.85,
     "48-h UV raceways achieve ~1.5-1.8 log10 under warm summer loads."),
    (:e3, :depuration_log_red, 0.85, 2.30, 1.55, 0.75,
     "Turbidity spikes after storms slightly depress effective UV dose."),
    (:e4, :depuration_log_red, 0.70, 2.65, 1.70, 0.80,
     "Published tank trials span 0.8 to 2.5 log10 depending on salinity."),
    (:e5, :depuration_log_red, 1.45, 2.75, 2.15, 0.80,
     "Modern high-flow UV units routinely exceed 2 log10 reduction."),
    (:e6, :depuration_log_red, 2.75, 3.65, 3.25, 0.90,
     "Standard bacterial depuration guidelines quote 3+ log10 clearance."),

    (:e1, :dose_response_log10_r, -6.50, -5.25, -5.88, 0.80,
     "Anchored to human feeding trials adjusted for mixed virulent strains."),
    (:e2, :dose_response_log10_r, -6.45, -5.15, -5.80, 0.80,
     "Consistent with FDA/WHO shellfish outbreak attack-rate reconstructions."),
    (:e3, :dose_response_log10_r, -6.60, -5.30, -5.95, 0.75,
     "Environmental strains carry lower virulence fraction than clinical isolates."),
    (:e4, :dose_response_log10_r, -6.80, -4.85, -5.85, 0.80,
     "Substantial host-susceptibility and strain-virulence uncertainty."),
    (:e5, :dose_response_log10_r, -6.70, -5.75, -6.25, 0.85,
     "Most summer environmental Vibrio detections are non-pathogenic."),
    (:e6, :dose_response_log10_r, -6.90, -6.25, -6.60, 0.90,
     "Low observed outbreak incidence implies r below 5e-7."),
]

# Round 2 post-discussion revised target judgements
r2_target_rows = [
    (:e1, :mean_log_conc, 0.90, 1.98, 1.42, 0.80,
     "Maintained after reviewing outer-lease tidal dilution notes."),
    (:e2, :mean_log_conc, 0.88, 1.95, 1.40, 0.80,
     "Slightly widened lower bound for outer leases."),
    (:e3, :mean_log_conc, 0.82, 2.05, 1.42, 0.80,
     "Converged toward post-storm intake assays."),
    (:e4, :mean_log_conc, 0.65, 2.35, 1.48, 0.80,
     "Narrowed tails after discussing hydrography."),
    (:e5, :mean_log_conc, 0.65, 1.65, 1.12, 0.80,
     "Revised upward for inner-bay post-storm sediment pulses."),
    (:e6, :mean_log_conc, 0.55, 1.45, 0.98, 0.80,
     "Acknowledged storm-event spikes missed by fair-weather sampling."),

    (:e1, :depuration_log_red, 1.00, 2.10, 1.55, 0.80,
     "Slight upward adjustment for high-flow UV raceways."),
    (:e2, :depuration_log_red, 1.05, 2.20, 1.62, 0.80,
     "Confirmed consistent with 48-h Vibrio tank trials."),
    (:e3, :depuration_log_red, 0.95, 2.25, 1.58, 0.80,
     "Aligned with turbidity-adjusted UV dose."),
    (:e4, :depuration_log_red, 0.85, 2.45, 1.65, 0.80,
     "Trimmed upper bound after distinguishing Vibrio from E. coli."),
    (:e5, :depuration_log_red, 1.25, 2.50, 1.90, 0.80,
     "Revised downward recognising slower Vibrio tissue clearance."),
    (:e6, :depuration_log_red, 1.65, 2.85, 2.25, 0.80,
     "Major downward revision: coliform clearance overstates Vibrio reduction."),

    (:e1, :dose_response_log10_r, -6.48, -5.25, -5.86, 0.80,
     "Retained outbreak-calibrated range."),
    (:e2, :dose_response_log10_r, -6.42, -5.20, -5.80, 0.80,
     "Consistent with warm-season virulent strain fraction."),
    (:e3, :dose_response_log10_r, -6.55, -5.30, -5.92, 0.80,
     "Unchanged."),
    (:e4, :dose_response_log10_r, -6.70, -5.00, -5.85, 0.80,
     "Moderated extreme tails."),
    (:e5, :dose_response_log10_r, -6.60, -5.55, -6.10, 0.80,
     "Moved closer to clinical-adjusted virulent ratio."),
    (:e6, :dose_response_log10_r, -6.75, -5.80, -6.30, 0.80,
     "Widened interval to account for summer strain virulence."),
]

# Live CSV template export, Round 1 CSV ingestion, Round 2 recording, and lossless JSON archive
q_map = Dict(q.id => q for q in ws.questions)
fb_dep_r1, json_ok = mktempdir() do tmpdir
    tpl_csv = joinpath(tmpdir, "idea_round1_template.csv")
    write_idea_template_csv(tpl_csv, ws; round=1)
    println("Wrote blank Round 1 CSV template: ", countlines(tpl_csv),
            " lines (1 header + 6 experts x 9 questions)")

    # Write simulated returned Round 1 CSV and ingest via import_idea_csv!
    r1_csv = joinpath(tmpdir, "idea_round1_responses.csv")
    esc(s) = '"' * replace(String(s), "\"" => "\"\"") * '"'
    open(r1_csv, "w") do io
        println(io, "expert,question_id,round,prompt,units,lower,upper,low,high,best,confidence,rationale")
        for (exp, qid, lo, hi, best, conf, rat) in vcat(r1_seed_rows, r1_target_rows)
            q = q_map[qid]
            println(io, join([String(exp), String(qid), "1", esc(q.prompt), esc(q.units),
                              string(q.lower), string(q.upper), string(lo), string(hi),
                              string(best), string(conf), esc(rat)], ","))
        end
    end
    n_imp = import_idea_csv!(ws, r1_csv)
    println("Imported ", n_imp, " validated Round 1 responses via import_idea_csv!")

    # Anonymised Round 1 facilitator feedback report for :depuration_log_red
    fb1 = facilitator_feedback_report(ws, :depuration_log_red; round=1,
                                      anonymize=true, trim_fraction=0.20)

    # Record Round 2 revisions after facilitated discussion
    for (exp, qid, lo, hi, best, conf, rat) in r2_target_rows
        q = q_map[qid]
        record_response!(ws,
                         IDEAEstimate(lo, hi, best, conf; expert=exp, round=2,
                                      lower=q.lower, upper=q.upper, variable=qid);
                         rationale=rat)
    end

    # Verify lossless JSON archive round-trip
    ws_json = joinpath(tmpdir, "shellfish_workshop.json")
    write_workshop_json(ws_json, ws)
    ws_reloaded = read_workshop_json(ws_json)
    ok = (length(ws_reloaded.questions) == length(ws.questions)) &&
         (ws_reloaded.responses == ws.responses) &&
         (ws_reloaded.rationales == ws.rationales)
    println("Lossless JSON round-trip verified: ", ok,
            " (", length(ws_reloaded.responses), " total responses across 2 rounds)")
    return fb1, ok
end
nothing
```

    Wrote blank Round 1 CSV template: 55 lines (1 header + 6 experts x 9 questions)
    Imported 54 validated Round 1 responses via import_idea_csv!
    Lossless JSON round-trip verified: true (72 total responses across 2 rounds)

During the IDEA *Discuss* phase, the facilitator distributes an
anonymised handout built by `render_feedback_markdown`. Notice how
anonymous aliases (`E01`–`E06`) prevent seniority bias, Tukey’s
$1.5 \times \mathrm{IQR}$ rule automatically flags `E06` as an
`OUTLIER`, and the qualitative rationales immediately expose the
conceptual discrepancy (conflating *E. coli* coliform clearance with
*Vibrio* retention in oyster digestive tubules):

``` julia
fb_md = render_feedback_markdown(fb_dep_r1; width=36)
for line in split(chomp(fb_md), '\n')
    println("| ", line)
end
```

    | ## Question: `depuration_log_red` (Round 1)
    | 
    | **Prompt:** Mean log10 pathogen reduction from 48-h recirculating UV depuration
    | **Units:** log10 reduction
    | **Rescaled credible interval:** 80% (`:linear`, anonymized=true)
    | 
    | ### Group Summary
    | 
    | | Statistic | Low | Best | High |
    | | --- | ---: | ---: | ---: |
    | | Arithmetic mean | 1.299 | 1.9667 | 2.6117 |
    | | Median | 1.0176 | 1.675 | 2.5 |
    | | Trimmed mean (20%) | 1.0722 | 1.7625 | 2.4912 |
    | 
    | - Inter-expert SD (`best`): 0.6698
    | - Mean 80% interval width: 1.3127
    | 
    | ### Individual Rescaled Estimates
    | 
    | | Expert | Low | Best | High | Width | Orig Conf | Flag |
    | | --- | ---: | ---: | ---: | ---: | ---: | --- |
    | | E01 | 0.95 | 1.5 | 2.1 | 1.15 | 80.0% |  |
    | | E02 | 1.0853 | 1.65 | 2.2147 | 1.1294 | 85.0% |  |
    | | E03 | 0.8033 | 1.55 | 2.35 | 1.5467 | 75.0% |  |
    | | E04 | 0.7 | 1.7 | 2.65 | 1.95 | 80.0% |  |
    | | E05 | 1.45 | 2.15 | 2.75 | 1.3 | 80.0% |  |
    | | E06 | 2.8056 | 3.25 | 3.6056 | 0.8 | 90.0% | OUTLIER |
    | 
    | ### Credible Interval Plot (80% CI; `[---o---]` = `[low, best, high]`)
    | 
    | ```text
    | E01           |   [------o------]                  |
    | E02           |     [-----o------]                 |
    | E03           | [--------o---------]               |
    | E04           |[-----------o----------]            |
    | E05           |         [-------o-------]          |
    | E06           |                         [-----o---]| [OUTLIER]
    |               +------------------------------------+
    | Group Mean    |       [-------o-------]            |
    | Group Median  |    [-------o---------]             |
    |               0.7                              3.606
    | ```
    | 
    | ### Expert Rationales
    | 
    | - **E01**: Vibrio adheres to oyster digestive tubules and clears slower than E. coli.
    | - **E02**: 48-h UV raceways achieve ~1.5-1.8 log10 under warm summer loads.
    | - **E03**: Turbidity spikes after storms slightly depress effective UV dose.
    | - **E04**: Published tank trials span 0.8 to 2.5 log10 depending on salinity.
    | - **E05**: Modern high-flow UV units routinely exceed 2 log10 reduction.
    | - **E06**: Standard bacterial depuration guidelines quote 3+ log10 clearance.

Next, `score_idea_panel` evaluates all six experts on the six
calibration seeds using empirical 80% coverage, calibration bias, the
strictly proper **Winkler (1972) / Gneiting & Raftery (2007)** interval
score $S_\alpha(l, u; y)$ (lower is better), mean absolute error (MAE),
and **Cooke’s (1991)** optimal performance weights — following the
empirical calibration protocol of **Hemming et al. (2018, *PLOS ONE*)**
— while pairing the Round 1 seeds with Round 2 target judgements
(`round = :latest`):

``` julia
sc = score_idea_panel(ws; round=:latest, trim_fraction=0.20, distribution_family=:pert)
println("Cooke optimal significance threshold alpha* = ",
        round(sc.cooke_result.alpha_star; digits=4))

score_rows = [
    [es.expert, es.empirical_coverage, es.calibration_bias, es.mean_interval_score,
     es.mean_abs_error, es.cooke_calibration, es.cooke_information, es.performance_weight]
    for es in sc.expert_scores
]
md_table(["Expert", "80% Cov", "Bias", "Winkler score", "MAE", "Cooke C(e)",
          "Info I(e)", "Cooke weight"], score_rows; digits=3)
```

    Cooke optimal significance threshold alpha* = 0.6523

| Expert | 80% Cov |   Bias | Winkler score |    MAE | Cooke C(e) | Info I(e) | Cooke weight |
|:-------|--------:|-------:|--------------:|-------:|-----------:|----------:|-------------:|
| `e1`   |   0.833 |  0.033 |         15.05 |  2.633 |      0.652 |     0.874 |        0.527 |
| `e2`   |   0.833 |  0.033 |        22.357 |  3.017 |      0.652 |     0.575 |        0.347 |
| `e3`   |   0.833 |  0.033 |        32.019 |  2.933 |      0.652 |     0.211 |        0.127 |
| `e4`   |       1 |    0.2 |        48.633 |  4.283 |      0.133 |     0.037 |            0 |
| `e5`   |     0.5 |   -0.3 |        24.678 |  4.517 |       0.34 |     0.856 |            0 |
| `e6`   |   0.167 | -0.633 |        92.808 | 12.733 |      0.005 |     1.043 |            0 |

Three experts (`e1`, `e2`, `e3`) achieve identical empirical calibration
($5/6 = 83.3\%$ coverage, $C(e) = 0.652$), so Cooke’s model separates
them strictly by Shannon relative information $I(e)$ — rewarding
tighter, sharper credible intervals (`e1` $w = 0.527$, `e2` $w = 0.347$,
`e3` $w = 0.127$). Conversely, underconfident generalist `e4` (100%
coverage but very wide intervals, Winkler `48.6`) and overconfident
experts `e5` (50% coverage) and `e6` (16.7% coverage, Winkler `92.8`)
receive zero Cooke weight.

Comparing target-parameter aggregations across equal-weighted mean,
median, 20% trimmed mean, and Cooke-weighted IDEA shows how performance
weighting removes residual optimism from `e5` and `e6` even after Round
2 discussion:

``` julia
fmt_ci(lo, b, hi) = "$(round(b; digits=3)) [$(round(lo; digits=3)), $(round(hi; digits=3))]"
tgt_rows = [
    [tc.question_id,
     fmt_ci(tc.equal_mean_low, tc.equal_mean_best, tc.equal_mean_high),
     fmt_ci(tc.median_low, tc.median_best, tc.median_high),
     fmt_ci(tc.trimmed_mean_low, tc.trimmed_mean_best, tc.trimmed_mean_high),
     fmt_ci(tc.perf_weighted_low, tc.perf_weighted_best, tc.perf_weighted_high)]
    for tc in sc.target_comparisons
]
md_table(["Target parameter", "Equal mean (80% CI)", "Median (80% CI)",
          "20% Trimmed mean", "Cooke IDEA (80% CI)"], tgt_rows; digits=3)
```

| Target parameter | Equal mean (80% CI) | Median (80% CI) | 20% Trimmed mean | Cooke IDEA (80% CI) |
|:---|---:|---:|---:|---:|
| `mean_log_conc` | 1.303 \[0.742, 1.905\] | 1.41 \[0.735, 1.965\] | 1.34 \[0.75, 1.908\] | 1.413 \[0.868, 1.996\] |
| `depuration_log_red` | 1.758 \[1.125, 2.392\] | 1.635 \[1.025, 2.35\] | 1.688 \[1.062, 2.35\] | 1.578 \[1.001, 2.195\] |
| `dose_response_log10_r` | -5.972 \[-6.583, -5.35\] | -5.89 \[-6.575, -5.275\] | -5.932 \[-6.583, -5.325\] | -5.847 \[-6.486, -5.223\] |

``` julia
# Figure 1: (a) Round 1 -> Round 2 convergence on :depuration_log_red;
#           (b) Calibration coverage vs Winkler interval score & Cooke weight
fb_dep_r2 = facilitator_feedback_report(ws, :depuration_log_red; round=2,
                                        anonymize=true, trim_fraction=0.20)
tc_dep = sc.target_comparisons[2]

n_e = length(fb_dep_r1.estimates)
p1a = plot(; xlabel="48-h UV depuration reduction (log10 CFU/g)",
           yticks=([1, 2, 3, 4, 5, 6, 7.3, 8.3],
                   vcat(fb_dep_r1.labels, ["Equal Mean", "Cooke IDEA"])),
           xlims=(0.45, 3.85), ylims=(0.4, 9.0),
           legend=:bottomright, legendfontsize=8,
           title="(a) Round 1 to Round 2 convergence (:depuration_log_red)",
           titlefontsize=10)
for i in 1:n_e
    e1 = fb_dep_r1.estimates[i]
    e2 = fb_dep_r2.estimates[i]
    c1 = fb_dep_r1.outlier_flags[i] ? :firebrick : :gray60
    plot!(p1a, [e1.low, e1.high], [i + 0.16, i + 0.16]; color=c1, linewidth=2.5,
          label=(i == 1 ? "Round 1 (80% CI)" : (i == 6 ? "Round 1 outlier" : "")))
    scatter!(p1a, [e1.best], [i + 0.16]; color=c1, markersize=4, label="")
    plot!(p1a, [e2.low, e2.high], [i - 0.16, i - 0.16]; color=:steelblue, linewidth=3.0,
          label=(i == 1 ? "Round 2 (80% CI)" : ""))
    scatter!(p1a, [e2.best], [i - 0.16]; color=:navy, markersize=4.5, label="")
end
hline!(p1a, [6.65]; color=:gray75, linestyle=:dash, linewidth=1, label="")
plot!(p1a, [tc_dep.equal_mean_low, tc_dep.equal_mean_high], [7.3, 7.3];
      color=:darkorange, linewidth=3.5, label="Equal Mean (R2)")
scatter!(p1a, [tc_dep.equal_mean_best], [7.3]; color=:darkorange, markershape=:square,
         markersize=5, label="")
plot!(p1a, [tc_dep.perf_weighted_low, tc_dep.perf_weighted_high], [8.3, 8.3];
      color=:crimson, linewidth=3.5, label="Cooke IDEA (R2)")
scatter!(p1a, [tc_dep.perf_weighted_best], [8.3]; color=:crimson, markershape=:diamond,
         markersize=5.5, label="")

# Panel (b): Coverage vs Winkler interval score & Cooke weight
covs = [es.empirical_coverage for es in sc.expert_scores]
winks = [es.mean_interval_score for es in sc.expert_scores]
cwts = [es.performance_weight for es in sc.expert_scores]
pos_idx = findall(>(0.0), cwts)
zero_idx = findall(==(0.0), cwts)

p1b = plot(; xlabel="Empirical 80% CI coverage across 6 seeds",
           ylabel="Mean Winkler score (lower is better)",
           xlims=(0.05, 1.14), ylims=(0.0, 108.0),
           legend=:topright, legendfontsize=8,
           title="(b) Calibration coverage, Winkler & Cooke weight",
           titlefontsize=10)
vline!(p1b, [0.80]; color=:gray50, linestyle=:dash, linewidth=1.3, label="Nominal 80% target")
scatter!(p1b, covs[pos_idx], winks[pos_idx];
         markersize=5 .+ 12 .* cwts[pos_idx], color=:teal, markerstrokecolor=:black,
         label="Cooke weight > 0 (size ~ w)")
scatter!(p1b, covs[zero_idx], winks[zero_idx];
         markersize=6.5, markershape=:rect, color=:coral, markerstrokecolor=:black,
         label="Cooke weight = 0")

# Clean non-overlapping label positions for every expert
lbl_offsets = [
    (-0.055, -2.5, :right),  # e1 (0.833, 15.05)
    ( 0.045,  0.0, :left),   # e2 (0.833, 22.36)
    (-0.045,  3.0, :right),  # e3 (0.833, 32.02)
    (-0.035,  6.0, :right),  # e4 (1.000, 48.63)
    ( 0.000,  7.0, :center), # e5 (0.500, 24.68)
    ( 0.045,  0.0, :left),   # e6 (0.167, 92.81)
]
for (i, es) in enumerate(sc.expert_scores)
    dx, dy, align = lbl_offsets[i]
    tag = es.performance_weight > 0 ?
          "$(es.expert) (w=$(round(es.performance_weight; digits=2)))" :
          "$(es.expert) (w=0)"
    annotate!(p1b, covs[i] + dx, winks[i] + dy, text(tag, 8, align))
end

plt_fig1 = plot(p1a, p1b; layout=(1, 2), size=(980, 410),
                left_margin=5Plots.mm, right_margin=6Plots.mm,
                bottom_margin=5Plots.mm, top_margin=3Plots.mm)
png_figure(plt_fig1)
```

![](04_ecology_idea_workshop_and_mc2d_qmra_files/figure-commonmark/cell-6-output-1.png)

Facilitated discussion cuts the inter-expert standard deviation of best
estimates on `:depuration_log_red` by `62%` (from `0.670` in Round 1 to
`0.256` in Round 2), while Cooke weighting anchors the group best
estimate at `1.578` $\log_{10}$ reduction (`1.001–2.195`) rather than
the optimistic equal-weighted mean (`1.758`).

## Part 2: Quantile-anchored PERT, Metalog, bounded, and empirical distributions

Before building the two-dimensional Monte Carlo risk model, we translate
elicited quantiles into first-class continuous and discrete
`Distributions.jl` objects provided by `ExpertElicitation.jl`:

- **`fit_pert_quantiles`** (**Clark 1962**; **Vose 2008**): solves
  directly for `PERT(a, m, b, λ)` matching a central 80% credible
  interval and median (or mode), either from an individual
  `RescaledIDEAEstimate` or from the Cooke group quantiles.
- **`fit_metalog`** (**Keelin 2016**, *Decision Analysis* 13:243–277):
  fits exact quantile-basis distributions in doubly bounded ($[0, 4]$
  for `:depuration_log_red`) or unbounded form (`:mean_log_conc`),
  checked with `is_feasible_metalog`.
- **`fit_split_normal`**: fits the unique two-piece asymmetric normal
  matching exact `[P10, P90]` around the elicited mode.
- **`Trapezoidal`**, **`BoundedKumaraswamy`**, and
  **`BoundedLogitNormal`**: flexible bounded families on arbitrary
  finite support $[L, U]$ — here `BoundedLogitNormal` represents
  epistemic uncertainty in harvest-program UV depuration compliance on
  $[0.50, 1.00]$.
- **`EmpiricalContinuous`** (`mc2d::empiricalC`) and
  **`EmpiricalDiscrete`** (`mc2d::empiricalD`): exact piecewise-linear
  empirical serving weights (g) from a coastal shellfish dietary survey
  and discrete seasonal post-harvest temperature-abuse growth regimes
  ($\log_{10}\text{ CFU/g/h}$).

``` julia
tc_conc = sc.target_comparisons[1]
tc_dr   = sc.target_comparisons[3]

# Individual expert PERT fit directly from a RescaledIDEAEstimate
pert_e1_dep = fit_pert_quantiles(fb_dep_r2.estimates[1]; lambda=4.0, center=:mode)
println("Individual E01 Round 2 PERT support: [",
        round(pert_e1_dep.params.min; digits=3), ", ",
        round(pert_e1_dep.params.max; digits=3), "], mode=",
        round(pert_e1_dep.params.mode; digits=3))

# Group fits to Cooke-weighted [P10, P50, P90] for :depuration_log_red (bounded [0, 4])
pert_dep = fit_pert_quantiles(tc_dep.perf_weighted_low, tc_dep.perf_weighted_best,
                              tc_dep.perf_weighted_high;
                              confidence=0.80, lambda=4.0, center=:median,
                              lower=0.0, upper=4.0, expert=:cooke_dm,
                              variable=:depuration_log_red)
mlog_dep = fit_metalog([0.10, 0.50, 0.90],
                       [tc_dep.perf_weighted_low, tc_dep.perf_weighted_best,
                        tc_dep.perf_weighted_high];
                       lower=0.0, upper=4.0, expert=:cooke_dm,
                       variable=:depuration_log_red)
sn_dep = fit_split_normal(tc_dep.perf_weighted_low, tc_dep.perf_weighted_best,
                          tc_dep.perf_weighted_high;
                          confidence=0.80, expert=:cooke_dm,
                          variable=:depuration_log_red)

# Alternative bounded shapes on [0, 4] and BoundedLogitNormal compliance on [0.50, 1.00]
d_trap_dep = Trapezoidal(0.55, 1.35, 1.85, 2.75)
d_kum_dep  = BoundedKumaraswamy(3.4, 7.6, 0.0, 4.0)
d_compliance = BoundedLogitNormal(1.05, 0.70, 0.50, 1.00)

# Group fits for :mean_log_conc (bounded PERT vs unbounded Metalog & SplitNormal)
pert_conc = fit_pert_quantiles(tc_conc.perf_weighted_low, tc_conc.perf_weighted_best,
                               tc_conc.perf_weighted_high;
                               confidence=0.80, lambda=4.0, center=:median,
                               lower=0.0, upper=6.0, expert=:cooke_dm,
                               variable=:mean_log_conc)
mlog_conc = fit_metalog([0.10, 0.50, 0.90],
                        [tc_conc.perf_weighted_low, tc_conc.perf_weighted_best,
                         tc_conc.perf_weighted_high];
                        lower=-Inf, upper=Inf, expert=:cooke_dm,
                        variable=:mean_log_conc)
sn_conc = fit_split_normal(tc_conc.perf_weighted_low, tc_conc.perf_weighted_best,
                           tc_conc.perf_weighted_high;
                           confidence=0.80, expert=:cooke_dm,
                           variable=:mean_log_conc)

# Empirical variability distributions (CRAN mc2d empiricalC & empiricalD)
d_serving = EmpiricalContinuous(25.0, 320.0,
                                [45.0, 75.0, 110.0, 165.0, 230.0],
                                [0.15, 0.42, 0.70, 0.88, 0.97])
d_temp_growth = EmpiricalDiscrete([0.0, 0.04, 0.12], [0.50, 0.32, 0.18])

println("Metalog feasibility: depuration=", is_feasible_metalog(mlog_dep.distribution),
        ", mean_log_conc=", is_feasible_metalog(mlog_conc.distribution))
println("BoundedLogitNormal compliance [0.5, 1.0]: mean=", round(mean(d_compliance); digits=3),
        ", 80% CI=[", round(quantile(d_compliance, 0.10); digits=3), ", ",
        round(quantile(d_compliance, 0.90); digits=3), "]")
println("EmpiricalContinuous serving weight (g): mean=", round(mean(d_serving); digits=1),
        ", P50=", round(quantile(d_serving, 0.50); digits=1),
        ", P95=", round(quantile(d_serving, 0.95); digits=1))
println("EmpiricalDiscrete temp growth (log10/h): values=", d_temp_growth.values,
        ", probs=", d_temp_growth.probs, ", mean=", round(mean(d_temp_growth); digits=4))

# Comparison table of quantile recovery, mean, and SD for :depuration_log_red
dist_specs = [
    ("PERT (median-anchored)", pert_dep.distribution),
    ("Metalog (bounded [0, 4])", mlog_dep.distribution),
    ("SplitNormal (mode-anchored)", sn_dep.distribution),
    ("LinearPool (Cooke-weighted)", tc_dep.perf_pool),
    ("LinearPool (Equal-weighted)", tc_dep.equal_pool),
    ("Trapezoidal (flat-peak)", d_trap_dep),
    ("BoundedKumaraswamy", d_kum_dep),
]
dist_rows = [
    [nm, quantile(d, 0.10), quantile(d, 0.50), quantile(d, 0.90), mean(d), std(d)]
    for (nm, d) in dist_specs
]
md_table(["Distribution (:depuration_log_red)", "P10", "P50", "P90", "Mean", "SD"],
         dist_rows; digits=4)
```

    Individual E01 Round 2 PERT support: [0.465, 2.635], mode=1.55
    Metalog feasibility: depuration=true, mean_log_conc=true
    BoundedLogitNormal compliance [0.5, 1.0]: mean=0.861, 80% CI=[0.769, 0.938]
    EmpiricalContinuous serving weight (g): mean=98.1, P50=85.0, P95=215.6
    EmpiricalDiscrete temp growth (log10/h): values=[0.0, 0.04, 0.12], probs=[0.5, 0.32, 0.18], mean=0.0344

| Distribution (:depuration*log*red) |    P10 |    P50 |    P90 |   Mean |     SD |
|:-----------------------------------|-------:|-------:|-------:|-------:|-------:|
| PERT (median-anchored)             | 1.0006 | 1.5775 | 2.1953 | 1.5891 | 0.4459 |
| Metalog (bounded \[0, 4\])         | 1.0006 | 1.5775 | 2.1953 |  1.592 | 0.4726 |
| SplitNormal (mode-anchored)        | 1.0006 | 1.5913 | 2.1953 | 1.5951 | 0.4661 |
| LinearPool (Cooke-weighted)        | 1.0104 | 1.5799 | 2.1546 | 1.5817 | 0.4282 |
| LinearPool (Equal-weighted)        | 1.0574 | 1.7516 | 2.4657 | 1.7583 | 0.5349 |
| Trapezoidal (flat-peak)            | 1.0148 |  1.625 |  2.257 | 1.6302 | 0.4607 |
| BoundedKumaraswamy                 | 1.1341 | 1.9516 | 2.6957 | 1.9317 | 0.5928 |

Both median-anchored `PERT` and bounded `Metalog` recover the target
Cooke quantiles `(1.0006, 1.5775, 2.1953)` exactly, while differing
subtly in tail kurtosis (`SD = 0.446` vs. `0.473`). By contrast,
`LinearPool (Equal-weighted)` shifts the median upward by `+0.174`
$\log_{10}$ units and inflates dispersion (`SD = 0.535`) because it
retains the uncalibrated optimistic experts `e5` and `e6`.

``` julia
# Figure 2: 2x2 overlaid PDFs (top) & CDFs (bottom) for :depuration_log_red and :mean_log_conc
x_dep = range(0.02, 3.60; length=300)
q_dep = [tc_dep.perf_weighted_low, tc_dep.perf_weighted_best, tc_dep.perf_weighted_high]
p_q   = [0.10, 0.50, 0.90]

p2a = plot(x_dep, pdf.(pert_dep.distribution, x_dep); label="PERT (bounded)",
           color=:navy, linewidth=2.2, ylabel="Density",
           xlims=(0.0, 3.6), ylims=(0.0, 1.12), legend=:topright, legendfontsize=8,
           title="(a) :depuration_log_red — PDF", titlefontsize=10)
plot!(p2a, x_dep, pdf.(mlog_dep.distribution, x_dep); label="Metalog [0, 4]",
      color=:teal, linestyle=:dash, linewidth=2.2)
plot!(p2a, x_dep, pdf.(tc_dep.perf_pool, x_dep); label="LinearPool (Cooke)",
      color=:crimson, linewidth=2.0)
plot!(p2a, x_dep, pdf.(tc_dep.equal_pool, x_dep); label="LinearPool (Equal)",
      color=:darkorange, linestyle=:dot, linewidth=2.2)
vline!(p2a, q_dep; color=:gray60, linestyle=:dashdot, linewidth=0.9, label="")

p2c = plot(x_dep, cdf.(pert_dep.distribution, x_dep); label="",
           color=:navy, linewidth=2.2, xlabel="48-h UV reduction (log10 CFU/g)",
           ylabel="Cumulative probability", xlims=(0.0, 3.6), ylims=(0.0, 1.03),
           legend=:bottomright, legendfontsize=8,
           title="(c) :depuration_log_red — CDF & quantiles", titlefontsize=10)
plot!(p2c, x_dep, cdf.(mlog_dep.distribution, x_dep); label="",
      color=:teal, linestyle=:dash, linewidth=2.2)
plot!(p2c, x_dep, cdf.(tc_dep.perf_pool, x_dep); label="",
      color=:crimson, linewidth=2.0)
plot!(p2c, x_dep, cdf.(tc_dep.equal_pool, x_dep); label="",
      color=:darkorange, linestyle=:dot, linewidth=2.2)
scatter!(p2c, q_dep, p_q; color=:black, markersize=5.5, markerstrokecolor=:white,
         label="Elicited P10, P50, P90")

x_conc = range(0.02, 3.20; length=300)
q_conc = [tc_conc.perf_weighted_low, tc_conc.perf_weighted_best, tc_conc.perf_weighted_high]

p2b = plot(x_conc, pdf.(pert_conc.distribution, x_conc); label="PERT (median)",
           color=:navy, linewidth=2.2, ylabel="Density",
           xlims=(0.0, 3.2), ylims=(0.0, 1.12), legend=:topright, legendfontsize=8,
           title="(b) :mean_log_conc — PDF", titlefontsize=10)
plot!(p2b, x_conc, pdf.(mlog_conc.distribution, x_conc); label="Metalog (unbounded)",
      color=:teal, linestyle=:dash, linewidth=2.2)
plot!(p2b, x_conc, pdf.(sn_conc.distribution, x_conc); label="SplitNormal",
      color=:purple, linestyle=:dashdot, linewidth=2.2)
vline!(p2b, q_conc; color=:gray60, linestyle=:dashdot, linewidth=0.9, label="")

p2d = plot(x_conc, cdf.(pert_conc.distribution, x_conc); label="",
           color=:navy, linewidth=2.2, xlabel="Post-storm mean conc. (log10 CFU/g)",
           ylabel="Cumulative probability", xlims=(0.0, 3.2), ylims=(0.0, 1.03),
           legend=:bottomright, legendfontsize=8,
           title="(d) :mean_log_conc — CDF & quantiles", titlefontsize=10)
plot!(p2d, x_conc, cdf.(mlog_conc.distribution, x_conc); label="",
      color=:teal, linestyle=:dash, linewidth=2.2)
plot!(p2d, x_conc, cdf.(sn_conc.distribution, x_conc); label="",
      color=:purple, linestyle=:dashdot, linewidth=2.2)
scatter!(p2d, q_conc, p_q; color=:black, markersize=5.5, markerstrokecolor=:white,
         label="Elicited P10, P50, P90")

plt_fig2 = plot(p2a, p2b, p2c, p2d; layout=(2, 2), size=(940, 620),
                left_margin=5Plots.mm, right_margin=4Plots.mm,
                bottom_margin=4Plots.mm, top_margin=3Plots.mm)
png_figure(plt_fig2)
```

![](04_ecology_idea_workshop_and_mc2d_qmra_files/figure-commonmark/cell-8-output-1.png)

## Part 3: Two-dimensional (second-order) Monte Carlo QMRA (`mc2d`)

We now assemble the full second-order QMRA model with `nsv = 1000`
aleatory serving replicates and `nsu = 250` epistemic uncertainty
replicates, using Latin Hypercube Sampling (`lhs = true`) on every
epistemic `:U` node:

- **Epistemic `:U` nodes**: `mean_log_conc_U`, `depuration_log_red_U`,
  and `log10_r_U` drawn directly from our Cooke-weighted workshop
  `LinearPool`s, plus epistemic uncertainty in within-harvest
  oyster-to-oyster standard deviation
  `sd_log_conc_U ~ PERT(0.45, 0.65, 0.95)` and program compliance
  `compliance_U ~ BoundedLogitNormal(1.05, 0.70, 0.50, 1.00)`.
- **Aleatory `:V` nodes**: `serving_g_V` (`EmpiricalContinuous`),
  `storage_hours_V` (`PERT(1.0, 4.0, 18.0, 4.0)` truncated to
  `[0.5, 24.0]` hours via `rtrunc = true`), and `temp_regime_V`
  (`EmpiricalDiscrete`).
- **Iman–Conover (1982) rank correlation (`cor_nodes`)**: large catering
  and restaurant oyster platters spend longer in retail/display holding
  before consumption, so we impose a Spearman rank correlation
  $\rho_S = 0.65$ between `serving_g_V` and `storage_hours_V` and verify
  exact bit-for-bit preservation of both marginal distributions.
- **Hierarchical `:VU` exposure, single-hit dose–response, and
  `mc_probtree`**: raw oyster concentration
  `log_conc_raw_VU ~ Normal(mean_log_conc_U, sd_log_conc_U)` combines
  with post-harvest growth `temp_regime_V * storage_hours_V` and serving
  weight to yield raw and fully depurated illness probabilities
  $P_{\text{ill}} = 1 - \exp(-r D)$. Finally, `mc_probtree` mixes
  compliant UV-depurated servings (`compliance_U`) with untreated bypass
  servings (`1 - compliance_U`) to represent realistic harvest-program
  risk:

``` julia
nsv = 1000
nsu = 250

# Epistemic :U nodes (LHS = true) from Cooke-weighted workshop posteriors
mean_log_conc_U      = mc_stoc(tc_conc.perf_pool, :U; nsu, lhs=true, rng=Xoshiro(101))
sd_log_conc_U        = mc_stoc(PERT(0.45, 0.65, 0.95, 4.0), :U; nsu, lhs=true, rng=Xoshiro(102))
depuration_log_red_U = mc_stoc(tc_dep.perf_pool, :U; nsu, lhs=true, rng=Xoshiro(103))
log10_r_U            = mc_stoc(tc_dr.perf_pool, :U; nsu, lhs=true, rng=Xoshiro(104))
compliance_U         = mc_stoc(d_compliance, :U; nsu, lhs=true, rng=Xoshiro(105))

# Aleatory :V nodes (with inverse-CDF truncation on storage_hours_V)
serving_g_raw_V     = mc_stoc(d_serving, :V; nsv, lhs=true, rng=Xoshiro(201))
storage_hours_raw_V = mc_stoc(PERT(1.0, 4.0, 18.0, 4.0), :V; nsv, lhs=true,
                              rtrunc=true, linf=0.5, lsup=24.0, rng=Xoshiro(202))
temp_regime_V       = mc_stoc(d_temp_growth, :V; nsv, lhs=false, rng=Xoshiro(203))

# Iman-Conover rank correlation (rho_S = 0.65) between serving size and holding duration
serving_g_V, storage_hours_V = cor_nodes(serving_g_raw_V, storage_hours_raw_V;
                                         target=0.65, method=:spearman, rng=Xoshiro(204))

function spearman_cor(x, y)
    rx = Float64.(invperm(sortperm(x)))
    ry = Float64.(invperm(sortperm(y)))
    return cor(rx, ry)
end
println("Iman-Conover exact marginal preservation: serving_g=",
        sort(vec(serving_g_V.data)) == sort(vec(serving_g_raw_V.data)),
        ", storage_hours=",
        sort(vec(storage_hours_V.data)) == sort(vec(storage_hours_raw_V.data)))
println("Achieved Spearman rho(serving_g, storage_hours): before=",
        round(spearman_cor(vec(serving_g_raw_V.data), vec(storage_hours_raw_V.data)); digits=4),
        ", after=",
        round(spearman_cor(vec(serving_g_V.data), vec(storage_hours_V.data)); digits=4),
        " (target 0.65)")

# Hierarchical :VU concentration, exposure dose, and numerically stable single-hit risk
log_conc_raw_VU = mc_stoc(Normal, :VU, mean_log_conc_U, sd_log_conc_U;
                          nsv, lhs=false, rtrunc=true, linf=-2.0, lsup=7.0, rng=Xoshiro(301))
growth_V        = temp_regime_V * storage_hours_V
log_serving_V   = mc_apply(log10, serving_g_V)

log_dose_raw_VU = log_conc_raw_VU + growth_V + log_serving_V
log_dose_dep_VU = log_dose_raw_VU - depuration_log_red_U
dose_raw_VU     = mc_apply(x -> 10.0^x, log_dose_raw_VU)
dose_dep_VU     = mc_apply(x -> 10.0^x, log_dose_dep_VU)

# Exact single-hit probability P = 1 - exp(-r * D) = -expm1(-10^(log10_r + log_dose))
single_hit_risk(ld, lr) = -expm1(-10.0^(ld + lr))
risk_raw_VU = mc_apply(single_hit_risk, log_dose_raw_VU, log10_r_U)
risk_dep_VU = mc_apply(single_hit_risk, log_dose_dep_VU, log10_r_U)

# Probability tree: compliant UV depuration vs untreated bypass
risk_program_VU = mc_probtree([compliance_U, 1.0 - compliance_U],
                              [risk_dep_VU, risk_raw_VU]; rng=Xoshiro(302))

log10_risk_raw_VU  = mc_apply(x -> log10(max(x, 1e-12)), risk_raw_VU)
log10_risk_dep_VU  = mc_apply(x -> log10(max(x, 1e-12)), risk_dep_VU)
log10_risk_prog_VU = mc_apply(x -> log10(max(x, 1e-12)), risk_program_VU)

model = MCModel(
    :mean_log_conc      => mean_log_conc_U,
    :sd_log_conc        => sd_log_conc_U,
    :depuration_log_red => depuration_log_red_U,
    :log10_r            => log10_r_U,
    :compliance         => compliance_U,
    :serving_g          => serving_g_V,
    :storage_hours      => storage_hours_V,
    :temp_regime        => temp_regime_V,
    :growth             => growth_V,
    :log_conc_raw       => log_conc_raw_VU,
    :dose_raw           => dose_raw_VU,
    :dose_dep           => dose_dep_VU,
    :risk_raw           => risk_raw_VU,
    :risk_dep           => risk_dep_VU,
    :risk_program       => risk_program_VU,
    :log10_risk_raw     => log10_risk_raw_VU,
    :log10_risk_dep     => log10_risk_dep_VU,
    :log10_risk_prog    => log10_risk_prog_VU,
)

# Summarise variability moments/quantiles and P(risk > 1e-3) with 95% epistemic bounds
fmt_sci(x) = x >= 1e-2 ? string(round(x; digits=3)) :
             (x >= 1e-4 ? string(round(x; sigdigits=3)) : string(round(x; sigdigits=2)))
fmt_band(m, lo, hi) = "$(fmt_sci(m)) [$(fmt_sci(lo)), $(fmt_sci(hi))]"

sum_raw  = mc_summary(model[:risk_raw]; probs=[0.50, 0.90, 0.95, 0.99], name=:risk_raw)
sum_dep  = mc_summary(model[:risk_dep]; probs=[0.50, 0.90, 0.95, 0.99], name=:risk_dep)
sum_prog = mc_summary(model[:risk_program]; probs=[0.50, 0.90, 0.95, 0.99], name=:risk_program)

ex_raw  = mc_prob(model[:risk_raw], 1e-3; direction=:gt)
ex_dep  = mc_prob(model[:risk_dep], 1e-3; direction=:gt)
ex_prog = mc_prob(model[:risk_program], 1e-3; direction=:gt)

stat_labels = [
    ("Mean risk", 1),
    ("P50 (median serving)", 3),
    ("P90 serving", 4),
    ("P95 serving", 5),
    ("P99 serving", 6),
]
qmra_rows = Any[
    [lbl,
     fmt_band(sum_raw.median[idx], sum_raw.lower[idx], sum_raw.upper[idx]),
     fmt_band(sum_dep.median[idx], sum_dep.lower[idx], sum_dep.upper[idx]),
     fmt_band(sum_prog.median[idx], sum_prog.lower[idx], sum_prog.upper[idx])]
    for (lbl, idx) in stat_labels
]
push!(qmra_rows,
      ["P(risk > 10^-3)",
       fmt_band(ex_raw.median, ex_raw.lower, ex_raw.upper),
       fmt_band(ex_dep.median, ex_dep.lower, ex_dep.upper),
       fmt_band(ex_prog.median, ex_prog.lower, ex_prog.upper)])

md_table(["Variability statistic (median [95% U CI])", "Baseline raw harvest",
          "Full 100% UV depuration", "UV program (uncertain compliance)"], qmra_rows)
```

    Iman-Conover exact marginal preservation: serving_g=true, storage_hours=true
    Achieved Spearman rho(serving_g, storage_hours): before=-0.0202, after=0.658 (target 0.65)

| Variability statistic (median \[95% U CI\]) | Baseline raw harvest | Full 100% UV depuration | UV program (uncertain compliance) |
|:---|---:|---:|---:|
| Mean risk | 0.025 \[0.00227, 0.184\] | 0.000946 \[3.4e-5, 0.021\] | 0.00427 \[0.000291, 0.04\] |
| P50 (median serving) | 0.00496 \[0.00045, 0.064\] | 0.000136 \[6.3e-6, 0.00295\] | 0.000196 \[9.0e-6, 0.00377\] |
| P90 serving | 0.048 \[0.00375, 0.609\] | 0.00139 \[5.9e-5, 0.038\] | 0.00489 \[0.000186, 0.082\] |
| P95 serving | 0.1 \[0.00762, 0.875\] | 0.00302 \[0.00012, 0.082\] | 0.013 \[0.000516, 0.217\] |
| P99 serving | 0.349 \[0.029, 1.0\] | 0.013 \[0.000498, 0.322\] | 0.072 \[0.00484, 0.809\] |
| P(risk \> 10^-3) | 0.827 \[0.307, 0.992\] | 0.134 \[0.005, 0.717\] | 0.244 \[0.034, 0.758\] |

Look closely at the probability-tree effect of incomplete compliance
(mean `86.1%` compliant, `13.9%` untreated bypass): the median serving
risk (`P50`) barely shifts from `1.36e-4` under ideal 100% depuration to
`1.96e-4` under the real program, yet the **mean** per-serving risk —
which governs total population outbreak cases — jumps more than
four-fold from `9.46e-4` to `4.27e-3`, and `P95` risk climbs from
`3.02e-3` to `0.013`!

We plot the classic CRAN `mc2d` empirical CDF envelope
(`mc_ecdf_envelope`) on the $\log_{10}(\text{illness risk})$ axis,
shading the horizontal 95% epistemic credible band around the median
variability ECDF for Baseline Harvest and the UV Depuration Program
alongside the dashed median curve for ideal 100% UV depuration:

``` julia
# Figure 3: Classic mc2d 2D-MC empirical CDF envelope on log10(risk)
probs_ecdf = collect(range(0.01, 0.99; length=99))
env_raw  = mc_ecdf_envelope(model[:log10_risk_raw]; probs=probs_ecdf, lim=[0.025, 0.975])
env_prog = mc_ecdf_envelope(model[:log10_risk_prog]; probs=probs_ecdf, lim=[0.025, 0.975])
env_dep  = mc_ecdf_envelope(model[:log10_risk_dep]; probs=probs_ecdf, lim=[0.025, 0.975])

band_raw  = Shape(vcat(env_raw.lower, reverse(env_raw.upper)),
                  vcat(env_raw.probs, reverse(env_raw.probs)))
band_prog = Shape(vcat(env_prog.lower, reverse(env_prog.upper)),
                  vcat(env_prog.probs, reverse(env_prog.probs)))

plt_fig3 = plot(; xlabel="log10(illness probability per serving)",
                ylabel="Cumulative proportion of servings (variability V)",
                xlims=(-6.0, 0.05), ylims=(0.0, 1.02),
                legend=:outertopright, legendfontsize=8, size=(880, 420),
                title="2D-MC ECDF envelopes (median V with 95% epistemic U bands)",
                titlefontsize=10, left_margin=5Plots.mm, right_margin=4Plots.mm,
                bottom_margin=5Plots.mm, top_margin=3Plots.mm)
plot!(plt_fig3, band_raw; color=:crimson, fillalpha=0.20, linealpha=0.0,
      label="Baseline harvest (95% epistemic CI)")
plot!(plt_fig3, band_prog; color=:steelblue, fillalpha=0.22, linealpha=0.0,
      label="UV depuration program (95% epistemic CI)")
plot!(plt_fig3, env_raw.median, env_raw.probs; color=:crimson, linewidth=2.5,
      label="Baseline harvest (epistemic median)")
plot!(plt_fig3, env_prog.median, env_prog.probs; color=:navy, linewidth=2.5,
      label="UV program (epistemic median)")
plot!(plt_fig3, env_dep.median, env_dep.probs; color=:teal, linestyle=:dash, linewidth=2.0,
      label="Ideal 100% UV depuration (median)")
vline!(plt_fig3, [-3.0]; color=:black, linestyle=:dot, linewidth=1.4,
       label="10^-3 per-serving risk benchmark")
png_figure(plt_fig3)
```

![](04_ecology_idea_workshop_and_mc2d_qmra_files/figure-commonmark/cell-10-output-1.png)

Horizontal spread along each curve reflects irreducible aleatory
variability across servings (`V`, spanning roughly four orders of
magnitude), whereas the vertical/horizontal shaded band quantifies
epistemic uncertainty (`U`, spanning roughly two orders of magnitude).
Above the 85th percentile, the solid UV program curve peels sharply away
from the dashed 100% UV curve toward the raw-harvest envelope — the
exact signature of the untreated bypass branch in `mc_probtree`.

## Part 4: Decoupled sensitivity (`tornado_variability` vs. `tornado_uncertainty`) and `DecisionAnalysis` epistemic EVPPI

To distinguish operational risk levers from scientific research
priorities, we first run `tornado_variability` (ranking `:V`/`:VU`
inputs along the variability axis) and `tornado_uncertainty` (ranking
`:U` inputs along the epistemic axis on mean, median, and
95th-percentile $\log_{10}$ risk):

``` julia
tv = tornado_variability(model, :log10_risk_prog;
                         inputs=[:log_conc_raw, :serving_g, :storage_hours, :temp_regime])
tu = tornado_uncertainty(model, :log10_risk_prog;
                         inputs=[:mean_log_conc, :sd_log_conc, :depuration_log_red,
                                 :log10_r, :compliance],
                         probs=[0.50, 0.95])

println("Aleatory variability drivers (Spearman rho along V, median [95% U CI]):")
for i in eachindex(tv.inputs)
    println("  ", rpad(String(tv.inputs[i]), 16),
            " rho = ", round(tv.median[i]; digits=3),
            " [", round(tv.lower[i]; digits=3), ", ", round(tv.upper[i]; digits=3), "]")
end
```

    Aleatory variability drivers (Spearman rho along V, median [95% U CI]):
      log_conc_raw     rho = 0.719 [0.539, 0.833]
      serving_g        rho = 0.327 [0.247, 0.417]
      storage_hours    rho = 0.261 [0.182, 0.329]
      temp_regime      rho = 0.24 [0.172, 0.321]

Next, we bridge the 2D-MC model directly into `DecisionAnalysis.jl` via
`mc_to_sample_belief`, collapsing aleatory variability (`stat = :mean`)
within each of the `250` epistemic replicates to obtain expected
population illness cases per `100,000` servings under three post-storm
harvest actions:

- `:open_harvest`: retain full harvest revenue (`$320k`) and bear
  expected baseline gastroenteritis burden (`$250` per case in
  healthcare, productivity, and outbreak response costs).
- `:uv_depuration_program`: pay `$110k` for 48-hour recirculating UV
  depuration and compliance auditing, bearing expected program-level
  illness burden.
- `:precautionary_closure`: close beds temporarily until storm runoff
  clears (`$0k` net benefit relative to closure baseline, zero
  storm-window cases).

We compute exact **Expected Value of Perfect Information (`evpi`)**
under `SampleAverage()` and per-parameter **Expected Value of Partial
Perfect Information (`evppi`)** via `SplineRegression()` (cross-checked
with `StrongOakley()`):

``` julia
sb = mc_to_sample_belief(model;
                         inputs=[:mean_log_conc, :sd_log_conc, :depuration_log_red,
                                 :log10_r, :compliance, :risk_raw, :risk_program],
                         stat=:mean)

n_servings = 100_000.0
cases_raw  = n_servings .* sb.draws.risk_raw
cases_prog = n_servings .* sb.draws.risk_program

R_harvest = 320.0   # USD thousand post-storm harvest gross margin
C_uv      = 110.0   # USD thousand 48-h UV depuration & compliance audit cost
c_case    = 0.25    # USD thousand ($250) expected social & health cost per illness case

actions = [:open_harvest, :uv_depuration_program, :precautionary_closure]
Q = Matrix{Float64}(undef, 3, nsu)
for u in 1:nsu
    Q[1, u] = R_harvest - c_case * cases_raw[u]
    Q[2, u] = R_harvest - C_uv - c_case * cases_prog[u]
    Q[3, u] = 0.0
end

pt = PayoffTable(actions, sb.states, Q)
dp = DecisionProblem(pt, sb)
res_meu = decide(dp, MaxExpectedUtility())
win_counts = [count(u -> argmax(@view Q[:, u]) == a, 1:nsu) for a in 1:3]

val_evpi = evpi(dp, SampleAverage())
println("Expected net monetary benefit (USD k / 100k servings):")
for i in 1:3
    println("  ", rpad(String(actions[i]), 24),
            " E[NMB] = ", round(res_meu.scores[i]; digits=2),
            "  (optimal in ", win_counts[i], " / ", nsu, " epistemic states)")
end
println("Optimal action under current information: ", first_choice(res_meu))
println("Epistemic EVPI (SampleAverage): USD ", round(val_evpi.value; digits=2),
        "k (SE = USD ", round(val_evpi.standard_error; digits=2), "k)")

# Compare tornado_uncertainty side-by-side with DecisionAnalysis epistemic EVPPI
evppi_spl = Dict(p => evppi(dp, p, SplineRegression()) for p in tu.inputs)
evppi_so  = Dict(p => evppi(dp, p, StrongOakley()) for p in tu.inputs)

voi_rows = [
    [p,
     tu.correlations[i, 1],
     tu.correlations[i, 3],
     evppi_spl[p].value,
     100.0 * evppi_spl[p].value / val_evpi.value,
     evppi_so[p].value]
    for (i, p) in enumerate(tu.inputs)
]
md_table(["Epistemic parameter", "Tornado rho (mean)", "Tornado rho (P95)",
          "EVPPI Spline (USD k)", "% of EVPI", "EVPPI Strong-Oakley (USD k)"],
         voi_rows; digits=3)
```

    Expected net monetary benefit (USD k / 100k servings):
      open_harvest             E[NMB] = -721.11  (optimal in 22 / 250 epistemic states)
      uv_depuration_program    E[NMB] = 2.18  (optimal in 159 / 250 epistemic states)
      precautionary_closure    E[NMB] = 0.0  (optimal in 69 / 250 epistemic states)
    Optimal action under current information: uv_depuration_program
    Epistemic EVPI (SampleAverage): USD 95.22k (SE = USD 15.7k)

| Epistemic parameter | Tornado rho (mean) | Tornado rho (P95) | EVPPI Spline (USD k) | % of EVPI | EVPPI Strong-Oakley (USD k) |
|:---|---:|---:|---:|---:|---:|
| `log10_r` | 0.583 | 0.657 | 69.275 | 72.754 | 69.298 |
| `depuration_log_red` | -0.512 | -0.227 | 20.089 | 21.097 | 20.923 |
| `mean_log_conc` | 0.505 | 0.522 | 54.707 | 57.454 | 52.294 |
| `compliance` | -0.183 | -0.322 | 24.988 | 26.243 | 34.455 |
| `sd_log_conc` | 0.082 | 0.187 | 28.124 | 29.536 | 33.952 |

Under current knowledge, `:uv_depuration_program` narrowly beats
`:precautionary_closure` by only `$2.18k` (`+$2.18k` vs. `$0.00k`, with
`:open_harvest` deeply negative at `-$721.11k`), yet
`:precautionary_closure` is optimal in `69 / 250` epistemic states and
`:open_harvest` in `22 / 250`. Consequently, resolving all epistemic
uncertainty is worth **`EVPI = $95.22k`** per harvest window.

More strikingly, side-by-side comparison of `tornado_uncertainty` and
`EVPPI` reveals an actionable **ranking inversion**:

- On the log-risk tornado (`tornado_uncertainty`), `:depuration_log_red`
  ranks **second** overall (`rho = -0.512` on mean $\log_{10}$ risk,
  `-0.557` on median), because UV efficacy shifts the 86% compliant bulk
  of servings uniformly.
- On monetary **EVPPI**, however, `:depuration_log_red` drops to **fifth
  (lowest)** at `$20.09k` (`21.1%` of EVPI), overtaken by both
  `:sd_log_conc` (`$28.12k`, `29.5%`) and `:compliance` (`$24.99k`,
  `26.2%`). Why? Because public-health net monetary benefit scales with
  **linear expected illness cases**, which are disproportionately driven
  by the ~14% untreated bypass servings (`compliance`) and the lognormal
  upper-tail mean amplification factor (`sd_log_conc`). Meanwhile,
  `:log10_r` (`$69.27k`, `72.8%`) and `:mean_log_conc` (`$54.71k`,
  `57.5%`) scale *all* servings multiplicatively and remain the dominant
  research priorities under both metrics.

``` julia
# Figure 4: (a) Decoupled V vs U tornado chart; (b) Epistemic EVPPI vs EVPI ceiling
# Build Panel (a): aleatory (top block) vs epistemic (bottom block)
n_v = length(tv.inputs)
n_u = length(tu.inputs)
# Order bottom-to-top: U drivers (bottom 1..n_u, weakest to strongest), gap, V drivers (top)
u_idx_rev = reverse(1:n_u)
v_idx_rev = reverse(1:n_v)
y_u = collect(1:n_u)
y_v = collect((n_u + 1.8):1.0:(n_u + 0.8 + n_v))
y_all = vcat(y_u, y_v)
lbl_all = vcat([String(tu.inputs[i]) for i in u_idx_rev],
               [String(tv.inputs[i]) for i in v_idx_rev])

p4a = plot(; xlabel="Spearman rank correlation with log10(risk)",
           yticks=(y_all, lbl_all), xlims=(-0.86, 0.96),
           ylims=(0.3, maximum(y_v) + 0.95),
           legend=:topleft, legendfontsize=7,
           title="(a) Decoupled tornado: variability (V) vs uncertainty (U)",
           titlefontsize=10)
vline!(p4a, [0.0]; color=:black, linewidth=1.0, label="")
hline!(p4a, [n_u + 0.9]; color=:gray65, linestyle=:dash, linewidth=1.1, label="")
bar!(p4a, y_v, [tv.median[i] for i in v_idx_rev];
     orientation=:h, bar_width=0.58, color=:teal, alpha=0.88, linewidth=0.5,
     label="Aleatory V")
# Add 95% epistemic CI whiskers onto V bars
for (k, idx) in enumerate(v_idx_rev)
    plot!(p4a, [tv.lower[idx], tv.upper[idx]], [y_v[k], y_v[k]];
          color=:black, linewidth=1.6, label="")
end
bar!(p4a, y_u, [tu.correlations[i, 1] for i in u_idx_rev];
     orientation=:h, bar_width=0.58, color=:crimson, alpha=0.85, linewidth=0.5,
     label="Epistemic U")
annotate!(p4a, 0.92, maximum(y_v) + 0.50, text("Aleatory (V)", 8, :right, :teal))
annotate!(p4a, -0.82, n_u + 0.48, text("Epistemic (U)", 8, :left, :crimson))

# Build Panel (b): EVPPI bars sorted descending against EVPI ceiling
evppi_order = sortperm([evppi_spl[p].value for p in tu.inputs])   # ascending -> top is largest
p_ord = tu.inputs[evppi_order]
v_ord = [evppi_spl[p].value for p in p_ord]
pct_ord = 100.0 .* v_ord ./ val_evpi.value

p4b = plot(; xlabel="Value of information (USD k / 100k servings)",
           yticks=(1:n_u, String.(p_ord)), xlims=(0.0, 152.0), ylims=(0.3, n_u + 0.9),
           legend=:bottomright, legendfontsize=8,
           title="(b) Epistemic EVPPI (Spline) vs EVPI ceiling",
           titlefontsize=10)
bar!(p4b, 1:n_u, v_ord; orientation=:h, bar_width=0.58, color=:steelblue, alpha=0.90,
     linewidth=0.5, label="Parameter EVPPI")
vline!(p4b, [val_evpi.value]; color=:crimson, linestyle=:dash, linewidth=2.0,
       label="EVPI = \$$(round(val_evpi.value; digits=1))k")
for i in 1:n_u
    if i >= n_u - 1
        annotate!(p4b, v_ord[i] - 2.5, i,
                  text("\$$(round(v_ord[i]; digits=1))k ($(Int(round(pct_ord[i])))%)",
                       8, :right, :white))
    else
        annotate!(p4b, v_ord[i] + 2.2, i,
                  text("\$$(round(v_ord[i]; digits=1))k ($(Int(round(pct_ord[i])))%)",
                       8, :left, :black))
    end
end

plt_fig4 = plot(p4a, p4b; layout=(1, 2), size=(1020, 420),
                left_margin=6Plots.mm, right_margin=7Plots.mm,
                bottom_margin=5Plots.mm, top_margin=3Plots.mm)
png_figure(plt_fig4)
```

![](04_ecology_idea_workshop_and_mc2d_qmra_files/figure-commonmark/cell-13-output-1.png)

For related workflows in `ExpertElicitation.jl`, see [Vignette
01](../01_ecology_cooke_classical_and_idea_elicitation/01_ecology_cooke_classical_and_idea_elicitation.md)
(Cooke’s Classical Model cross-validation and logit-scale IDEA
rescaling), [Vignette
02](../02_ecology_shelf_pooling_and_cpt_elicitation/02_ecology_shelf_pooling_and_cpt_elicitation.md)
(SHELF fitting, exact external Bayesianity, and Bayesian-network CPTs),
and [Vignette
03](../03_ecology_ahp_swing_and_credal_decisions/03_ecology_ahp_swing_and_credal_decisions.md)
(MCDA weights, credal decision rules, and `ResilienceCore` coarsening
certificates).

## References

- **Clark, C. E. (1962)**. The PERT model for the distribution of an
  activity time. *Operations Research*, 10(3), 405–406.
- **Cooke, R. M. (1991)**. *Experts in Uncertainty: Opinion and
  Subjective Probability in Science*. Oxford University Press, New York.
- **Gneiting, T. & Raftery, A. E. (2007)**. Strictly proper scoring
  rules, prediction, and estimation. *Journal of the American
  Statistical Association*, 102(477), 359–378.
- **Hemming, V., Burgman, M. A., Hanea, A. M., McBride, M. F. &
  Wintle, B. C. (2018)**. A practical guide to structured expert
  elicitation using the IDEA protocol. *Methods in Ecology and
  Evolution*, 9(1), 169–180.
- **Hemming, V., Walshe, T. V., Hanea, A. M., Fidler, F. &
  Burgman, M. A. (2018)**. Eliciting improved quantitative judgements
  using the IDEA protocol: a case study in natural resource management.
  *PLOS ONE*, 13(6), e0198468.
- **Iman, R. L. & Conover, W. J. (1982)**. A distribution-free approach
  to inducing rank correlation among input variables. *Communications in
  Statistics — Simulation and Computation*, 11(3), 311–334.
- **Keelin, T. W. (2016)**. The metalog distributions. *Decision
  Analysis*, 13(4), 243–277.
- **Pouillot, R. & Delignette-Muller, M. L. (2010)**. Evaluating
  variability and uncertainty separately in microbial quantitative risk
  assessment using two R packages. *International Journal of Food
  Microbiology*, 142(3), 330–340.
- **Vose, D. (2008)**. *Risk Analysis: A Quantitative Guide* (3rd ed.).
  John Wiley & Sons, Chichester.
- **Winkler, R. L. (1972)**. A decision-theoretic approach to interval
  estimation. *Journal of the American Statistical Association*,
  67(337), 187–191.
