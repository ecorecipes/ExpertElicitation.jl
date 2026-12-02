# Comprehensive unit tests for IDEA/SHELF workshop collection, RFC-4180 CSV &
# dual-version JSON (0.21 / 1.x) & Tables.jl I/O, facilitator feedback reports, and
# Hemming et al. (2018) PLOS ONE calibration scoring & performance-weighted IDEA.

@testset "IDEA / SHELF workshop collection, feedback, calibration scoring & I/O" begin
    # ------------------------------------------------------------------
    # 1. Core Data Model & Validation
    # ------------------------------------------------------------------
    qs = [ElicitationQuestion(:s1, "Baseline juvenile survival in reference reserve";
                              units="prob", lower=0.0, upper=1.0, target_confidence=0.80,
                              scale=:linear, is_seed=true, realization=0.45,
                              notes="2018-2023 mark-recapture"),
          ElicitationQuestion(:s2, "Annual nest success rate under moderate rainfall";
                              units="prob", lower=0.0, upper=1.0, target_confidence=0.80,
                              scale=:linear, is_seed=true, realization=0.62),
          ElicitationQuestion(:s3, "Mean dispersal distance of subadults";
                              units="km", lower=0.0, upper=Inf, target_confidence=0.80,
                              scale=:linear, is_seed=true, realization=14.0),
          ElicitationQuestion(:s4, "Change in mean breeding date over decade";
                              units="days", lower=-Inf, upper=Inf, target_confidence=0.80,
                              scale=:linear, is_seed=true, realization=-4.5),
          ElicitationQuestion(:s5, "Post-fire canopy recovery after 5 years";
                              units="prob", lower=0.0, upper=1.0, target_confidence=0.80,
                              scale=:linear, is_seed=true, realization=0.38),
          ElicitationQuestion(:s6, "Adult capture probability in mist-net surveys";
                              units="prob", lower=0.0, upper=1.0, target_confidence=0.80,
                              scale=:linear, is_seed=true, realization=0.52),
          ElicitationQuestion(:t_surv, "Target: translocation first-year survival";
                              units="prob", lower=0.0, upper=1.0, target_confidence=0.80,
                              scale=:linear, is_seed=false),
          ElicitationQuestion(:t_dens, "Target: equilibrium carrying capacity";
                              units="ind/km2", lower=0.0, upper=Inf, target_confidence=0.80,
                              scale=:linear, is_seed=false)]

    profs = [ExpertProfile(:dr_chen; domain="avian demography", notes="15y field"),
             ExpertProfile(:prof_smith; alias="X99", domain="fire ecology"),
             ExpertProfile(:dr_patel; domain="population modelling")]

    ws = ElicitationWorkshop("Translocation Viability IDEA Workshop", qs;
                             experts=profs, protocol=:IDEA,
                             metadata=Dict("facilitator" => "S. Frost", "year" => "2026"))

    @test ws.protocol === :IDEA
    @test length(ws.questions) == 8
    @test length(ws.experts) == 3
    @test ws.experts[1].alias == "E01"
    @test ws.experts[2].alias == "X99"
    @test ws.experts[3].alias == "E02"

    # Validation errors on questions & workshop
    @test_throws ArgumentError ElicitationQuestion("", "prompt")
    @test_throws QuantileOrderError ElicitationQuestion(:bad, "prompt"; lower=1.0,
                                                        upper=0.0)
    @test_throws QuantileOrderError ElicitationQuestion(:bad, "prompt"; lower=0.0,
                                                        upper=1.0, is_seed=true,
                                                        realization=1.2)
    @test_throws ArgumentError ElicitationWorkshop("Bad", [qs[1], qs[1]])

    # Unknown question, out-of-bounds, mismatched finite bounds, duplicate without overwrite
    @test_throws ArgumentError record_response!(ws,
                                                IDEAEstimate(0.2, 0.6, 0.4, 0.8;
                                                             expert=:dr_chen,
                                                             variable=:unknown_q))
    @test_throws QuantileOrderError record_response!(ws,
                                                     IDEAEstimate(-0.1, 0.6, 0.4, 0.8;
                                                                  expert=:dr_chen,
                                                                  variable=:t_surv))
    @test_throws QuantileOrderError record_response!(ws,
                                                     IDEAEstimate(0.2, 0.6, 0.4, 0.8;
                                                                  expert=:dr_chen,
                                                                  variable=:t_surv,
                                                                  lower=0.0, upper=2.0))

    # ------------------------------------------------------------------
    # 2. CSV Template, RFC-4180 Parsing (quotes/commas/newlines), Import & Export
    # ------------------------------------------------------------------
    mktempdir() do tmp
        tpl_path = joinpath(tmp, "round1_template.csv")
        write_idea_template_csv(tpl_path, ws; round=1)
        @test isfile(tpl_path)

        # Unfilled template fails under strict=true and yields 0 rows under strict=false
        @test_throws ArgumentError read_idea_responses_csv(tpl_path; strict=true)
        @test isempty(read_idea_responses_csv(tpl_path; strict=false))

        # Single-expert template
        single_tpl = joinpath(tmp, "single_template.csv")
        write_idea_template_csv(single_tpl, ws; round=1, expert=:dr_chen)
        single_lines = readlines(single_tpl)
        @test length(single_lines) == 1 + length(qs)

        # Write realistic Round 1 responses CSV with quoted commas, quotes, embedded
        # newlines in rationale, plus one completely blank unanswered row
        r1_csv = joinpath(tmp, "round1_filled.csv")
        open(r1_csv, "w") do io
            println(io,
                    "expert,question_id,round,lower,upper,low,high,best,confidence,rationale")
            # dr_chen: well-calibrated (covers 5/6 seeds ≈ 83%, tight informative intervals)
            println(io,
                    "dr_chen,s1,1,0.0,1.0,0.32,0.58,0.44,0.80,\"Long-term reserve study, 2018-2023\"")
            println(io, "dr_chen,s2,1,0.0,1.0,0.50,0.74,0.61,0.80,Nest box telemetry")
            println(io, "dr_chen,s3,1,0.0,Inf,9.0,20.0,14.5,0.80,\"GPS collars, n=42\"")
            println(io,
                    "dr_chen,s4,1,-Inf,Inf,-8.0,-1.0,-4.0,0.80,\"Phenology shift:\nwarmer springs\"")
            println(io, "dr_chen,s5,1,0.0,1.0,0.28,0.52,0.40,0.80,Remote sensing index")
            println(io, "dr_chen,s6,1,0.0,1.0,0.55,0.72,0.64,0.80,Missed low on s6")
            println(io,
                    "dr_chen,t_surv,1,0.0,1.0,0.40,0.66,0.52,0.80,\"Predator control helps \"\"strongly\"\"\"")
            println(io,
                    "dr_chen,t_dens,1,0.0,Inf,18.0,34.0,25.0,0.80,Habitat capacity model")

            # prof_smith: overconfident (narrow intervals missing 5/6 seeds!)
            println(io, "prof_smith,s1,1,0.0,1.0,0.60,0.70,0.65,0.80,Optimistic prior")
            println(io, "prof_smith,s2,1,0.0,1.0,0.35,0.45,0.40,0.80,Dry-year bias")
            println(io, "prof_smith,s3,1,0.0,Inf,22.0,26.0,24.0,0.80,Assumed long flights")
            println(io, "prof_smith,s4,1,-Inf,Inf,0.0,3.0,1.5,0.80,No trend assumed")
            println(io, "prof_smith,s5,1,0.0,1.0,0.60,0.72,0.66,0.80,Fast resprouting")
            println(io, "prof_smith,s6,1,0.0,1.0,0.48,0.56,0.52,0.80,Hit s6")
            println(io,
                    "prof_smith,t_surv,1,0.0,1.0,0.72,0.84,0.78,0.80,High release survival")
            println(io,
                    "prof_smith,t_dens,1,0.0,Inf,45.0,55.0,50.0,0.80,High density estimate")

            # dr_patel: very wide / uninformative intervals (covers 6/6 seeds but wide)
            println(io, "dr_patel,s1,1,0.0,1.0,0.05,0.95,0.50,0.80,Wide uncertainty")
            println(io, "dr_patel,s2,1,0.0,1.0,0.10,0.95,0.55,0.80,Wide uncertainty")
            println(io, "dr_patel,s3,1,0.0,Inf,1.0,60.0,20.0,0.80,Wide uncertainty")
            println(io, "dr_patel,s4,1,-Inf,Inf,-30.0,20.0,-2.0,0.80,Wide uncertainty")
            println(io, "dr_patel,s5,1,0.0,1.0,0.05,0.95,0.45,0.80,Wide uncertainty")
            println(io, "dr_patel,s6,1,0.0,1.0,0.05,0.95,0.50,0.80,Wide uncertainty")
            println(io, "dr_patel,t_surv,1,0.0,1.0,0.15,0.85,0.48,0.80,Conservative spread")
            println(io, "dr_patel,t_dens,1,0.0,Inf,10.0,80.0,32.0,0.80,Conservative spread")

            # Blank unanswered row to test strict=false skipping
            println(io, "dr_patel,t_dens,1,0.0,Inf,,,,0.80,")
        end

        @test_throws ArgumentError import_idea_csv!(ws, r1_csv; strict=true)
        @test isempty(ws.responses)  # failed import did not partially mutate ws

        n_imp = import_idea_csv!(ws, r1_csv; strict=false)
        @test n_imp == 24
        @test length(ws.responses) == 24
        @test ws.rationales[(:dr_chen, :s1, 1)] == "Long-term reserve study, 2018-2023"
        @test ws.rationales[(:dr_chen, :s4, 1)] == "Phenology shift:\nwarmer springs"
        @test ws.rationales[(:dr_chen, :t_surv, 1)] == "Predator control helps \"strongly\""

        # Duplicate record without overwrite throws; overwrite=true succeeds
        dup = IDEAEstimate(0.41, 0.67, 0.53, 0.80; expert=:dr_chen, round=1,
                           variable=:t_surv)
        @test_throws ArgumentError record_response!(ws, dup; overwrite=false)
        record_response!(ws, dup; rationale="Updated R1 note", overwrite=true)
        @test workshop_responses(ws; question=:t_surv, round=1, expert=:dr_chen)[1].best ==
              0.53
        # Restore original R1 estimate and rationale
        record_response!(ws,
                         IDEAEstimate(0.40, 0.66, 0.52, 0.80; expert=:dr_chen, round=1,
                                      variable=:t_surv);
                         rationale="Predator control helps \"strongly\"", overwrite=true)

        # Write responses CSV (workshop + vector overloads) and re-read
        out_ws_csv = joinpath(tmp, "exported_ws.csv")
        write_idea_responses_csv(out_ws_csv, ws; round=1)
        reread = read_idea_responses_csv(out_ws_csv; questions=ws.questions)
        @test length(reread) == 24
        @test reread[1] == ws.responses[1]

        out_vec_csv = joinpath(tmp, "exported_vec.csv")
        write_idea_responses_csv(out_vec_csv, ws.responses[1:4])
        @test length(read_idea_responses_csv(out_vec_csv)) == 4

        # ------------------------------------------------------------------
        # 3. Facilitator Feedback Reports, Anonymisation, Outliers & Markdown
        # ------------------------------------------------------------------
        rep_surv = facilitator_feedback_report(ws, :t_surv; round=1, anonymize=true)
        @test rep_surv isa WorkshopFeedbackReport
        @test rep_surv.anonymized
        @test rep_surv.labels == ["E01", "X99", "E02"]
        @test isapprox(rep_surv.group_mean_best, (0.52 + 0.78 + 0.48) / 3.0; atol=1e-13)
        @test isapprox(rep_surv.group_median_best, 0.52; atol=1e-13)
        @test rep_surv.best_sd > 0.0
        @test rep_surv.mean_width > 0.0

        md_anon = render_feedback_markdown(rep_surv; width=32)
        @test occursin("E01", md_anon) && occursin("X99", md_anon) &&
              occursin("E02", md_anon)
        @test !occursin("dr_chen", md_anon)
        @test !occursin("prof_smith", md_anon)
        @test !occursin("dr_patel", md_anon)
        @test occursin("Group Mean", md_anon)
        @test occursin("Predator control helps", md_anon)

        rep_named = facilitator_feedback_report(ws, :t_surv; round=1, anonymize=false)
        md_named = render_feedback_markdown(rep_named)
        @test occursin("dr_chen", md_named) && occursin("prof_smith", md_named)

        all_reps = facilitator_feedback_report(ws; round=1, anonymize=true)
        @test length(all_reps) == 8
        md_all = render_feedback_markdown(all_reps)
        @test occursin("# Workshop Feedback Report: Translocation Viability IDEA Workshop",
                       md_all)

        # Outlier detection on a 5-expert panel with one extreme outlier
        ws_out = ElicitationWorkshop("Outlier Test", [qs[7]])
        for (ex, lo, be, hi) in ((:e1, 0.35, 0.48, 0.60),
                                 (:e2, 0.38, 0.50, 0.62),
                                 (:e3, 0.40, 0.51, 0.63),
                                 (:e4, 0.36, 0.49, 0.61),
                                 (:e5, 0.88, 0.95, 0.99))
            record_response!(ws_out,
                             IDEAEstimate(lo, hi, be, 0.80; expert=ex, variable=:t_surv))
        end
        rep_out = facilitator_feedback_report(ws_out, :t_surv; round=1, trim_fraction=0.2)
        @test rep_out.outlier_flags == [false, false, false, false, true]
        @test rep_out.group_trimmed_mean_best < rep_out.group_mean_best
        @test occursin("OUTLIER", render_feedback_markdown(rep_out))

        # ------------------------------------------------------------------
        # 4. Round 2 Updates & Lossless JSON Round-Trip
        # ------------------------------------------------------------------
        # Experts update target estimates in Round 2 (post-discussion convergence)
        record_response!(ws,
                         IDEAEstimate(0.42, 0.64, 0.53, 0.80; expert=:dr_chen, round=2,
                                      variable=:t_surv);
                         rationale="Held steady after discussion")
        record_response!(ws,
                         IDEAEstimate(0.50, 0.72, 0.62, 0.80; expert=:prof_smith, round=2,
                                      variable=:t_surv);
                         rationale="Revised down after hearing predator evidence")
        record_response!(ws,
                         IDEAEstimate(0.32, 0.72, 0.50, 0.80; expert=:dr_patel, round=2,
                                      variable=:t_surv);
                         rationale="Narrowed interval slightly")

        @test length(workshop_responses(ws; question=:t_surv, round=1)) == 3
        @test length(workshop_responses(ws; question=:t_surv, round=2)) == 3
        latest_t_surv = workshop_responses(ws; question=:t_surv, round=:latest)
        @test length(latest_t_surv) == 3
        @test all(r -> r.round == 2, latest_t_surv)
        # Round :latest across ALL questions uses Round 2 where available and Round 1 elsewhere
        latest_all = workshop_responses(ws; round=:latest)
        @test length(latest_all) == 24

        json_path = joinpath(tmp, "workshop_state.json")
        write_workshop_json(json_path, ws)
        ws_rt = read_workshop_json(json_path)

        @test ws_rt.title == ws.title
        @test ws_rt.protocol === ws.protocol
        @test ws_rt.metadata == ws.metadata
        @test length(ws_rt.questions) == length(ws.questions)
        for (q1, q2) in zip(ws.questions, ws_rt.questions)
            @test q1.id === q2.id
            @test q1.prompt == q2.prompt
            @test q1.units == q2.units
            @test q1.lower == q2.lower
            @test q1.upper == q2.upper
            @test q1.target_confidence == q2.target_confidence
            @test q1.scale === q2.scale
            @test q1.is_seed == q2.is_seed
            @test q1.realization === q2.realization
            @test q1.notes == q2.notes
        end
        @test ws_rt.experts == ws.experts
        @test ws_rt.responses == ws.responses
        @test ws_rt.rationales == ws.rationales

        # ------------------------------------------------------------------
        # 5. Tables.jl Interfaces & idea_estimates_from_table
        # ------------------------------------------------------------------
        @test Tables.istable(typeof(ws))
        @test Tables.rowaccess(typeof(ws))
        ws_rows = collect(Tables.rows(ws))
        @test length(ws_rows) == length(ws.responses)
        @test ws_rows[1].alias == "E01"
        @test idea_estimates_from_table(ws) == ws.responses

        nt_tbl = (expert=[:a, :b], question_id=[:t_surv, :t_surv], low=[0.2, 0.3],
                  best=[0.4, 0.5], high=[0.6, 0.7], confidence=[0.8, 0.9])
        ests_nt = idea_estimates_from_table(nt_tbl; questions=ws.questions)
        @test length(ests_nt) == 2
        @test ests_nt[1].lower == 0.0 && ests_nt[1].upper == 1.0

        vec_nt = [(expert=:a, variable=:t_surv, low=0.25, best=0.45, high=0.65)]
        ests_vnt = idea_estimates_from_table(vec_nt; default_confidence=0.80,
                                             default_round=2)
        @test length(ests_vnt) == 1 && ests_vnt[1].round == 2

        @test Tables.istable(typeof(rep_surv))
        @test length(collect(Tables.rows(rep_surv))) == 3

        # ------------------------------------------------------------------
        # 6. Calibration Scoring & Performance-Weighted IDEA (Hemming et al. 2018 PLOS ONE)
        # ------------------------------------------------------------------
        sc = score_idea_panel(ws; round=:latest, distribution_family=:pert)
        @test sc isa IDEAScorecard
        @test sc.n_seeds == 6
        @test sc.n_targets == 2
        @test length(sc.expert_scores) == 3
        @test length(sc.target_comparisons) == 2
        @test Tables.istable(typeof(sc))
        @test length(collect(Tables.rows(sc))) == 3

        s_chen = sc.expert_scores[1]
        s_smith = sc.expert_scores[2]
        s_patel = sc.expert_scores[3]

        # Exact empirical coverage & calibration bias checks
        @test isapprox(s_chen.empirical_coverage, 5.0 / 6.0; atol=1e-14)
        @test isapprox(s_chen.calibration_bias, 5.0 / 6.0 - 0.80; atol=1e-14)
        @test isapprox(s_smith.empirical_coverage, 1.0 / 6.0; atol=1e-14)
        @test s_smith.calibration_bias < -0.5  # strongly overconfident
        @test isapprox(s_patel.empirical_coverage, 1.0; atol=1e-14)

        # Exact Winkler interval score verification for dr_chen (alpha = 0.20 => 2/alpha = 10)
        # Seeds: (0.32,0.58,0.45), (0.50,0.74,0.62), (9,20,14), (-8,-1,-4.5), (0.28,0.52,0.38),
        #        (0.55,0.72,0.52 -> miss below by 0.03 => penalty 10*0.03 = 0.30)
        expected_chen_winkler = ((0.58 - 0.32) + (0.74 - 0.50) + (20.0 - 9.0) +
                                 (-1.0 - (-8.0)) + (0.52 - 0.28) +
                                 ((0.72 - 0.55) + 10.0 * (0.55 - 0.52))) / 6.0
        @test isapprox(s_chen.mean_interval_score, expected_chen_winkler; atol=1e-12)
        expected_chen_mae = (abs(0.44 - 0.45) + abs(0.61 - 0.62) + abs(14.5 - 14.0) +
                             abs(-4.0 - (-4.5)) + abs(0.40 - 0.38) + abs(0.64 - 0.52)) / 6.0
        @test isapprox(s_chen.mean_abs_error, expected_chen_mae; atol=1e-12)

        # Well-calibrated informative expert beats both overconfident and vague experts!
        @test s_chen.mean_interval_score < s_smith.mean_interval_score
        @test s_chen.mean_interval_score < s_patel.mean_interval_score
        @test s_chen.performance_weight > s_chen.equal_weight
        @test s_chen.performance_weight > s_smith.performance_weight
        @test s_chen.performance_weight > s_patel.performance_weight
        @test isapprox(sum(es.performance_weight for es in sc.expert_scores), 1.0;
                       atol=1e-13)

        # Target comparison & LinearPool interop across :pert, :metalog, :splitnormal
        tc_surv = sc.target_comparisons[1]
        @test tc_surv.question_id === :t_surv
        @test tc_surv.equal_pool isa LinearPool
        @test tc_surv.perf_pool isa LinearPool
        @test isapprox(tc_surv.equal_mean_best, (0.53 + 0.62 + 0.50) / 3.0; atol=1e-13)
        @test isapprox(tc_surv.median_best, 0.53; atol=1e-13)
        # Performance-weighted target estimate pulls toward well-calibrated dr_chen (0.53)
        @test abs(tc_surv.perf_weighted_best - 0.53) <
              abs(tc_surv.equal_mean_best - 0.53) + 0.05

        for fam in (:metalog, :splitnormal)
            sc_f = score_idea_panel(ws; round=:latest, distribution_family=fam)
            @test sc_f.distribution_family === fam
            @test isfinite(mean(sc_f.target_comparisons[1].perf_pool))
            @test isfinite(var(sc_f.target_comparisons[1].perf_pool))
        end

        # Direct overload matches workshop overload identically
        sc_direct = score_idea_panel(ws.questions, ws.responses; round=:latest,
                                     distribution_family=:pert)
        @test isapprox([es.performance_weight for es in sc_direct.expert_scores],
                       [es.performance_weight for es in sc.expert_scores]; atol=1e-14)

        # Clamped linear-rescaled bounded response does not crash Cooke scoring
        ws_clamp = ElicitationWorkshop("Clamp Check",
                                       [ElicitationQuestion(:cs1, "Seed"; lower=0.0,
                                                            upper=1.0, is_seed=true,
                                                            realization=0.35),
                                        ElicitationQuestion(:ct1, "Target"; lower=0.0,
                                                            upper=1.0)])
        record_response!(ws_clamp,
                         IDEAEstimate(0.10, 0.85, 0.25, 0.50; expert=:e1, variable=:cs1))
        record_response!(ws_clamp,
                         IDEAEstimate(0.20, 0.70, 0.40, 0.80; expert=:e2, variable=:cs1))
        record_response!(ws_clamp,
                         IDEAEstimate(0.10, 0.85, 0.25, 0.50; expert=:e1, variable=:ct1))
        record_response!(ws_clamp,
                         IDEAEstimate(0.20, 0.70, 0.40, 0.80; expert=:e2, variable=:ct1))
        sc_clamp = score_idea_panel(ws_clamp; target=0.90)
        @test length(sc_clamp.expert_scores) == 2

        # ElicitedPrior & DecisionAnalysis interop on target perf_pool / equal_pool
        prior_idea = ElicitedPrior(:t_surv => tc_surv.perf_pool,
                                   :t_dens => sc.target_comparisons[2].perf_pool)
        draws = parameter_draws(prior_idea; n_draws=100, rng=Xoshiro(321))
        @test length(draws.t_surv) == 100 && all(x -> 0.0 <= x <= 1.0, draws.t_surv)

        if isdefined(@__MODULE__, :DecisionAnalysis)
            sb = elicited_sample_belief(tc_surv.perf_pool; n_draws=100, parameter=:t_surv,
                                        rng=Xoshiro(321))
            @test sb isa DecisionAnalysis.SampleBelief
            cs_pool = experts_to_credal_set([tc_surv.equal_pool, tc_surv.perf_pool],
                                            [0.2, 0.4, 0.6, 0.8])
            @test cs_pool isa DecisionAnalysis.CredalSet
        end

        # Plain-text Base.show coverage on all new workshop types
        for obj in (qs[1], profs[1], ws, rep_surv, s_chen, tc_surv, sc)
            txt = sprint(show, MIME("text/plain"), obj)
            @test !isempty(txt)
        end
    end
end
