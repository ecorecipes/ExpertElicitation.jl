@testset "Cooke's Classical Model and leave-one-seed-out cross-validation" begin
    # 1. Calibration score boundary & monotonicity checks
    p3 = [0.05, 0.45, 0.45, 0.05]
    @test isapprox(cooke_calibration_score(p3, p3, 20), 1.0; atol=1e-15)
    @test 0.0 < cooke_calibration_score([0.1, 0.4, 0.4, 0.1], p3, 10) < 1.0
    # Extreme miscalibration (all realizations in lower tail)
    @test cooke_calibration_score([1.0, 0.0, 0.0, 0.0], p3, 10) < 1e-10
    @test_throws ArgumentError cooke_calibration_score([0.5, 0.5], p3, 10)

    # 2. Information score: exact zero on uniform background, positive otherwise
    @test isapprox(cooke_information_score([5.0, 50.0, 95.0], 0.0, 100.0,
                                           [0.05, 0.50, 0.95]), 0.0; atol=1e-14)
    info_narrow = cooke_information_score([45.0, 50.0, 55.0], 0.0, 100.0,
                                          [0.05, 0.50, 0.95])
    info_wide = cooke_information_score([20.0, 50.0, 80.0], 0.0, 100.0, [0.05, 0.50, 0.95])
    @test info_narrow > info_wide > 0.0

    # Log-uniform information score exact zero on log-uniform quantiles
    lo_lu, hi_lu = 1.0, 1000.0
    q_lu = [exp(log(lo_lu) + p * (log(hi_lu) - log(lo_lu))) for p in (0.05, 0.50, 0.95)]
    @test isapprox(cooke_information_score(q_lu, lo_lu, hi_lu, [0.05, 0.50, 0.95];
                                           scale=:log_uniform), 0.0; atol=1e-14)
    @test_throws QuantileOrderError cooke_information_score([50.0, 40.0, 90.0], 0.0, 100.0)

    # 3. Full Cooke model run (well-calibrated vs overconfident experts)
    seeds = [SeedQuestion(:s1, 0.62),
             SeedQuestion(:s2, 14.5),
             SeedQuestion(:s3, 0.34),
             SeedQuestion(:s4, 85.0),
             SeedQuestion(:s5, 2.8),
             SeedQuestion(:s6, 0.78),
             SeedQuestion(:s7, 42.0),
             SeedQuestion(:s8, 0.19)]
    targets = [TargetQuestion(:t_estab; support_low=0.0, support_high=1.0),
               TargetQuestion(:t_carry; support_low=0.0)]

    e_good = ExpertAssessment(:cal_1,
                              [0.48 0.60 0.75;
                               10.0 15.0 21.0;
                               0.22 0.35 0.50;
                               65.0 82.0 105.0;
                               2.0 2.9 3.8;
                               0.64 0.77 0.89;
                               30.0 44.0 58.0;
                               0.11 0.20 0.31],
                              [0.22 0.36 0.52; 120.0 165.0 220.0])
    e_good2 = ExpertAssessment(:cal_2,
                               [0.45 0.63 0.78;
                                9.5 14.2 20.5;
                                0.20 0.33 0.48;
                                68.0 86.0 108.0;
                                1.9 2.7 3.7;
                                0.66 0.79 0.90;
                                31.0 41.0 55.0;
                                0.12 0.18 0.29],
                               [0.24 0.38 0.55; 115.0 160.0 215.0])
    e_biased = ExpertAssessment(:biased,
                                [0.70 0.76 0.82;
                                 18.0 21.0 24.0;
                                 0.45 0.52 0.59;
                                 95.0 104.0 112.0;
                                 3.4 3.9 4.4;
                                 0.82 0.87 0.91;
                                 50.0 56.0 62.0;
                                 0.28 0.33 0.38],
                                [0.55 0.62 0.70; 210.0 235.0 260.0])

    @test_throws QuantileOrderError ExpertAssessment(:bad, [0.5 0.4 0.9])

    res_g = cooke_classical_model(seeds, [e_good, e_good2, e_biased]; targets,
                                  overshoot=0.10, item_weights=false)
    res_i = cooke_classical_model(seeds, [e_good, e_good2, e_biased]; targets,
                                  overshoot=0.10, item_weights=true)

    @test isapprox(sum(res_g.global_weights), 1.0; atol=1e-13)
    @test res_g.calibration[1] > 0.5 && res_g.calibration[2] > 0.5
    @test res_g.calibration[3] < 1e-6
    @test res_g.global_weights[3] < 1e-5
    @test res_g.dm_combined_score >= res_g.ew_combined_score
    @test size(res_g.dm_target_quantiles) == (2, 3)
    @test all(res_g.dm_target_quantiles[:, 1] .< res_g.dm_target_quantiles[:, 2] .<
              res_g.dm_target_quantiles[:, 3])
    # Target 1 median should be near calibrated experts (~0.37), not pulled to 0.62 by biased expert
    @test 0.32 < res_g.dm_target_quantiles[1, 2] < 0.42
    @test all(isapprox.(sum(res_i.item_weights_seed; dims=2), 1.0; atol=1e-12))
    @test all(isapprox.(sum(res_i.item_weights_target; dims=2), 1.0; atol=1e-12))

    # Tables.jl & show
    @test Tables.istable(CookeResult)
    rows = collect(Tables.rows(res_g))
    @test length(rows) == 3
    @test rows[1].expert === :cal_1
    @test occursin("CookeResult", sprint(show, MIME("text/plain"), res_g))

    # 4. Leave-one-seed-out cross-validation
    cv = cooke_cross_validate(seeds, [e_good, e_good2, e_biased]; overshoot=0.10)
    @test cv isa CookeCrossValidation
    @test size(cv.fold_weights) == (8, 3)
    @test all(isapprox.(sum(cv.fold_weights; dims=2), 1.0; atol=1e-12))
    @test cv.pw_oos_calibration > 0.20
    @test cv.pw_oos_combined >= cv.ew_oos_combined
    @test all(cv.fold_weights[:, 3] .< 1e-5)
    @test occursin("CookeCrossValidation", sprint(show, MIME("text/plain"), cv))
end
