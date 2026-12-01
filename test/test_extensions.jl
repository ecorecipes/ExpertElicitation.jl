@testset "EcologicalInterfaces and all three weak-dependency extensions" begin
    # ------------------------------------------------------------------
    # 1. EcologicalInterfaces parameter_draws & draw_weights
    # ------------------------------------------------------------------
    f1 = fit_beta_pert(0.1, 0.4, 0.8; expert=:e1, variable=:survival)
    f2 = fit_beta_pert(0.2, 0.5, 0.9; expert=:e2, variable=:survival)
    lp = pool_experts([f1, f2], [0.6, 0.4]; method=:linear)
    prior = ElicitedPrior(:survival => lp, :growth => LogNormal(0.1, 0.2))

    draws = parameter_draws(prior; n_draws=200, rng=Xoshiro(11))
    @test keys(draws) == (:survival, :growth)
    @test length(draws.survival) == 200
    @test all(x -> 0.0 <= x <= 1.0, draws.survival)
    @test isapprox(sum(draw_weights(prior; n_draws=200)), 1.0; atol=1e-13)
    # Deterministic reproducibility
    @test parameter_draws(prior; n_draws=50, rng=Xoshiro(99)) ==
          parameter_draws(prior; n_draws=50, rng=Xoshiro(99))

    # ------------------------------------------------------------------
    # 2. Extension 1: DecisionAnalysis
    # ------------------------------------------------------------------
    grid = [0.2, 0.4, 0.6, 0.8]
    cs = experts_to_credal_set([f1, f2], grid;
                               state_labels=[:very_low, :low, :moderate, :high])
    @test cs isa DecisionAnalysis.CredalSet
    @test DecisionAnalysis.state_labels(cs) == [:very_low, :low, :moderate, :high]
    @test length(DecisionAnalysis.extreme_points(cs)) == 2
    for pt in DecisionAnalysis.extreme_points(cs)
        @test isapprox(sum(pt), 1.0; atol=1e-12)
        @test all(>=(0.0), pt)
    end

    # Feed CredalSet directly into DecisionAnalysis rules (GammaMaximin, SmoothAmbiguity, EAdmissible)
    pt = DecisionAnalysis.PayoffTable([:status_quo, :habitat_restore, :captive_breed],
                                      [:very_low, :low, :moderate, :high],
                                      [10.0 25.0 45.0 70.0;
                                       22.0 38.0 52.0 62.0;
                                       32.0 36.0 40.0 44.0])
    dp_credal = DecisionAnalysis.DecisionProblem(pt, cs)
    res_gmm = DecisionAnalysis.decide(dp_credal, DecisionAnalysis.GammaMaximin())
    res_sa = DecisionAnalysis.decide(dp_credal,
                                     DecisionAnalysis.DecisionRule(DecisionAnalysis.SmoothAmbiguity(0.1)))
    res_ea = DecisionAnalysis.decide(dp_credal, DecisionAnalysis.EAdmissible())
    @test res_gmm isa DecisionAnalysis.DecisionResult
    @test res_sa isa DecisionAnalysis.DecisionResult
    @test !isempty(res_ea.chosen)

    # Bin-edges mode
    cs_bins = experts_to_credal_set([f1, f2], [0.0, 0.35, 0.65, 1.0];
                                    state_labels=[:low, :medium, :high])
    @test length(DecisionAnalysis.state_labels(cs_bins)) == 3

    # Multivariate product-prior experts_to_credal_set (NamedTuple of vectors & Vector of NamedTuples)
    g1 = fit_beta_pert(0.05, 0.25, 0.6; expert=:e1, variable=:growth)
    g2 = fit_beta_pert(0.15, 0.45, 0.85; expert=:e2, variable=:growth)
    g3 = Normal(0.55, 0.12)
    f3 = fit_beta_pert(0.3, 0.65, 0.95; expert=:e3, variable=:survival)

    mv_marginals = (; survival=[f1, f2, f3], growth=[g1, g2, g3])
    mv_grids = (; survival=[0.2, 0.5, 0.8], growth=[0.25, 0.75])
    cs_mv = experts_to_credal_set(mv_marginals, mv_grids)
    @test cs_mv isa DecisionAnalysis.CredalSet
    @test DecisionAnalysis.state_labels(cs_mv) ==
          [:survival1_growth1, :survival2_growth1, :survival3_growth1,
           :survival1_growth2, :survival2_growth2, :survival3_growth2]
    @test length(DecisionAnalysis.extreme_points(cs_mv)) == 3

    # Compare against 1D marginals: marginalising reshaped joint recovers each expert's 1D marginal!
    cs_surv_1d = experts_to_credal_set([f1, f2, f3], mv_grids.survival)
    cs_grow_1d = experts_to_credal_set([g1, g2, g3], mv_grids.growth)
    for e in 1:3
        pt_joint = DecisionAnalysis.extreme_points(cs_mv)[e]
        @test isapprox(sum(pt_joint), 1.0; atol=1e-12)
        @test all(>=(0.0), pt_joint)
        M_joint = reshape(pt_joint, 3, 2)
        @test isapprox(vec(sum(M_joint; dims=2)),
                       DecisionAnalysis.extreme_points(cs_surv_1d)[e]; atol=1e-12)
        @test isapprox(vec(sum(M_joint; dims=1)),
                       DecisionAnalysis.extreme_points(cs_grow_1d)[e]; atol=1e-12)
    end

    # Vector-of-NamedTuples overload matches NamedTuple-of-vectors identically!
    mv_experts = [(; survival=f1, growth=g1), (; survival=f2, growth=g2),
                  (; survival=f3, growth=g3)]
    cs_mv_vec = experts_to_credal_set(mv_experts, mv_grids)
    @test cs_mv_vec == cs_mv

    # Per-factor state_labels NamedTuple (bin-edge auto-detection) and custom flat state_labels
    mv_bin_grids = (; survival=[0.0, 0.4, 0.7, 1.0], growth=[0.0, 0.5, 1.0])
    cs_mv_named = experts_to_credal_set(mv_marginals, mv_bin_grids;
                                        state_labels=(; survival=[:low, :mid, :high],
                                                      growth=[:slow, :fast]))
    @test DecisionAnalysis.state_labels(cs_mv_named) ==
          [:low_slow, :mid_slow, :high_slow, :low_fast, :mid_fast, :high_fast]
    @test length(DecisionAnalysis.extreme_points(cs_mv_named)) == 3
    cs_mv_flat = experts_to_credal_set(mv_experts, mv_bin_grids;
                                       state_labels=[:a, :b, :c, :d, :e, :f])
    @test DecisionAnalysis.state_labels(cs_mv_flat) == [:a, :b, :c, :d, :e, :f]
    @test DecisionAnalysis.extreme_points(cs_mv_flat) ==
          DecisionAnalysis.extreme_points(cs_mv_named)

    # 3-factor Cartesian product marginalisation check
    h_dists = [Normal(0.3, 0.1), Normal(0.7, 0.1)]
    mv3_m = (; a=[f1, f2], b=[g1, g2], c=h_dists)
    mv3_g = (; a=[0.3, 0.7], b=[0.2, 0.8], c=[0.2, 0.5, 0.8])
    cs_mv3 = experts_to_credal_set(mv3_m, mv3_g)
    @test length(DecisionAnalysis.state_labels(cs_mv3)) == 2 * 2 * 3
    @test length(DecisionAnalysis.extreme_points(cs_mv3)) == 2
    cs_c_1d = experts_to_credal_set(h_dists, mv3_g.c)
    for e in 1:2
        arr = reshape(DecisionAnalysis.extreme_points(cs_mv3)[e], 2, 2, 3)
        @test isapprox(vec(sum(arr; dims=(1, 2))),
                       DecisionAnalysis.extreme_points(cs_c_1d)[e]; atol=1e-12)
    end

    # Multivariate validation errors
    @test_throws ArgumentError experts_to_credal_set((; a=[f1, f2], b=[g1]),
                                                     (; a=[0.2, 0.8], b=[0.2, 0.8]))
    @test_throws ArgumentError experts_to_credal_set((; a=[f1, f2]),
                                                     (; a=[0.2, 0.8], b=[0.2, 0.8]))
    @test_throws ArgumentError experts_to_credal_set(NamedTuple[], mv_grids)

    # elicited_sample_belief
    sb = elicited_sample_belief(prior; n_draws=100, rng=Xoshiro(5))
    @test sb isa DecisionAnalysis.SampleBelief
    @test length(sb) == 100
    @test keys(sb.draws) == (:survival, :growth)
    sb_single = elicited_sample_belief(lp; n_draws=50, parameter=:p_estab, rng=Xoshiro(5))
    @test keys(sb_single.draws) == (:p_estab,)

    # elicited_additive_utility from AHP, Swing, and SMARTER weights
    A_ahp = [1.0 2.0 4.0; 0.5 1.0 2.0; 0.25 0.5 1.0]
    ahp = ahp_weights(A_ahp; criteria=[:biodiversity, :water, :cost])
    u_funcs = Dict(:biodiversity => DecisionAnalysis.LinearUtility(:biodiversity; worst=0,
                                                                   best=100),
                   :water => DecisionAnalysis.LinearUtility(:water; worst=0, best=10),
                   :cost => DecisionAnalysis.LinearUtility(:cost; worst=50, best=0))
    au = elicited_additive_utility(ahp, u_funcs)
    @test au isa DecisionAnalysis.AdditiveUtility
    @test isapprox(au((; biodiversity=100, water=10, cost=0)), 1.0; atol=1e-13)
    @test isapprox(au((; biodiversity=0, water=0, cost=50)), 0.0; atol=1e-13)
    sw = swing_weights([:biodiversity => 100, :water => 60, :cost => 40])
    au_sw = elicited_additive_utility(sw, u_funcs)
    @test isapprox(au_sw((; biodiversity=100, water=0, cost=50)), 0.5; atol=1e-13)

    # ------------------------------------------------------------------
    # 3. Extension 2: BayesianNetworks
    # ------------------------------------------------------------------
    bn = BayesianNetworks.bayesnet(:Flow => [:high, :low],
                                   :Riparian => [:intact, :degraded],
                                   :Health => [:good, :poor],
                                   :Pathogen => [:absent, :present],
                                   :Drought => [:absent, :present],
                                   :Dieback => [:absent, :present],
                                   :Condition => [:low, :medium, :high];
                                   mechanisms=[:Health => [:Flow, :Riparian],
                                               :Dieback => [:Pathogen, :Drought],
                                               :Condition => [:Flow, :Riparian]])
    m = BayesianNetworks.BayesModel(bn)

    ec_cain = cain_cpt([:Flow => [:high, :low], :Riparian => [:intact, :degraded]],
                       [:good, :poor],
                       [0.90, 0.10], [0.15, 0.85], [[0.55, 0.45], [0.50, 0.50]];
                       child_name=:Health)
    ec_nor = noisy_or_cpt([0.25, 0.40]; leak=0.05,
                          parent_names=[:Pathogen, :Drought], child_name=:Dieback)
    ec_rn = ranked_node_cpt([2.0, 1.0], [2, 2], 3; function_type=:wmean, variance=0.05,
                            parent_names=[:Flow, :Riparian], child_name=:Condition,
                            parent_states=[[:high, :low], [:intact, :degraded]],
                            child_states=[:low, :medium, :high])

    # elicited_cpt_to_factor produces valid FiniteKernel
    fk = elicited_cpt_to_factor(ec_cain)
    @test fk isa BayesianNetworks.FiniteKernel
    @test BayesianNetworks.is_normalized(fk)

    # Compatibility checks (valid & mismatch)
    @test check_bn_cpt_compatibility(m, ec_cain).compatible
    @test check_bn_cpt_compatibility(m, ec_nor).compatible
    @test check_bn_cpt_compatibility(m, ec_rn).compatible
    ec_wrong = noisy_or_cpt([0.3, 0.4]; parent_names=[:Drought, :Pathogen],
                            child_name=:Dieback)
    chk_wrong = check_bn_cpt_compatibility(m, ec_wrong)
    @test !chk_wrong.compatible
    @test_throws ArgumentError bind_elicited_cpt(m, ec_wrong)

    # Bind all elicited CPTs + root priors and run exact Bayesian inference!
    m = BayesianNetworks.bind_cpt(m,
                                  [:Flow => [0.6, 0.4],
                                   :Riparian => [0.7, 0.3],
                                   :Pathogen => [0.8, 0.2],
                                   :Drought => [0.75, 0.25]])
    m = bind_elicited_cpt(m, ec_cain)
    m = bind_elicited_cpt(m, ec_nor)
    m = bind_elicited_cpt(m, ec_rn)
    @test BayesianNetworks.has_semantics(m)
    marg_dieback = BayesianNetworks.marginal(m, :Dieback)
    # Exact analytical P(Dieback = absent) = 0.95 * (0.8 + 0.2*0.25) * (0.75 + 0.25*0.40)
    p_abs_exact = 0.95 * (0.8 + 0.2 * 0.25) * (0.75 + 0.25 * 0.40)
    @test isapprox(BayesianNetworks.probability(marg_dieback, :absent),
                   p_abs_exact; atol=1e-12)

    # ------------------------------------------------------------------
    # 4. Extension 3: ResilienceCore (Provenance Ledgers & CoarseningBound)
    # ------------------------------------------------------------------
    seeds = [SeedQuestion(:s1, 0.50), SeedQuestion(:s2, 10.0), SeedQuestion(:s3, 0.30)]
    exps = [ExpertAssessment(:e1, [0.3 0.5 0.7; 6.0 10.0 14.0; 0.1 0.3 0.5]),
            ExpertAssessment(:e2, [0.2 0.45 0.75; 5.0 9.0 15.0; 0.15 0.35 0.55])]
    ck = cooke_classical_model(seeds, exps)
    idea_s = idea_aggregate([IDEAEstimate(0.2, 0.6, 0.4, 0.8; expert=:e1, lower=0.0,
                                          upper=1.0),
                             IDEAEstimate(0.3, 0.7, 0.5, 0.8; expert=:e2, lower=0.0,
                                          upper=1.0)])
    card = ElicitationProtocolCard(; protocol=:cooke_classical, study_name=:test_study,
                                   target_variables=[:p], experts=[:e1, :e2],
                                   n_seed_questions=3)

    for obj in (ck, idea_s, idea_s.round1[1], f1, ahp, sw, ec_cain, card)
        evs = ResilienceCore.derivation_events(obj)
        led = ResilienceCore.derivation_ledger(obj)
        @test length(evs) == 1
        @test led isa ResilienceCore.ModelLedger
        d = ResilienceCore.ledger_dict(led)
        @test d["schema"] == ResilienceCore.DERIVATION_LEDGER_SCHEMA
    end

    # CoarseningBound: individual expert vs pooled Decision Maker (TV, L1, Wasserstein)
    cb_tv = elicitation_coarsening_bound([f1, f2], lp; metric=:tv)
    @test cb_tv isa ResilienceCore.CoarseningBound
    @test cb_tv.metric === :tv
    @test 0.0 <= cb_tv.error_bound <= 1.0
    @test cb_tv == ResilienceCore.coarsening_bound([f1, f2], lp; metric=:tv)
    @test cb_tv == ResilienceCore.coarsening_bound(lp; metric=:tv)

    cb_l1 = ResilienceCore.coarsening_bound([f1, f2], lp; metric=:l1)
    @test isapprox(cb_l1.error_bound, 2.0 * cb_tv.error_bound; atol=1e-12)
    cb_w1 = ResilienceCore.coarsening_bound(f1, lp; metric=:wasserstein)
    @test cb_w1.error_bound > 0.0

    # Triangle-inequality bound composition across LinearPool -> LogarithmicPool
    lgp = pool_experts([f1, f2], [0.6, 0.4]; method=:logarithmic)
    b1 = ResilienceCore.coarsening_bound([f1, f2], lp; metric=:tv, fine_model=:experts,
                                         coarse_model=:linear_dm)
    b2 = ResilienceCore.coarsening_bound(lp, lgp; metric=:tv, fine_model=:linear_dm,
                                         coarse_model=:log_dm)
    b_chain = ResilienceCore.compose_bounds(b1, b2)
    @test isapprox(b_chain.error_bound, b1.error_bound + b2.error_bound; atol=1e-14)
end
