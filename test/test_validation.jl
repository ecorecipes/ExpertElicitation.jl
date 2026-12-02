@testset "Cross-language validation against R (SHELF, ahpsurvey) and Python (SciPy/NumPy)" begin
    fix_dir = joinpath(@__DIR__, "fixtures", "validation")
    shelf = JSON.parsefile(joinpath(fix_dir, "shelf_reference.json"))
    ahp_ref = JSON.parsefile(joinpath(fix_dir, "ahpsurvey_reference.json"))
    py_ref = JSON.parsefile(joinpath(fix_dir, "scipy_elicitation_reference.json"))

    # ------------------------------------------------------------------
    # 1. R SHELF 1.13.0: Distribution fitting & LinearPool
    # ------------------------------------------------------------------
    @testset "R SHELF 1.13.0 fitdist and linear pool" begin
        for (cname, c) in shelf["cases"]
            lo = c["lower"] === nothing ? -Inf : Float64(c["lower"])
            hi = c["upper"] === nothing ? Inf : Float64(c["upper"])
            tdf = Float64(c["tdf"])
            judg = if haskey(c, "bin_edges")
                RouletteJudgement(
                    Float64.(c["bin_edges"]), Float64.(c["chips"]);
                    lower = lo, upper = hi
                )
            else
                QuantileJudgement(
                    Float64.(c["probs"]), Float64.(c["vals"]);
                    lower = lo, upper = hi
                )
            end

            fn = fit_elicited_distribution(judg; family = :normal)
            @test isapprox(
                fn.params.mean, Float64(c["normal"]["mean"]); rtol = 1.0e-3,
                atol = 1.0e-3
            )
            @test isapprox(fn.params.sd, Float64(c["normal"]["sd"]); rtol = 1.0e-3, atol = 1.0e-3)
            @test fn.ssq <= Float64(c["normal"]["ssq"]) + 1.0e-6

            ft = fit_elicited_distribution(judg; family = :t, tdf = tdf)
            @test isapprox(
                ft.params.location, Float64(c["t"]["location"]); rtol = 1.0e-3,
                atol = 1.0e-3
            )
            @test isapprox(ft.params.scale, Float64(c["t"]["scale"]); rtol = 1.0e-3, atol = 1.0e-3)
            @test ft.ssq <= Float64(c["t"]["ssq"]) + 1.0e-6

            if haskey(c, "gamma")
                fg = fit_elicited_distribution(judg; family = :gamma)
                @test isapprox(
                    fg.params.shape, Float64(c["gamma"]["shape"]); rtol = 5.0e-3,
                    atol = 5.0e-3
                )
                @test isapprox(
                    fg.params.rate, Float64(c["gamma"]["rate"]); rtol = 5.0e-3,
                    atol = 5.0e-3
                )
                @test fg.ssq <= Float64(c["gamma"]["ssq"]) + 1.0e-5
            end
            if haskey(c, "lognormal")
                fln = fit_elicited_distribution(judg; family = :lognormal)
                @test isapprox(
                    fln.params.meanlog, Float64(c["lognormal"]["meanlog"]);
                    rtol = 2.0e-3, atol = 2.0e-3
                )
                @test isapprox(
                    fln.params.sdlog, Float64(c["lognormal"]["sdlog"]);
                    rtol = 2.0e-3, atol = 2.0e-3
                )
                @test fln.ssq <= Float64(c["lognormal"]["ssq"]) + 1.0e-6
            end
            if haskey(c, "beta")
                fb = fit_elicited_distribution(judg; family = :beta)
                @test isapprox(
                    fb.params.shape1, Float64(c["beta"]["shape1"]); rtol = 5.0e-3,
                    atol = 5.0e-3
                )
                @test isapprox(
                    fb.params.shape2, Float64(c["beta"]["shape2"]); rtol = 5.0e-3,
                    atol = 5.0e-3
                )
                @test fb.ssq <= Float64(c["beta"]["ssq"]) + 1.0e-5
            end
        end

        # Multi-expert linear pool CDF & quantile validation against SHELF::plinearpool / qlinearpool
        lp_ref = shelf["linear_pool"]
        beta_dists = [
            Beta(
                Float64(lp_ref["beta_params"]["shape1"][i]),
                Float64(lp_ref["beta_params"]["shape2"][i])
            ) for i in 1:3
        ]
        norm_dists = [
            Normal(
                Float64(lp_ref["normal_params"]["mean"][i]),
                Float64(lp_ref["normal_params"]["sd"][i])
            ) for i in 1:3
        ]
        x_eval = Float64.(lp_ref["x_eval"])
        q_eval = Float64.(lp_ref["q_eval"])
        w_eq = Float64.(lp_ref["weights_equal"])
        w_uneq = Float64.(lp_ref["weights_unequal"])

        lp_b_eq = LinearPool(beta_dists, w_eq)
        lp_b_un = LinearPool(beta_dists, w_uneq)
        lp_n_un = LinearPool(norm_dists, w_uneq)

        @test isapprox(
            [cdf(lp_b_eq, x) for x in x_eval],
            Float64.(lp_ref["beta_equal_cdf"]); atol = 1.0e-9
        )
        @test isapprox(
            [quantile(lp_b_eq, q) for q in q_eval],
            Float64.(lp_ref["beta_equal_quantile"]); atol = 1.0e-4
        )
        @test isapprox(
            [cdf(lp_b_un, x) for x in x_eval],
            Float64.(lp_ref["beta_unequal_cdf"]); atol = 1.0e-9
        )
        @test isapprox(
            [quantile(lp_b_un, q) for q in q_eval],
            Float64.(lp_ref["beta_unequal_quantile"]); atol = 1.0e-4
        )
        @test isapprox(
            [cdf(lp_n_un, x) for x in x_eval],
            Float64.(lp_ref["normal_unequal_cdf"]); atol = 1.0e-9
        )
        @test isapprox(
            [quantile(lp_n_un, q) for q in q_eval],
            Float64.(lp_ref["normal_unequal_quantile"]); atol = 1.0e-4
        )
    end

    # ------------------------------------------------------------------
    # 2. R ahpsurvey 0.4.3: AHP weights, CR, AIJ & AIP
    # ------------------------------------------------------------------
    @testset "R ahpsurvey 0.4.3 single and group AHP" begin
        for (_, c) in ahp_ref["single"]
            A = reduce(vcat, [Float64.(row)' for row in c["matrix"]])
            crit = Symbol.(c["criteria"])
            r_e = ahp_weights(A; method = :eigenvector, criteria = crit, ri = :saaty)
            r_g = ahp_weights(A; method = :geometric, criteria = crit, ri = :saaty)
            @test isapprox(r_e.weights, Float64.(c["weights_eigen"]); atol = 1.0e-10)
            @test isapprox(r_e.weights, Float64.(c["weights_eigen_ahpsurvey"]); atol = 1.0e-4)
            @test isapprox(r_g.weights, Float64.(c["weights_geometric"]); atol = 1.0e-10)
            @test isapprox(r_e.lambda_max, Float64(c["lambda_max"]); atol = 1.0e-10)
            @test isapprox(r_e.ci, Float64(c["ci"]); atol = 1.0e-10)
            @test isapprox(r_e.cr, Float64(c["cr_saaty"]); atol = 1.0e-10)
        end

        grp = ahp_ref["group_4x4"]
        mats = [reduce(vcat, [Float64.(row)' for row in M]) for M in grp["matrices"]]
        crit = Symbol.(grp["criteria"])
        aij_e = ahp_group_weights(
            mats; aggregation = :aij, method = :eigenvector,
            criteria = crit, ri = :saaty
        )
        aij_g = ahp_group_weights(
            mats; aggregation = :aij, method = :geometric,
            criteria = crit, ri = :saaty
        )
        aip_e = ahp_group_weights(
            mats; aggregation = :aip, method = :eigenvector,
            criteria = crit, ri = :saaty
        )
        aip_g = ahp_group_weights(
            mats; aggregation = :aip, method = :geometric,
            criteria = crit, ri = :saaty
        )
        aij_ref_mat = reduce(vcat, [Float64.(row)' for row in grp["aij_matrix"]])
        @test isapprox(aij_e.aggregated_matrix, aij_ref_mat; atol = 1.0e-10)
        @test isapprox(aij_e.weights, Float64.(grp["aij_weights_eigen"]); atol = 1.0e-10)
        @test isapprox(aij_g.weights, Float64.(grp["aij_weights_geometric"]); atol = 1.0e-10)
        @test isapprox(aij_e.cr, Float64(grp["aij_cr_saaty"]); atol = 1.0e-10)
        @test isapprox(aip_e.weights, Float64.(grp["aip_weights_eigen"]); atol = 1.0e-10)
        @test isapprox(aip_g.weights, Float64.(grp["aip_weights_geometric"]); atol = 1.0e-10)
    end

    # ------------------------------------------------------------------
    # 3. Python SciPy/NumPy: Cooke, Beta-PERT, IDEA, LogPool, Divergences, CPTs, MCDA
    # ------------------------------------------------------------------
    @testset "Python SciPy 1.13.1 / NumPy 2.0.2 references" begin
        # 3a. Cooke Classical Model (3-quantile global & item, and 5-quantile global)
        for key in ("three_quantile", "five_quantile")
            ck_ref = py_ref["cooke"][key]
            probs = Float64.(ck_ref["probs"])
            ov = Float64(ck_ref["overshoot"])
            seeds = [
                SeedQuestion(Symbol(:s, i), Float64(r))
                    for (i, r) in enumerate(ck_ref["seed_realizations"])
            ]
            E = length(ck_ref["expert_seed_quantiles"])
            exps = ExpertAssessment[]
            for e in 1:E
                sq = reduce(
                    vcat,
                    [
                        Float64.(row)'
                            for row in ck_ref["expert_seed_quantiles"][e]
                    ]
                )
                tq = reduce(
                    vcat,
                    [
                        Float64.(row)'
                            for row in ck_ref["expert_target_quantiles"][e]
                    ]
                )
                push!(exps, ExpertAssessment(Symbol(:e, e), sq, tq; probs))
            end

            for (mode_key, iw) in (("global_weight", false), ("item_weight", true))
                haskey(ck_ref, mode_key) || continue
                ref = ck_ref[mode_key]
                res = cooke_classical_model(seeds, exps; overshoot = ov, item_weights = iw)
                @test isapprox(res.calibration, Float64.(ref["calibration"]); atol = 1.0e-12)
                @test isapprox(
                    res.information_seed, Float64.(ref["information_seed"]);
                    atol = 1.0e-12
                )
                @test isapprox(res.alpha_star, Float64(ref["alpha_star"]); atol = 1.0e-12)
                @test isapprox(
                    res.global_weights, Float64.(ref["global_weights"]);
                    atol = 1.0e-12
                )
                @test isapprox(
                    res.dm_calibration, Float64(ref["dm_calibration"]);
                    atol = 1.0e-12
                )
                @test isapprox(
                    res.dm_information_seed,
                    Float64(ref["dm_information_seed"]); atol = 1.0e-12
                )
                @test isapprox(
                    res.dm_combined_score, Float64(ref["dm_combined_score"]);
                    atol = 1.0e-12
                )
                dm_tq_ref = reduce(
                    vcat,
                    [
                        Float64.(row)'
                            for row in ref["dm_target_quantiles"]
                    ]
                )
                ew_tq_ref = reduce(
                    vcat,
                    [
                        Float64.(row)'
                            for row in ref["ew_target_quantiles"]
                    ]
                )
                @test isapprox(res.dm_target_quantiles, dm_tq_ref; atol = 1.0e-11)
                @test isapprox(res.ew_target_quantiles, ew_tq_ref; atol = 1.0e-11)
                @test isapprox(
                    res.ew_calibration, Float64(ref["ew_calibration"]);
                    atol = 1.0e-12
                )
                @test isapprox(
                    res.ew_information_seed,
                    Float64(ref["ew_information_seed"]); atol = 1.0e-12
                )
            end
        end

        # 3b. Modified Beta-PERT
        for c in py_ref["beta_pert"]
            p = fit_beta_pert(c["min"], c["mode"], c["max"]; lambda = c["lambda"])
            @test isapprox(p.params.shape1, Float64(c["shape1"]); atol = 1.0e-13)
            @test isapprox(p.params.shape2, Float64(c["shape2"]); atol = 1.0e-13)
            @test isapprox(mean(p.distribution), Float64(c["mean"]); atol = 1.0e-13)
            @test isapprox(var(p.distribution), Float64(c["variance"]); atol = 1.0e-13)
            @test isapprox(
                [pdf(p.distribution, x) for x in Float64.(c["x_eval"])],
                Float64.(c["pdf"]); atol = 1.0e-12
            )
            @test isapprox(
                [cdf(p.distribution, x) for x in Float64.(c["x_eval"])],
                Float64.(c["cdf"]); atol = 1.0e-12
            )
            @test isapprox(
                [quantile(p.distribution, q) for q in Float64.(c["q_eval"])],
                Float64.(c["quantile"]); atol = 1.0e-12
            )
        end

        # 3c. IDEA four-step rescaling
        for c in py_ref["idea_four_step"]
            lo = c["lower"] === nothing ? -Inf : Float64(c["lower"])
            hi = c["upper"] === nothing ? Inf : Float64(c["upper"])
            res = idea_four_step_rescale(
                c["low"], c["high"], c["best"], c["confidence"];
                target = c["target"], scale = Symbol(c["scale"]),
                lower = lo, upper = hi
            )
            @test isapprox(res.low, Float64(c["rescaled_low"]); atol = 1.0e-13)
            @test isapprox(res.best, Float64(c["rescaled_best"]); atol = 1.0e-13)
            @test isapprox(res.high, Float64(c["rescaled_high"]); atol = 1.0e-13)
        end

        # 3d. Heterogeneous LogarithmicPool & inter-expert divergences
        pd = py_ref["pooling_and_divergences"]
        hlp_ref = pd["heterogeneous_log_pool"]
        hlp = LogarithmicPool([Gamma(4.0, 2.0), LogNormal(1.8, 0.4)], [0.6, 0.4])
        @test isapprox(hlp.log_norm_const, Float64(hlp_ref["logZ"]); atol = 1.0e-9)
        @test isapprox(mean(hlp), Float64(hlp_ref["mean"]); atol = 1.0e-8)
        @test isapprox(var(hlp), Float64(hlp_ref["variance"]); atol = 1.0e-7)
        @test isapprox(
            [pdf(hlp, x) for x in Float64.(hlp_ref["x_eval"])],
            Float64.(hlp_ref["pdf"]); atol = 1.0e-9
        )
        @test isapprox(
            [cdf(hlp, x) for x in Float64.(hlp_ref["x_eval"])],
            Float64.(hlp_ref["cdf"]); atol = 1.0e-9
        )

        nd_ref = pd["normal_divergences"]
        for m in (:kl, :js, :tv, :wasserstein)
            @test isapprox(
                distribution_divergence(
                    Normal(2.0, 1.0), Normal(3.5, 1.5);
                    metric = m
                ), Float64(nd_ref[String(m)]);
                atol = 1.0e-7
            )
        end
        bd_ref = pd["beta_divergences"]
        for m in (:kl, :js, :tv, :wasserstein)
            @test isapprox(
                distribution_divergence(
                    Beta(2.0, 5.0), Beta(4.0, 3.0);
                    metric = m
                ), Float64(bd_ref[String(m)]);
                atol = 1.0e-6
            )
        end

        # 3e. Structured CPTs (Noisy-OR, Noisy-MAX, Ranked Nodes, Cain)
        cpts = py_ref["cpts"]
        nor_r = cpts["noisy_or"]
        nor = noisy_or_cpt(Float64.(nor_r["inhibitor_probs"]); leak = Float64(nor_r["leak"]))
        for i in 1:2, j in 1:2, k in 1:2, c in 1:2
            @test isapprox(
                nor.table[i, j, k, c], Float64(nor_r["table"][i][j][k][c]);
                atol = 1.0e-14
            )
        end

        nmax_r = cpts["noisy_max"]
        pcpts = [reduce(vcat, [Float64.(row)' for row in M]) for M in nmax_r["parent_cpts"]]
        nmax = noisy_max_cpt(pcpts; leak_dist = Float64.(nmax_r["leak_dist"]))
        for i in 1:3, j in 1:3, c in 1:3
            @test isapprox(
                nmax.table[i, j, c], Float64(nmax_r["table"][i][j][c]);
                atol = 1.0e-14
            )
        end

        rn_r = cpts["ranked_nodes"]
        for ftype in (:wmean, :wmin, :wmax, :mixminmax)
            rn = ranked_node_cpt(
                Float64.(rn_r["parent_weights"]),
                Int.(rn_r["parent_n_states"]),
                Int(rn_r["child_n_states"]);
                function_type = ftype,
                variance = Float64(rn_r["variance"]),
                w_min = Float64(rn_r["w_min"]),
                w_max = Float64(rn_r["w_max"])
            )
            ref_tab = rn_r["tables"][String(ftype)]
            for i in 1:3, j in 1:3, c in 1:3
                @test isapprox(rn.table[i, j, c], Float64(ref_tab[i][j][c]); atol = 1.0e-12)
            end
        end

        cain_r = cpts["cain_additive"]
        cain = cain_cpt(
            [[:b, :w], [:b, :w], [:b, :w]], [:good, :bad],
            Float64.(cain_r["anchor_best"]), Float64.(cain_r["anchor_worst"]),
            [Float64.(v) for v in cain_r["single_step_worst"]]
        )
        for i in 1:2, j in 1:2, k in 1:2, c in 1:2
            @test isapprox(
                cain.table[i, j, k, c], Float64(cain_r["table"][i][j][k][c]);
                atol = 1.0e-14
            )
        end

        # 3f. Swing & SMARTER ROC weights
        mcda_r = py_ref["mcda"]
        sw = swing_weights(Float64.(mcda_r["swing"]["scores"]))
        @test isapprox(sw.weights, Float64.(mcda_r["swing"]["weights"]); atol = 1.0e-14)
        for (k, key) in ((3, "k3"), (4, "k4"), (5, "k5"), (6, "k6"))
            @test isapprox(
                smart_weights(k; method = :smarter).weights,
                Float64.(mcda_r["smarter_roc"][key]); atol = 1.0e-14
            )
        end
        @test isapprox(
            smart_weights([1, 2, 2, 4]; method = :smarter).weights,
            Float64.(mcda_r["smarter_tied_1_2_2_4"]); atol = 1.0e-14
        )
    end
end
