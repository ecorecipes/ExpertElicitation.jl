@testset "MCDA weights (AHP, Swing, SMART/SMARTS/SMARTER) and ProtocolCard" begin
    # 1. Single-expert AHP (consistent & inconsistent)
    w_true = [0.5, 0.3, 0.2]
    A_cons = [w_true[i] / w_true[j] for i in 1:3, j in 1:3]
    r_eig = ahp_weights(A_cons; method=:eigenvector,
                        criteria=[:biodiversity, :connectivity, :cost])
    r_geo = ahp_weights(A_cons; method=:geometric,
                        criteria=[:biodiversity, :connectivity, :cost])
    @test isapprox(r_eig.weights, w_true; atol=1e-13)
    @test isapprox(r_geo.weights, w_true; atol=1e-13)
    @test isapprox(r_eig.lambda_max, 3.0; atol=1e-13)
    @test r_eig.ci < 1e-13
    @test r_eig.cr < 1e-13
    @test r_eig.is_consistent

    # 2x2 is always consistent (CR == 0)
    r2 = ahp_weights([1.0 4.0; 0.25 1.0])
    @test isapprox(r2.weights, [0.8, 0.2]; atol=1e-13)
    @test r2.cr == 0.0

    # Strongly inconsistent 3x3 triggers AHPConsistencyError when strict=true
    A_bad = [1.0 5.0 1 / 5; 1 / 5 1.0 5.0; 5.0 1 / 5 1.0]
    r_bad = ahp_weights(A_bad)
    @test !r_bad.is_consistent
    @test r_bad.cr > 0.10
    @test_throws AHPConsistencyError ahp_weights(A_bad; strict=true, max_cr=0.10)
    # Reciprocity violation throws AHPConsistencyError
    @test_throws AHPConsistencyError ahp_weights([1.0 3.0; 2.0 1.0])
    @test_throws AHPConsistencyError ahp_weights([1.0 -1.0; -1.0 1.0])

    # Group AHP (AIJ and AIP)
    A1 = [1.0 3.0 5.0; 1 / 3 1.0 2.0; 1 / 5 1 / 2 1.0]
    A2 = [1.0 2.0 4.0; 1 / 2 1.0 3.0; 1 / 4 1 / 3 1.0]
    g_aij = ahp_group_weights([A1, A2]; aggregation=:aij, method=:eigenvector,
                              criteria=[:bio, :conn, :cost])
    g_aip = ahp_group_weights([A1, A2]; aggregation=:aip, method=:eigenvector,
                              criteria=[:bio, :conn, :cost])
    @test g_aij isa AHPGroupResult && g_aip isa AHPGroupResult
    @test isapprox(sum(g_aij.weights), 1.0; atol=1e-13)
    @test isapprox(sum(g_aip.weights), 1.0; atol=1e-13)
    @test g_aij.is_consistent && g_aip.is_consistent
    # For geometric method, AIJ == AIP identically!
    g_aij_g = ahp_group_weights([A1, A2]; aggregation=:aij, method=:geometric)
    g_aip_g = ahp_group_weights([A1, A2]; aggregation=:aip, method=:geometric)
    @test isapprox(g_aij_g.weights, g_aip_g.weights; atol=1e-13)

    # 2. Swing weighting & rank-order consistency
    sw = swing_weights([:biodiversity => 100, :habitat => 70, :cost => 40];
                       expected_order=[:biodiversity, :habitat, :cost])
    @test isapprox(sw.weights, [100 / 210, 70 / 210, 40 / 210]; atol=1e-14)
    @test sw.rank_consistent
    sw_bad = swing_weights((; biodiversity=80, habitat=100, cost=40);
                           expected_order=[:biodiversity, :habitat, :cost])
    @test !sw_bad.rank_consistent

    # 3. SMART / SMARTS / SMARTER (ROC centroid weights)
    sm = smart_weights([10.0, 25.0, 65.0]; method=:smart, criteria=[:c, :b, :a])
    @test isapprox(sm.weights, [0.10, 0.25, 0.65]; atol=1e-14)
    roc4 = smart_weights(4; method=:smarter, criteria=[:a, :b, :c, :d])
    @test isapprox(roc4.weights,
                   [(1 + 1 / 2 + 1 / 3 + 1 / 4) / 4, (1 / 2 + 1 / 3 + 1 / 4) / 4,
                    (1 / 3 + 1 / 4) / 4, (1 / 4) / 4]; atol=1e-14)
    @test isapprox(sum(roc4.weights), 1.0; atol=1e-14)
    # Tied ranks share average ROC weight
    roc_tied = smart_weights([1, 2, 2, 4]; method=:smarter)
    @test isapprox(roc_tied.weights[2], roc_tied.weights[3]; atol=1e-14)
    @test isapprox(sum(roc_tied.weights), 1.0; atol=1e-14)

    # 4. ElicitationProtocolCard + Tables.jl + show
    card = ElicitationProtocolCard(; protocol=:cooke_classical,
                                   study_name=:amphibian_survival,
                                   target_variables=[:p_survive, :r_max],
                                   experts=[:e1, :e2, :e3],
                                   facilitator="S. Frost",
                                   n_rounds=2,
                                   n_seed_questions=10,
                                   aggregation_method=:global_weights,
                                   notes="Structured IDEA + Cooke workshop",
                                   diagnostics=Dict(:alpha_star => 0.05))
    @test Tables.istable(ElicitationProtocolCard)
    @test length(collect(Tables.rows(card))) == 1
    for obj in (r_eig, g_aij, sw, roc4, card)
        @test Tables.istable(typeof(obj))
        @test !isempty(sprint(show, MIME("text/plain"), obj))
    end
end
