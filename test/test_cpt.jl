@testset "Structured CPT elicitation (Cain, Noisy-OR, Noisy-MAX, Ranked Nodes)" begin
    # 1. Cain (2001) CPT
    cain = cain_cpt([:flow => [:high, :medium, :low],
                     :riparian => [:intact, :degraded],
                     :runoff => [:low, :high]],
                    [:healthy, :stressed, :degraded],
                    [0.85, 0.12, 0.03],
                    [0.05, 0.25, 0.70],
                    [[[0.65, 0.25, 0.10], [0.40, 0.35, 0.25]],
                     [0.50, 0.32, 0.18],
                     [0.60, 0.28, 0.12]];
                    child_name=:stream_health)
    @test cain isa ElicitedCPT{4}
    @test size(cain.table) == (3, 2, 2, 3)
    # Exact reproduction of anchor_best, anchor_worst, and all single-parent anchors!
    @test isapprox(vec(cain.table[1, 1, 1, :]), [0.85, 0.12, 0.03]; atol=1e-14)
    @test isapprox(vec(cain.table[3, 2, 2, :]), [0.05, 0.25, 0.70]; atol=1e-14)
    @test isapprox(vec(cain.table[2, 1, 1, :]), [0.65, 0.25, 0.10]; atol=1e-14)
    @test isapprox(vec(cain.table[3, 1, 1, :]), [0.40, 0.35, 0.25]; atol=1e-14)
    @test isapprox(vec(cain.table[1, 2, 1, :]), [0.50, 0.32, 0.18]; atol=1e-14)
    @test isapprox(vec(cain.table[1, 1, 2, :]), [0.60, 0.28, 0.12]; atol=1e-14)
    # Row stochasticity everywhere
    for idx in CartesianIndices((3, 2, 2))
        row = vec(cain.table[idx, :])
        @test all(x -> 0.0 <= x <= 1.0, row)
        @test isapprox(sum(row), 1.0; atol=1e-13)
    end
    # Elicitation effort reduction: 2 + (2 + 1 + 1) = 6 vs 12 full rows
    @test cain.metadata[:n_full_rows] == 12
    @test cain.metadata[:n_elicited_rows] == 6
    @test Tables.istable(typeof(cain))
    @test length(collect(Tables.rows(cain))) == 12

    # 2. Noisy-OR CPT
    nor = noisy_or_cpt([0.2, 0.5, 0.8]; leak=0.05,
                       parent_names=[:pathogen, :drought, :pollution],
                       child_name=:mortality)
    @test size(nor.table) == (2, 2, 2, 2)
    @test isapprox(nor.table[1, 1, 1, 1], 0.95; atol=1e-14)
    @test isapprox(nor.table[1, 1, 1, 2], 0.05; atol=1e-14)
    @test isapprox(nor.table[2, 1, 1, 1], 0.95 * 0.2; atol=1e-14)
    @test isapprox(nor.table[2, 2, 2, 1], 0.95 * 0.2 * 0.5 * 0.8; atol=1e-14)
    @test_throws ArgumentError noisy_or_cpt([1.2, 0.5])
    @test_throws ArgumentError noisy_or_cpt([0.2]; leak=-0.1)

    # 3. Noisy-MAX CPT & exact reduction to Noisy-OR
    p1 = [1.0 0.0; 0.2 0.8]
    p2 = [1.0 0.0; 0.5 0.5]
    p3 = [1.0 0.0; 0.8 0.2]
    nmax_bin = noisy_max_cpt([p1, p2, p3]; leak_dist=[0.95, 0.05],
                             parent_names=[:pathogen, :drought, :pollution],
                             child_name=:mortality,
                             parent_states=[[:absent, :present] for _ in 1:3],
                             child_states=[:absent, :present])
    @test isapprox(nmax_bin.table, nor.table; atol=1e-14)

    # Multi-state Noisy-MAX (3 states)
    m1 = [1.0 0.0 0.0; 0.4 0.5 0.1; 0.1 0.3 0.6]
    m2 = [1.0 0.0 0.0; 0.5 0.4 0.1; 0.2 0.3 0.5]
    nmax3 = noisy_max_cpt([m1, m2]; leak_dist=[0.85, 0.12, 0.03], child_name=:stress)
    @test size(nmax3.table) == (3, 3, 3)
    @test isapprox(vec(nmax3.table[1, 1, :]), [0.85, 0.12, 0.03]; atol=1e-14)
    # Higher parent severity shifts mass stochastically toward high stress
    @test nmax3.table[3, 3, 3] > nmax3.table[2, 2, 3] > nmax3.table[1, 1, 3]

    # 4. Fenton, Neil & Caballero (2007) Ranked-Node CPTs
    for ftype in (:wmean, :wmin, :wmax, :mixminmax)
        rn = ranked_node_cpt([3.0, 1.0], [3, 3], 3; function_type=ftype, variance=0.04,
                             w_min=2.0, w_max=1.0,
                             parent_names=[:habitat, :water], child_name=:condition)
        @test size(rn.table) == (3, 3, 3)
        for idx in CartesianIndices((3, 3))
            row = vec(rn.table[idx, :])
            @test all(x -> 0.0 <= x <= 1.0, row)
            @test isapprox(sum(row), 1.0; atol=1e-13)
        end
        # High-high always puts majority mass on :high, low-low on :low
        @test rn.table[3, 3, 3] > rn.table[3, 3, 1]
        @test rn.table[1, 1, 1] > rn.table[1, 1, 3]
    end
    # Limiting behavior: tiny variance concentrates near-1.0 mass on matching state
    rn_sharp = ranked_node_cpt([1.0, 1.0], [3, 3], 3; function_type=:wmean, variance=1e-5)
    @test rn_sharp.table[2, 2, 2] > 0.999
    # Large variance approaches uniform 1/3
    rn_flat = ranked_node_cpt([1.0, 1.0], [3, 3], 3; function_type=:wmean, variance=100.0)
    @test isapprox(vec(rn_flat.table[2, 2, :]), fill(1 / 3, 3); atol=1e-3)

    @test occursin("ElicitedCPT", sprint(show, MIME("text/plain"), cain))
end
