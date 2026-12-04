@testset "weak-dependency extension stubs (unloaded)" begin
    d1 = Normal(0.5, 0.1)
    d2 = Normal(0.6, 0.12)
    lp = LinearPool([d1, d2])
    ecpt = noisy_or_cpt([0.3, 0.5])
    sw = swing_weights([100.0, 50.0]; criteria = [:a, :b])
    mc_u = mc_stoc(d1, :U; nsu = 10)
    env_tb = apply_transfer_bias(d1, ProxyTransferShift(-0.1, 0.05; variance_inflation = 1.2))
    mc_v = mc_stoc(d2, :V; nsv = 10)
    mc_vu = mc_u + mc_v

    for (fn, pkg, thunk) in (
            (
                :experts_to_credal_set, :DecisionAnalysis,
                () -> experts_to_credal_set([d1, d2], [0.3, 0.5, 0.7]),
            ),
            (
                :elicited_sample_belief, :DecisionAnalysis,
                () -> elicited_sample_belief(lp; n_draws = 10),
            ),
            (
                :elicited_additive_utility, :DecisionAnalysis,
                () -> elicited_additive_utility(sw, [:a, :b]),
            ),
            (
                :mc_to_sample_belief, :DecisionAnalysis,
                () -> mc_to_sample_belief(mc_u),
            ),
            (
                :transfer_to_credal_set, :DecisionAnalysis,
                () -> transfer_to_credal_set(env_tb, [0.2, 0.5, 0.8]),
            ),
            (
                :mc_decision_problem, :DecisionAnalysis,
                () -> mc_decision_problem((; a = mc_vu, b = mc_vu + 1.0), (; u = mc_u)),
            ),
            (
                :mc_guardrail_audit, :DecisionAnalysis,
                () -> mc_guardrail_audit(
                    (; a = mc_vu, b = mc_vu + 1.0),
                    (; res = (; a = mc_vu, b = mc_vu)),
                    (; res = 0.5),
                    (; res = 0.8)
                ),
            ),
            (
                :mc_evsi, :DecisionAnalysis,
                () -> mc_evsi((; a = mc_vu, b = mc_vu + 1.0), (; u = mc_u), nothing),
            ),
            (
                :mc_sensitivity_vs_voi, :DecisionAnalysis,
                () -> mc_sensitivity_vs_voi(
                    (; a = mc_vu, b = mc_vu + 1.0), (; v = mc_v), (; u = mc_u)
                ),
            ),
            (
                :elicited_cpt_to_factor, :BayesianNetworks,
                () -> elicited_cpt_to_factor(ecpt),
            ),
            (
                :bind_elicited_cpt, :BayesianNetworks,
                () -> bind_elicited_cpt(nothing, ecpt),
            ),
            (
                :check_bn_cpt_compatibility, :BayesianNetworks,
                () -> check_bn_cpt_compatibility(nothing, ecpt),
            ),
            (
                :elicitation_coarsening_bound, :ResilienceCore,
                () -> elicitation_coarsening_bound([d1, d2], lp),
            ),
        )
        err = try
            thunk()
            nothing
        catch e
            e
        end
        @test err isa MissingElicitationExtensionError
        @test err isa ElicitationError
        @test err.fn === fn
        @test err.pkg === pkg
        @test occursin(String(pkg), sprint(showerror, err))
    end
end
