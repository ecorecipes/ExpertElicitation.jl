module ExpertElicitationBayesianNetworksExt

using BayesianNetworks: BayesianNetworks, BayesModel, DEFAULT_ATOL, FiniteAxis, bind_cpt,
    cpt, has_variable, inputs, mechanism_of, states, syntax,
    variable_name
using ExpertElicitation: ElicitedCPT

function _elicited_cpt_to_factor(ecpt::ElicitedCPT)
    parent_axes = FiniteAxis[
        FiniteAxis(ecpt.parent_names[j], ecpt.parent_states[j])
            for j in eachindex(ecpt.parent_names)
    ]
    child_axis = FiniteAxis(ecpt.child_name, ecpt.child_states)
    return cpt(parent_axes, child_axis, ecpt.table)
end

function _check_bn_cpt_compatibility(m::BayesModel, ecpt::ElicitedCPT)
    bn = syntax(m)
    issues = String[]
    if !has_variable(bn, ecpt.child_name)
        push!(issues, "child variable :$(ecpt.child_name) is not present in BayesModel")
        return (; compatible = false, issues = issues)
    end
    bn_child_states = states(bn, ecpt.child_name)
    if bn_child_states != ecpt.child_states
        push!(
            issues,
            "child states mismatch for :$(ecpt.child_name): model has $bn_child_states, CPT has $(ecpt.child_states)"
        )
    end
    mech = mechanism_of(bn, ecpt.child_name)
    if mech === nothing
        push!(
            issues,
            "variable :$(ecpt.child_name) has no generating mechanism in BayesModel"
        )
        return (; compatible = false, issues = issues)
    end
    bn_parents = Symbol[variable_name(bn, p) for p in inputs(bn, mech)]
    if bn_parents != ecpt.parent_names
        push!(
            issues,
            "parent order/names mismatch for :$(ecpt.child_name): model has $bn_parents, CPT has $(ecpt.parent_names)"
        )
    else
        for (j, pname) in enumerate(bn_parents)
            bn_pstates = states(bn, pname)
            if bn_pstates != ecpt.parent_states[j]
                push!(
                    issues,
                    "parent :$pname state mismatch: model has $bn_pstates, CPT has $(ecpt.parent_states[j])"
                )
            end
        end
    end
    expected_sz = Tuple(
        vcat(
            Int[length(ps) for ps in ecpt.parent_states],
            length(ecpt.child_states)
        )
    )
    if size(ecpt.table) != expected_sz
        push!(issues, "CPT array size $(size(ecpt.table)) != expected $expected_sz")
    end
    # Verify row stochasticity
    p_dims = Tuple(length(ps) for ps in ecpt.parent_states)
    C = length(ecpt.child_states)
    max_dev = 0.0
    for idx in CartesianIndices(p_dims)
        row_sum = 0.0
        for c in 1:C
            v = ecpt.table[idx, c]
            if !isfinite(v) || v < -DEFAULT_ATOL
                push!(issues, "invalid CPT entry $v at index $(Tuple(idx)), child state $c")
                break
            end
            row_sum += v
        end
        max_dev = max(max_dev, abs(row_sum - 1.0))
    end
    if max_dev > DEFAULT_ATOL
        push!(issues, "CPT row normalisation deviation $max_dev exceeds $DEFAULT_ATOL")
    end
    return (; compatible = isempty(issues), issues = issues)
end

function _bind_elicited_cpt(
        m::BayesModel, ecpt::ElicitedCPT;
        atol::Real = DEFAULT_ATOL,
        renormalize::Bool = false
    )
    chk = _check_bn_cpt_compatibility(m, ecpt)
    if !chk.compatible && !(
            renormalize && length(chk.issues) == 1 &&
                occursin("normalisation", chk.issues[1])
        )
        throw(
            ArgumentError(
                "ElicitedCPT for :$(ecpt.child_name) is incompatible with BayesModel: " *
                    join(chk.issues, "; ")
            )
        )
    end
    return bind_cpt(m, ecpt.child_name => ecpt.table; atol, renormalize)
end

end # module ExpertElicitationBayesianNetworksExt
