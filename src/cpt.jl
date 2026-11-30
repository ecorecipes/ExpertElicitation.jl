# Structured Conditional Probability Table (CPT) elicitation for Bayesian networks:
# - Cain (2001) anchor-and-interpolation calculator (`cain_cpt`)
# - Henrion (1989) Noisy-OR (`noisy_or_cpt`) & Diez (1993) Noisy-MAX (`noisy_max_cpt`)
# - Fenton, Neil & Caballero (2007) Truncated-Normal Ranked Nodes (`ranked_node_cpt`)

# ==============================================================================
# 1. ElicitedCPT Container
# ==============================================================================

"""
    ElicitedCPT{N}

Immutable structured conditional probability table produced by [`cain_cpt`](@ref),
[`noisy_or_cpt`](@ref), [`noisy_max_cpt`](@ref), or [`ranked_node_cpt`](@ref).

`table` follows the parents-first axis layout `(n(P₁), ..., n(P_K), n(X))`, matching
`BayesianNetworks.bind_cpt`, with every child-state slice summing to `1.0` and all entries
in `[0, 1]`. Implements the `Tables.jl` row interface.
"""
struct ElicitedCPT{N}
    child_name::Symbol
    child_states::Vector{Symbol}
    parent_names::Vector{Symbol}
    parent_states::Vector{Vector{Symbol}}
    table::Array{Float64,N}
    method::Symbol
    metadata::Dict{Symbol,Any}

    function ElicitedCPT(child_name::Symbol,
                         child_states::AbstractVector{Symbol},
                         parent_names::AbstractVector{Symbol},
                         parent_states::AbstractVector{<:AbstractVector{Symbol}},
                         table::Array{Float64,N},
                         method::Symbol,
                         metadata::AbstractDict=Dict{Symbol,Any}()) where {N}
        K = length(parent_names)
        length(parent_states) == K ||
            throw(ArgumentError("parent_names length ($K) must equal parent_states length ($(length(parent_states)))"))
        N == K + 1 ||
            throw(ArgumentError("table rank ($N) must equal number of parents + 1 ($(K + 1))"))
        expected = Tuple(vcat(Int[length(ps) for ps in parent_states],
                              length(child_states)))
        size(table) == expected ||
            throw(ArgumentError("table size $(size(table)) does not match state counts $expected"))
        meta = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(metadata))
        return new{N}(child_name, collect(Symbol, child_states),
                      collect(Symbol, parent_names),
                      Vector{Symbol}[collect(Symbol, ps) for ps in parent_states],
                      copy(table), method, meta)
    end
end

function _validate_prob_vector(v::AbstractVector{<:Real}, label::AbstractString;
                               atol::Float64=1e-6)
    p = Float64[Float64(x) for x in v]
    isempty(p) && throw(ArgumentError("$label must be non-empty"))
    all(x -> isfinite(x) && x >= -atol, p) ||
        throw(ArgumentError("$label entries must be finite and nonnegative, got $p"))
    p = max.(0.0, p)
    s = sum(p)
    abs(s - 1.0) <= atol ||
        throw(ArgumentError("$label must sum to 1 (within $atol), got $s"))
    return p ./ s
end

function _default_ranked_states(n::Int)
    n == 2 && return Symbol[:low, :high]
    n == 3 && return Symbol[:low, :medium, :high]
    n == 5 && return Symbol[:very_low, :low, :medium, :high, :very_high]
    return Symbol[Symbol(:state_, i) for i in 1:n]
end

# ==============================================================================
# 2. Cain (2001) Anchor-and-Interpolation CPT Calculator
# ==============================================================================

function _parse_cain_parents(parent_states, parent_names)
    K = length(parent_states)
    K >= 1 || throw(ArgumentError("at least 1 parent is required"))
    pnames = Vector{Symbol}(undef, K)
    pstates = Vector{Vector{Symbol}}(undef, K)
    for j in 1:K
        item = parent_states[j]
        if item isa Pair
            pnames[j] = Symbol(first(item))
            pstates[j] = Symbol[Symbol(s) for s in last(item)]
        else
            pnames[j] = parent_names === nothing ? Symbol(:parent_, j) :
                        Symbol(parent_names[j])
            pstates[j] = Symbol[Symbol(s) for s in item]
        end
        length(pstates[j]) >= 2 ||
            throw(ArgumentError("parent :$(pnames[j]) must have at least 2 states"))
        allunique(pstates[j]) ||
            throw(ArgumentError("state labels for parent :$(pnames[j]) must be distinct"))
    end
    allunique(pnames) || throw(ArgumentError("parent names must be distinct: $pnames"))
    return pnames, pstates
end

function _parse_single_steps(single_steps, m_j::Int, p_best::Vector{Float64},
                             p_name::Symbol)
    # Build full per-state anchor vectors anchors[s] = P(X | P_j = s, P_{-j} = 1) for s = 1:m_j
    C = length(p_best)
    anchors = Vector{Vector{Float64}}(undef, m_j)
    anchors[1] = copy(p_best)
    if single_steps isa AbstractMatrix
        size(single_steps) == (m_j - 1, C) ||
            throw(ArgumentError("single_step matrix for parent :$p_name must have size ($(m_j - 1), $C), got $(size(single_steps))"))
        for s in 2:m_j
            anchors[s] = _validate_prob_vector(vec(single_steps[s - 1, :]),
                                               "single_step[$p_name, state $s]")
        end
    elseif single_steps isa AbstractVector{<:Real}
        # Single-parent-worst anchor vector supplied; linearly interpolate intermediate states
        length(single_steps) == C ||
            throw(ArgumentError("single_step worst vector for parent :$p_name must have length $C, got $(length(single_steps))"))
        p_w = _validate_prob_vector(single_steps, "single_step_worst[$p_name]")
        for s in 2:m_j
            frac = (s - 1) / (m_j - 1)
            anchors[s] = (1.0 - frac) .* p_best .+ frac .* p_w
        end
    elseif single_steps isa AbstractVector
        length(single_steps) == m_j - 1 ||
            throw(ArgumentError("single_step vector for parent :$p_name must have length $(m_j - 1) (one per non-best state), got $(length(single_steps))"))
        for s in 2:m_j
            v = single_steps[s - 1]
            length(v) == C ||
                throw(ArgumentError("single_step[$p_name, state $s] must have length $C"))
            anchors[s] = _validate_prob_vector(v, "single_step[$p_name, state $s]")
        end
    else
        throw(ArgumentError("unsupported single_step_interpolations entry type $(typeof(single_steps)) for parent :$p_name"))
    end
    return anchors
end

"""
    cain_cpt(parent_states, child_states, anchor_best, anchor_worst,
             single_step_interpolations; parent_names=nothing, child_name=:child) -> ElicitedCPT

Construct a full conditional probability table using Cain's (2001) anchor-and-interpolation
calculator (*Planning Improvements in Natural Resources Management*, CEH Wallingford),
reducing elicitation effort from exponential `∏ m_j` configurations to linear
`2 + ∑ (m_j - 1)` anchor questions.

- `parent_states`: vector of parent state vectors ordered from **best** (index 1) to
  **worst** (index `m_j`), or vector of `:parent_name => [:best, ..., :worst]` pairs.
- `child_states`: vector of child state labels (`length == C >= 2`).
- `anchor_best`: child probability vector `P(X | all parents best)`.
- `anchor_worst`: child probability vector `P(X | all parents worst)`.
- `single_step_interpolations`: length-`K` vector (one entry per parent `j`) giving either:
  - the `m_j - 1` elicited vectors `[P(X | P_j = s, P_{-j} = best)]` for `s = 2:m_j`
    (as a vector of vectors or `(m_j - 1) × C` matrix), or
  - the single-parent-worst vector `P(X | P_j = worst, P_{-j} = best)` (with intermediate
    states linearly interpolated).

The resulting CPT reproduces `anchor_best`, `anchor_worst`, and every elicited single-parent
anchor **exactly**, preserves permutation symmetry across parents, and reduces to exact
additive interpolation whenever single-parent worst shifts sum to `anchor_best - anchor_worst`.
"""
function cain_cpt(parent_states::AbstractVector,
                  child_states::AbstractVector,
                  anchor_best::AbstractVector{<:Real},
                  anchor_worst::AbstractVector{<:Real},
                  single_step_interpolations::AbstractVector;
                  parent_names::Union{Nothing,AbstractVector}=nothing,
                  child_name::Union{Symbol,AbstractString}=:child)
    pnames, pstates = _parse_cain_parents(parent_states, parent_names)
    K = length(pnames)
    cstates = Symbol[Symbol(s) for s in child_states]
    C = length(cstates)
    C >= 2 || throw(ArgumentError("child must have at least 2 states, got $C"))
    allunique(cstates) || throw(ArgumentError("child_states must be distinct: $cstates"))
    length(single_step_interpolations) == K ||
        throw(ArgumentError("single_step_interpolations length ($(length(single_step_interpolations))) must equal number of parents ($K)"))

    p_best = _validate_prob_vector(anchor_best, "anchor_best")
    p_worst = _validate_prob_vector(anchor_worst, "anchor_worst")
    length(p_best) == C || throw(ArgumentError("anchor_best length must equal $C"))
    length(p_worst) == C || throw(ArgumentError("anchor_worst length must equal $C"))

    ms = Int[length(ps) for ps in pstates]
    anchors = Vector{Vector{Vector{Float64}}}(undef, K)
    for j in 1:K
        anchors[j] = _parse_single_steps(single_step_interpolations[j], ms[j], p_best,
                                         pnames[j])
    end

    # Single-parent worst drops d[j, c] = p_best[c] - anchors[j][m_j][c]
    d_worst = Matrix{Float64}(undef, K, C)
    for j in 1:K, c in 1:C
        d_worst[j, c] = p_best[c] - anchors[j][ms[j]][c]
    end

    dims = Tuple(vcat(ms, C))
    table = Array{Float64}(undef, dims)
    p_indices = CartesianIndices(Tuple(ms))
    for idx in p_indices
        s = Tuple(idx)
        active = Int[j for j in 1:K if s[j] > 1]
        if isempty(active)
            prob = p_best
        elseif length(active) == 1
            j = active[1]
            prob = anchors[j][s[j]]
        elseif all(j -> s[j] == ms[j], 1:K)
            prob = p_worst
        else
            prob = Vector{Float64}(undef, C)
            for c in 1:C
                acc = 0.0
                for k in active
                    y_k_anchor = anchors[k][s[k]][c]
                    sum_other_d = 0.0
                    sum_other_delta = 0.0
                    for j in 1:K
                        j == k && continue
                        sum_other_d += d_worst[j, c]
                        sum_other_delta += p_best[c] - anchors[j][s[j]][c]
                    end
                    yk = if abs(sum_other_d) > 1e-14
                        ratio = sum_other_delta / sum_other_d
                        y_k_anchor - (y_k_anchor - p_worst[c]) * ratio
                    else
                        y_k_anchor
                    end
                    acc += yk
                end
                prob[c] = clamp(acc / length(active), 0.0, 1.0)
            end
            s_prob = sum(prob)
            if s_prob > 0.0
                prob ./= s_prob
            else
                prob .= 1.0 / C
            end
        end
        for c in 1:C
            table[idx, c] = prob[c]
        end
    end

    n_full = prod(ms)
    n_elicited = 2 + sum(ms .- 1)
    meta = Dict{Symbol,Any}(:n_full_rows => n_full,
                            :n_elicited_rows => n_elicited,
                            :elicitation_reduction => 1.0 - n_elicited / n_full,
                            :anchor_best => p_best,
                            :anchor_worst => p_worst)
    return ElicitedCPT(Symbol(child_name), cstates, pnames, pstates, table, :cain, meta)
end

# ==============================================================================
# 3. Noisy-OR & Noisy-MAX Causal-Independence CPTs (Henrion 1989; Diez 1993)
# ==============================================================================

"""
    noisy_or_cpt(inhibitor_probs; leak=0.0, parent_names=nothing, child_name=:effect,
                 parent_states=nothing, child_states=[:absent, :present]) -> ElicitedCPT

Construct an exact Henrion (1989) leaky Noisy-OR conditional probability table from parent
inhibitor probabilities `q_i = P(X = absent | P_i = present, P_{-i} = absent) ∈ [0, 1]`
and background leak probability `leak = P(X = present | all P_i = absent) ∈ [0, 1]`:

```math
P(X = \\mathrm{absent} \\mid x_1, \\dots, x_K)
= (1 - \\mathrm{leak}) \\prod_{i : x_i = \\mathrm{present}} q_i, \\qquad
P(X = \\mathrm{present} \\mid x) = 1 - P(X = \\mathrm{absent} \\mid x).
```

State index `1` denotes the absent/off state (`:absent`), and state index `2` denotes the
present/on state (`:present`). Because active causes act independently, the probability of
absence factors as a product over active parents regardless of parent ordering.
"""
function noisy_or_cpt(inhibitor_probs::AbstractVector{<:Real};
                      leak::Real=0.0,
                      parent_names::Union{Nothing,AbstractVector}=nothing,
                      child_name::Union{Symbol,AbstractString}=:effect,
                      parent_states::Union{Nothing,AbstractVector}=nothing,
                      child_states::AbstractVector=[:absent, :present])
    q = Float64[Float64(x) for x in inhibitor_probs]
    K = length(q)
    K >= 1 || throw(ArgumentError("inhibitor_probs must contain at least 1 parent"))
    all(x -> isfinite(x) && 0.0 <= x <= 1.0, q) ||
        throw(ArgumentError("inhibitor_probs must lie in [0, 1], got $q"))
    lk = Float64(leak)
    (isfinite(lk) && 0.0 <= lk <= 1.0) ||
        throw(ArgumentError("leak must lie in [0, 1], got $leak"))
    cstates = Symbol[Symbol(s) for s in child_states]
    length(cstates) == 2 ||
        throw(ArgumentError("Noisy-OR requires exactly 2 child_states, got $(length(cstates))"))
    allunique(cstates) || throw(ArgumentError("child_states must be distinct"))

    pnames = parent_names === nothing ? Symbol[Symbol(:cause_, j) for j in 1:K] :
             Symbol[Symbol(x) for x in parent_names]
    length(pnames) == K ||
        throw(ArgumentError("parent_names length ($(length(pnames))) must equal $K"))
    allunique(pnames) || throw(ArgumentError("parent_names must be distinct"))

    pstates = if parent_states === nothing
        Vector{Symbol}[Symbol[:absent, :present] for _ in 1:K]
    else
        length(parent_states) == K ||
            throw(ArgumentError("parent_states length ($(length(parent_states))) must equal $K"))
        out = Vector{Vector{Symbol}}(undef, K)
        for j in 1:K
            ps = Symbol[Symbol(s) for s in parent_states[j]]
            length(ps) == 2 ||
                throw(ArgumentError("Noisy-OR parent :$(pnames[j]) must have 2 states, got $(length(ps))"))
            allunique(ps) ||
                throw(ArgumentError("parent_states for :$(pnames[j]) must be distinct"))
            out[j] = ps
        end
        out
    end

    dims = ntuple(_ -> 2, K + 1)
    table = Array{Float64}(undef, dims)
    leak_inhib = 1.0 - lk
    for idx in CartesianIndices(ntuple(_ -> 2, K))
        s = Tuple(idx)
        p_absent = leak_inhib
        for j in 1:K
            if s[j] == 2
                p_absent *= q[j]
            end
        end
        table[idx, 1] = p_absent
        table[idx, 2] = 1.0 - p_absent
    end

    meta = Dict{Symbol,Any}(:inhibitor_probs => q, :leak => lk)
    return ElicitedCPT(Symbol(child_name), cstates, pnames, pstates, table, :noisy_or, meta)
end

"""
    noisy_max_cpt(parent_cpts; leak_dist=nothing, parent_names=nothing,
                  child_name=:effect, parent_states=nothing, child_states=nothing) -> ElicitedCPT

Construct an exact Díez (1993) Noisy-MAX conditional probability table for a graded child
variable with `C >= 2` ordered levels (index `1` = lowest/absent, index `C` = highest) and
`K >= 1` independent causal parents.

- `parent_cpts`: length-`K` vector of `m_j × C` row-stochastic matrices where row `s` gives
  the independent causal distribution `P_j(Z_j = c | P_j = s)`.
- `leak_dist`: length-`C` background leak distribution `P_0(L = c)` (defaults to no leak,
  `[1.0, 0.0, ..., 0.0]`).

Under `X = max(L, Z₁, ..., Z_K)`, cumulative distributions multiply pointwise:

```math
F(c \\mid s_1, \\dots, s_K) = F_0(c) \\prod_{j=1}^{K} F_{j, s_j}(c), \\qquad
P(X = c \\mid s) = F(c \\mid s) - F(c - 1 \\mid s).
```

Reduces identically to [`noisy_or_cpt`](@ref) when `C = 2` and `m_j = 2`.
"""
function noisy_max_cpt(parent_cpts::AbstractVector{<:AbstractMatrix{<:Real}};
                       leak_dist::Union{Nothing,AbstractVector{<:Real}}=nothing,
                       parent_names::Union{Nothing,AbstractVector}=nothing,
                       child_name::Union{Symbol,AbstractString}=:effect,
                       parent_states::Union{Nothing,AbstractVector}=nothing,
                       child_states::Union{Nothing,AbstractVector}=nothing)
    K = length(parent_cpts)
    K >= 1 || throw(ArgumentError("parent_cpts must contain at least 1 parent matrix"))
    C = size(parent_cpts[1], 2)
    C >= 2 || throw(ArgumentError("child must have at least 2 states, got $C"))

    pnames = parent_names === nothing ? Symbol[Symbol(:cause_, j) for j in 1:K] :
             Symbol[Symbol(x) for x in parent_names]
    length(pnames) == K ||
        throw(ArgumentError("parent_names length ($(length(pnames))) must equal $K"))
    allunique(pnames) || throw(ArgumentError("parent_names must be distinct"))

    cstates = child_states === nothing ? _default_ranked_states(C) :
              Symbol[Symbol(s) for s in child_states]
    length(cstates) == C ||
        throw(ArgumentError("child_states length ($(length(cstates))) must equal $C"))
    allunique(cstates) || throw(ArgumentError("child_states must be distinct"))

    ms = Vector{Int}(undef, K)
    parent_cdfs = Vector{Matrix{Float64}}(undef, K)
    for j in 1:K
        M = parent_cpts[j]
        size(M, 2) == C ||
            throw(ArgumentError("parent_cpts[$j] has $(size(M, 2)) columns, expected $C"))
        mj = size(M, 1)
        mj >= 2 ||
            throw(ArgumentError("parent_cpts[$j] must have at least 2 states (rows), got $mj"))
        ms[j] = mj
        F_j = Matrix{Float64}(undef, mj, C)
        for s in 1:mj
            row = _validate_prob_vector(vec(M[s, :]), "parent_cpts[$j] row $s")
            cum = 0.0
            for c in 1:C
                cum += row[c]
                F_j[s, c] = min(1.0, cum)
            end
            F_j[s, C] = 1.0
        end
        parent_cdfs[j] = F_j
    end

    pstates = if parent_states === nothing
        Vector{Symbol}[_default_ranked_states(ms[j]) for j in 1:K]
    else
        length(parent_states) == K ||
            throw(ArgumentError("parent_states length ($(length(parent_states))) must equal $K"))
        out = Vector{Vector{Symbol}}(undef, K)
        for j in 1:K
            ps = Symbol[Symbol(s) for s in parent_states[j]]
            length(ps) == ms[j] ||
                throw(ArgumentError("parent_states[$j] length ($(length(ps))) must equal $(ms[j])"))
            allunique(ps) || throw(ArgumentError("parent_states[$j] must be distinct"))
            out[j] = ps
        end
        out
    end

    leak_p = if leak_dist === nothing
        v = zeros(Float64, C)
        v[1] = 1.0
        v
    else
        length(leak_dist) == C ||
            throw(ArgumentError("leak_dist length ($(length(leak_dist))) must equal $C"))
        _validate_prob_vector(leak_dist, "leak_dist")
    end
    F_leak = clamp.(cumsum(leak_p), 0.0, 1.0)
    F_leak[C] = 1.0

    dims = Tuple(vcat(ms, C))
    table = Array{Float64}(undef, dims)
    F_buf = Vector{Float64}(undef, C)
    for idx in CartesianIndices(Tuple(ms))
        s = Tuple(idx)
        for c in 1:C
            fc = F_leak[c]
            for j in 1:K
                fc *= parent_cdfs[j][s[j], c]
            end
            F_buf[c] = fc
        end
        F_buf[C] = 1.0
        table[idx, 1] = clamp(F_buf[1], 0.0, 1.0)
        for c in 2:C
            table[idx, c] = max(0.0, F_buf[c] - F_buf[c - 1])
        end
        row_sum = sum(table[idx, c] for c in 1:C)
        if row_sum > 0.0
            for c in 1:C
                table[idx, c] /= row_sum
            end
        end
    end

    meta = Dict{Symbol,Any}(:leak_dist => leak_p, :n_parents => K, :n_child_states => C)
    return ElicitedCPT(Symbol(child_name), cstates, pnames, pstates, table, :noisy_max,
                       meta)
end

# ==============================================================================
# 4. Fenton, Neil & Caballero (2007) Truncated-Normal Ranked Nodes
# ==============================================================================

const _VALID_RANKED_FUNCTIONS = (:wmean, :wmin, :wmax, :mixminmax)

function _ranked_mean(x::Vector{Float64}, w::Vector{Float64}, function_type::Symbol,
                      w_min::Float64, w_max::Float64)
    K = length(x)
    if function_type === :wmean
        return dot(w, x) / sum(w)
    elseif function_type === :wmin
        s_all = sum(x)
        best = Inf
        for i in 1:K
            val = (w[i] * x[i] + (s_all - x[i])) / (w[i] + (K - 1))
            val < best && (best = val)
        end
        return best
    elseif function_type === :wmax
        s_all = sum(x)
        best = -Inf
        for i in 1:K
            val = (w[i] * x[i] + (s_all - x[i])) / (w[i] + (K - 1))
            val > best && (best = val)
        end
        return best
    else
        # :mixminmax
        return (w_min * minimum(x) + w_max * maximum(x)) / (w_min + w_max)
    end
end

"""
    ranked_node_cpt(parent_weights, parent_n_states, child_n_states;
                    function_type=:wmean, variance=0.05, w_min=1.0, w_max=1.0,
                    parent_names=nothing, child_name=:child,
                    parent_states=nothing, child_states=nothing) -> ElicitedCPT

Construct a Fenton, Neil & Caballero (2007, *IEEE TKDE* 19(10):1420–1432) ranked-node
conditional probability table on `[0, 1]` using a truncated Normal distribution
`TNormal(μ(x), variance; 0, 1)`.

- Each parent `j` with `m_j` ordered states maps state `s ∈ 1:m_j` to bin midpoint
  `x_{j,s} = (s - 0.5) / m_j ∈ (0, 1)`.
- `function_type` specifies the central tendency `μ(x)` on `[0, 1]`:
  - `:wmean`: weighted arithmetic mean `∑ w_j x_j / ∑ w_j`.
  - `:wmin`: weighted minimum `min_i (w_i x_i + ∑_{j≠i} x_j) / (w_i + K - 1)`.
  - `:wmax`: weighted maximum `max_i (w_i x_i + ∑_{j≠i} x_j) / (w_i + K - 1)`.
  - `:mixminmax`: `(w_min · min(x) + w_max · max(x)) / (w_min + w_max)`.
- Child state `c ∈ 1:C` receives the exact probability mass of `TNormal(μ, variance; 0, 1)`
  over `[(c - 1)/C, c/C]`.
"""
function ranked_node_cpt(parent_weights::AbstractVector{<:Real},
                         parent_n_states::AbstractVector{<:Integer},
                         child_n_states::Integer;
                         function_type::Symbol=:wmean,
                         variance::Real=0.05,
                         w_min::Real=1.0,
                         w_max::Real=1.0,
                         parent_names::Union{Nothing,AbstractVector}=nothing,
                         child_name::Union{Symbol,AbstractString}=:child,
                         parent_states::Union{Nothing,AbstractVector}=nothing,
                         child_states::Union{Nothing,AbstractVector}=nothing)
    function_type in _VALID_RANKED_FUNCTIONS ||
        throw(ArgumentError("function_type must be one of $_VALID_RANKED_FUNCTIONS, got :$function_type"))
    w = Float64[Float64(x) for x in parent_weights]
    ms = Int[Int(m) for m in parent_n_states]
    C = Int(child_n_states)
    K = length(w)
    K >= 1 || throw(ArgumentError("at least 1 parent is required"))
    length(ms) == K ||
        throw(ArgumentError("parent_weights length ($K) must equal parent_n_states length ($(length(ms)))"))
    all(x -> isfinite(x) && x > 0.0, w) ||
        throw(ArgumentError("parent_weights must be finite and strictly positive, got $w"))
    all(>=(2), ms) ||
        throw(ArgumentError("every parent must have at least 2 ranked states, got $ms"))
    C >= 2 || throw(ArgumentError("child_n_states must be >= 2, got $C"))
    vf = Float64(variance)
    (isfinite(vf) && vf > 0.0) ||
        throw(ArgumentError("variance must be finite and strictly positive, got $variance"))
    wmin = Float64(w_min)
    wmax = Float64(w_max)
    (isfinite(wmin) && isfinite(wmax) && wmin >= 0.0 && wmax >= 0.0 && (wmin + wmax) > 0.0) ||
        throw(ArgumentError("w_min and w_max must be finite, nonnegative, and not both zero"))

    pnames = parent_names === nothing ? Symbol[Symbol(:parent_, j) for j in 1:K] :
             Symbol[Symbol(x) for x in parent_names]
    length(pnames) == K ||
        throw(ArgumentError("parent_names length ($(length(pnames))) must equal $K"))
    allunique(pnames) || throw(ArgumentError("parent_names must be distinct"))

    cstates = child_states === nothing ? _default_ranked_states(C) :
              Symbol[Symbol(s) for s in child_states]
    length(cstates) == C ||
        throw(ArgumentError("child_states length ($(length(cstates))) must equal $C"))
    allunique(cstates) || throw(ArgumentError("child_states must be distinct"))

    pstates = if parent_states === nothing
        Vector{Symbol}[_default_ranked_states(ms[j]) for j in 1:K]
    else
        length(parent_states) == K ||
            throw(ArgumentError("parent_states length ($(length(parent_states))) must equal $K"))
        out = Vector{Vector{Symbol}}(undef, K)
        for j in 1:K
            ps = Symbol[Symbol(s) for s in parent_states[j]]
            length(ps) == ms[j] ||
                throw(ArgumentError("parent_states[$j] length ($(length(ps))) must equal $(ms[j])"))
            allunique(ps) || throw(ArgumentError("parent_states[$j] must be distinct"))
            out[j] = ps
        end
        out
    end

    sigma = sqrt(vf)
    edges = Float64[c / C for c in 0:C]
    dims = Tuple(vcat(ms, C))
    table = Array{Float64}(undef, dims)
    x_buf = Vector{Float64}(undef, K)

    for idx in CartesianIndices(Tuple(ms))
        s = Tuple(idx)
        for j in 1:K
            x_buf[j] = (s[j] - 0.5) / ms[j]
        end
        mu = clamp(_ranked_mean(x_buf, w, function_type, wmin, wmax), 0.0, 1.0)
        d_trunc = Distributions.truncated(Normal(mu, sigma), 0.0, 1.0)
        row_sum = 0.0
        for c in 1:C
            p_c = max(0.0,
                      Float64(Distributions.cdf(d_trunc, edges[c + 1]) -
                              Distributions.cdf(d_trunc, edges[c])))
            table[idx, c] = p_c
            row_sum += p_c
        end
        if row_sum > 0.0
            for c in 1:C
                table[idx, c] /= row_sum
            end
        end
    end

    meta = Dict{Symbol,Any}(:function_type => function_type,
                            :variance => vf,
                            :parent_weights => w,
                            :w_min => wmin,
                            :w_max => wmax)
    return ElicitedCPT(Symbol(child_name), cstates, pnames, pstates, table, :ranked_node,
                       meta)
end
