# Multi-Criteria Decision Analysis (MCDA) weight elicitation:
# - Saaty (1980) Analytic Hierarchy Process (AHP): principal Perron-Frobenius eigenvector,
#   row geometric mean, CI/CR consistency diagnostics, AIJ & AIP group aggregation.
# - von Winterfeldt & Edwards (1986) Swing weighting with rank-order consistency checks.
# - Edwards (1977) / Edwards & Barron (1994) SMART, SMARTS & SMARTER (ROC centroid weights).
# - Auditable ElicitationProtocolCard metadata record.

# ==============================================================================
# 1. Saaty AHP Random Index Tables & Single-Expert AHP
# ==============================================================================

"""
    SAATY_RI

Standard Saaty (1980) Random Index table for pairwise comparison matrices of dimension
`n = 1:15`: `(0.0, 0.0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48, 1.56, 1.57, 1.59)`.
"""
const SAATY_RI = (0.0, 0.0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48,
                  1.56, 1.57, 1.59)

"""
    ALONSO_LAMATA_RI

High-precision simulated Random Index table of Alonso & Lamata (2006) for `n = 1:15`
(used as the default reference in R `ahpsurvey`): `(0.0, 0.0, 0.5247, 0.8816, 1.1086, ...)`.
"""
const ALONSO_LAMATA_RI = (0.0, 0.0, 0.5247, 0.8816, 1.1086, 1.2479, 1.3417, 1.4057, 1.4499,
                          1.4854, 1.5140, 1.5365, 1.5551, 1.5713, 1.5838)

function _lookup_ri(n::Int, ri::Union{Symbol,Real})
    n <= 2 && return 0.0
    if ri isa Real
        rf = Float64(ri)
        (isfinite(rf) && rf > 0.0) ||
            throw(ArgumentError("custom ri must be finite and > 0 for n >= 3, got $ri"))
        return rf
    elseif ri === :saaty
        return n <= length(SAATY_RI) ? SAATY_RI[n] : (1.7699 * n - 4.3513) / (n - 1)
    elseif ri === :alonso_lamata
        return n <= length(ALONSO_LAMATA_RI) ? ALONSO_LAMATA_RI[n] :
               (1.7699 * n - 4.3513) / (n - 1)
    else
        throw(ArgumentError("ri must be :saaty, :alonso_lamata, or a positive real number, got $ri"))
    end
end

"""
    AHPResult

Immutable output of [`ahp_weights`](@ref) for a single pairwise comparison matrix `A`.

Fields:
- `criteria::Vector{Symbol}`: criterion identifiers.
- `weights::Vector{Float64}`: normalised priority weights summing to `1.0`.
- `method::Symbol`: `:eigenvector` or `:geometric`.
- `lambda_max::Float64`: principal Perron–Frobenius eigenvalue `λ_max >= n`.
- `ci::Float64`: Consistency Index `(λ_max - n) / (n - 1)` (`0.0` for `n <= 2`).
- `ri::Float64`: Random Index used for normalisation.
- `cr::Float64`: Consistency Ratio `CI / RI` (`0.0` for `n <= 2`).
- `is_consistent::Bool`: `cr <= max_cr` (default Saaty threshold `0.10`).
- `max_cr::Float64`: consistency threshold checked.
- `matrix::Matrix{Float64}`: validated copy of the pairwise comparison matrix.
"""
struct AHPResult
    criteria::Vector{Symbol}
    weights::Vector{Float64}
    method::Symbol
    lambda_max::Float64
    ci::Float64
    ri::Float64
    cr::Float64
    is_consistent::Bool
    max_cr::Float64
    matrix::Matrix{Float64}
end

"""
    AHPGroupResult

Immutable output of [`ahp_group_weights`](@ref) combining multiple experts' AHP matrices
via AIJ (Aggregation of Individual Judgments) or AIP (Aggregation of Individual Priorities).
"""
struct AHPGroupResult
    criteria::Vector{Symbol}
    weights::Vector{Float64}
    aggregation::Symbol
    method::Symbol
    expert_weights::Vector{Float64}
    individual_results::Vector{AHPResult}
    aggregated_matrix::Union{Nothing,Matrix{Float64}}
    lambda_max::Union{Nothing,Float64}
    ci::Union{Nothing,Float64}
    cr::Float64
    is_consistent::Bool
end

function _validate_ahp_matrix(A::AbstractMatrix{<:Real}, reciprocal_atol::Float64)
    n, m = size(A)
    (n == m && n >= 1) ||
        throw(ArgumentError("AHP comparison matrix must be non-empty square, got size ($n, $m)"))
    M = Matrix{Float64}(A)
    for j in 1:n, i in 1:n
        v = M[i, j]
        (isfinite(v) && v > 0.0) ||
            throw(AHPConsistencyError(Inf, 0.10,
                                      "AHP matrix entry ($i, $j) = $v must be finite and strictly positive"))
    end
    for i in 1:n
        abs(M[i, i] - 1.0) <= reciprocal_atol ||
            throw(AHPConsistencyError(Inf, 0.10,
                                      "AHP diagonal entry ($i, $i) = $(M[i, i]) must equal 1.0"))
        for j in (i + 1):n
            prod_ij = M[i, j] * M[j, i]
            abs(prod_ij - 1.0) <= reciprocal_atol ||
                throw(AHPConsistencyError(Inf, 0.10,
                                          "AHP reciprocity violated at ($i, $j): A[$i,$j]*A[$j,$i] = $prod_ij != 1"))
        end
    end
    return M
end

function _perron_frobenius(M::Matrix{Float64})
    n = size(M, 1)
    n == 1 && return 1.0, Float64[1.0]
    F = eigen(M)
    idx = argmax(real.(F.values))
    lambda_max = max(Float64(n), real(F.values[idx]))
    v = real.(F.vectors[:, idx])
    # Perron-Frobenius eigenvector has uniform sign; orient strictly positive
    if sum(v) < 0.0
        v .= -v
    end
    v .= abs.(v)
    return lambda_max, v ./ sum(v)
end

function _geometric_mean_weights(M::Matrix{Float64})
    n = size(M, 1)
    g = Float64[exp(sum(log(M[i, j]) for j in 1:n) / n) for i in 1:n]
    return g ./ sum(g)
end

"""
    ahp_weights(A; method=:eigenvector, criteria=nothing, ri=:saaty,
                max_cr=0.10, strict=false, reciprocal_atol=1e-6) -> AHPResult

Compute Saaty's (1980) Analytic Hierarchy Process priority weights and consistency
diagnostics for a positive reciprocal pairwise comparison matrix `A` (`A[i, j] = 1 / A[j, i]`,
`A[i, i] = 1`).

- `method = :eigenvector` (default): normalised principal Perron–Frobenius eigenvector.
- `method = :geometric`: normalised row geometric mean (exact log-least-squares solution;
  agrees identically with `:eigenvector` whenever `A` is consistent, i.e., `A[i,j]*A[j,k] == A[i,k]`).
- `ri`: Random Index convention, `:saaty` (default, [`SAATY_RI`](@ref)), `:alonso_lamata`
  ([`ALONSO_LAMATA_RI`](@ref)), or an explicit positive scalar.
- `strict`: when `true`, throws [`AHPConsistencyError`](@ref) if `cr > max_cr`.
"""
function ahp_weights(A::AbstractMatrix{<:Real};
                     method::Symbol=:eigenvector,
                     criteria::Union{Nothing,AbstractVector}=nothing,
                     ri::Union{Symbol,Real}=:saaty,
                     max_cr::Real=0.10,
                     strict::Bool=false,
                     reciprocal_atol::Real=1e-6)
    method in (:eigenvector, :geometric) ||
        throw(ArgumentError("method must be :eigenvector or :geometric, got :$method"))
    mcr = Float64(max_cr)
    (isfinite(mcr) && mcr >= 0.0) ||
        throw(ArgumentError("max_cr must be finite and nonnegative, got $max_cr"))
    ratol = Float64(reciprocal_atol)
    (isfinite(ratol) && ratol >= 0.0) ||
        throw(ArgumentError("reciprocal_atol must be finite and nonnegative"))

    M = _validate_ahp_matrix(A, ratol)
    n = size(M, 1)
    crit = criteria === nothing ? Symbol[Symbol(:c, i) for i in 1:n] :
           Symbol[Symbol(x) for x in criteria]
    length(crit) == n ||
        throw(ArgumentError("criteria length ($(length(crit))) must equal matrix dimension $n"))
    allunique(crit) || throw(ArgumentError("criteria labels must be distinct: $crit"))

    lambda_max, w_eig = _perron_frobenius(M)
    w = method === :eigenvector ? w_eig : _geometric_mean_weights(M)
    ci = n <= 2 ? 0.0 : max(0.0, (lambda_max - n) / (n - 1))
    ri_val = _lookup_ri(n, ri)
    cr = n <= 2 ? 0.0 : ci / ri_val
    ok = cr <= mcr
    if strict && !ok
        throw(AHPConsistencyError(cr, mcr,
                                  "AHP consistency ratio $(round(cr; digits=4)) exceeds threshold $mcr"))
    end
    return AHPResult(crit, w, method, lambda_max, ci, ri_val, cr, ok, mcr, M)
end

"""
    ahp_group_weights(matrices; aggregation=:aij, method=:eigenvector,
                      expert_weights=nothing, criteria=nothing, ri=:saaty,
                      max_cr=0.10, strict=false, reciprocal_atol=1e-6) -> AHPGroupResult

Aggregate pairwise comparison matrices from a panel of `E` experts in AHP:

- `aggregation = :aij` (default, Aggregation of Individual Judgments; Aczél & Saaty 1983):
  forms the entrywise weighted geometric mean matrix `A_AIJ[i, j] = ∏_e A_e[i, j]^{v_e}`
  (which preserves exact positive reciprocity) and extracts weights and group CR via
  [`ahp_weights`](@ref).
- `aggregation = :aip` (Aggregation of Individual Priorities; Forman & Peniwati 1998):
  extracts each expert's priority vector `w^(e)` via [`ahp_weights`](@ref) and aggregates
  via normalised weighted geometric mean `w_i ∝ ∏_e (w_i^(e))^{v_e}`.
"""
function ahp_group_weights(matrices::AbstractVector{<:AbstractMatrix{<:Real}};
                           aggregation::Symbol=:aij,
                           method::Symbol=:eigenvector,
                           expert_weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                           criteria::Union{Nothing,AbstractVector}=nothing,
                           ri::Union{Symbol,Real}=:saaty,
                           max_cr::Real=0.10,
                           strict::Bool=false,
                           reciprocal_atol::Real=1e-6)
    E = length(matrices)
    E >= 1 || throw(ArgumentError("matrices must contain at least 1 AHP matrix"))
    aggregation in (:aij, :aip) ||
        throw(ArgumentError("aggregation must be :aij or :aip, got :$aggregation"))
    ew = _normalize_pool_weights(E, expert_weights)

    indiv = AHPResult[ahp_weights(M; method, criteria, ri, max_cr, strict=false,
                                  reciprocal_atol) for M in matrices]
    n = length(indiv[1].criteria)
    crit = indiv[1].criteria
    for r in indiv
        length(r.criteria) == n ||
            throw(ArgumentError("all expert AHP matrices must have identical dimension $n"))
    end

    if aggregation === :aij
        A_agg = Matrix{Float64}(undef, n, n)
        for j in 1:n, i in 1:n
            acc = 0.0
            for e in 1:E
                ew[e] > 0.0 && (acc += ew[e] * log(indiv[e].matrix[i, j]))
            end
            A_agg[i, j] = exp(acc)
        end
        group_res = ahp_weights(A_agg; method, criteria=crit, ri, max_cr, strict,
                                reciprocal_atol)
        return AHPGroupResult(crit, group_res.weights, :aij, method, ew, indiv, A_agg,
                              group_res.lambda_max, group_res.ci, group_res.cr,
                              group_res.is_consistent)
    else
        # :aip - geometric mean of individual priority vectors
        w_raw = Vector{Float64}(undef, n)
        for i in 1:n
            acc = 0.0
            for e in 1:E
                ew[e] > 0.0 && (acc += ew[e] * log(indiv[e].weights[i]))
            end
            w_raw[i] = exp(acc)
        end
        w = w_raw ./ sum(w_raw)
        max_indiv_cr = maximum(r.cr for r in indiv)
        ok = max_indiv_cr <= Float64(max_cr)
        if strict && !ok
            throw(AHPConsistencyError(max_indiv_cr, Float64(max_cr),
                                      "maximum individual AHP CR $(round(max_indiv_cr; digits=4)) exceeds threshold $max_cr"))
        end
        return AHPGroupResult(crit, w, :aip, method, ew, indiv, nothing, nothing, nothing,
                              max_indiv_cr, ok)
    end
end

# ==============================================================================
# 2. Swing Weighting & SMART / SMARTS / SMARTER (ROC Weights)
# ==============================================================================

"""
    MCDAWeightResult

Immutable result of [`swing_weights`](@ref) or [`smart_weights`](@ref), recording criterion
labels, normalised weights summing to `1.0`, elicitation method (`:swing`, `:smart`,
`:smarts`, `:smarter`), raw inputs, implied criterion ranks (`1` = highest weight), and
optional rank-order consistency check. Implements `Tables.jl`.
"""
struct MCDAWeightResult
    criteria::Vector{Symbol}
    weights::Vector{Float64}
    method::Symbol
    raw_inputs::Vector{Float64}
    ranks::Vector{Float64}
    rank_consistent::Bool
end

function _compute_ranks_desc(vals::Vector{Float64})
    # Assign average rank for ties (1 = largest value)
    n = length(vals)
    perm = sortperm(vals; rev=true)
    ranks = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && isapprox(vals[perm[j + 1]], vals[perm[i]]; atol=1e-12)
            j += 1
        end
        avg_r = 0.5 * (i + j)
        for k in i:j
            ranks[perm[k]] = avg_r
        end
        i = j + 1
    end
    return ranks
end

function _parse_criteria_values(inputs, criteria)
    if inputs isa NamedTuple
        crit = Symbol[Symbol(k) for k in keys(inputs)]
        vals = Float64[Float64(v) for v in values(inputs)]
        return crit, vals
    elseif inputs isa AbstractVector{<:Pair}
        crit = Symbol[Symbol(first(p)) for p in inputs]
        vals = Float64[Float64(last(p)) for p in inputs]
        return crit, vals
    elseif inputs isa AbstractVector{<:Real}
        vals = Float64[Float64(x) for x in inputs]
        crit = criteria === nothing ? Symbol[Symbol(:c, i) for i in eachindex(vals)] :
               Symbol[Symbol(x) for x in criteria]
        length(crit) == length(vals) ||
            throw(ArgumentError("criteria length ($(length(crit))) must equal input length ($(length(vals)))"))
        return crit, vals
    else
        throw(ArgumentError("expected a real vector, vector of `criterion => value` pairs, or NamedTuple, got $(typeof(inputs))"))
    end
end

"""
    swing_weights(scores; criteria=nothing, expected_order=nothing) -> MCDAWeightResult

Compute normalised swing weights (von Winterfeldt & Edwards 1986) from expert swing scores
`s_i >= 0` (typically `100` for the most important worst-to-best swing, and `0 <= s_i <= 100`
for all other criteria):

```math
w_i = \\frac{s_i}{\\sum_{j=1}^{K} s_j}.
```

Accepts a numeric vector (with optional `criteria`), a vector of `:criterion => score`
pairs, or a `NamedTuple`. When `expected_order` (a vector of criterion symbols from most
to least important) is provided, `rank_consistent` checks whether the elicited swing scores
are monotonically non-increasing along `expected_order`.
"""
function swing_weights(scores;
                       criteria::Union{Nothing,AbstractVector}=nothing,
                       expected_order::Union{Nothing,AbstractVector}=nothing)
    crit, vals = _parse_criteria_values(scores, criteria)
    isempty(vals) && throw(ArgumentError("scores must be non-empty"))
    allunique(crit) || throw(ArgumentError("criteria labels must be distinct: $crit"))
    all(x -> isfinite(x) && x >= 0.0, vals) ||
        throw(ArgumentError("swing scores must be finite and nonnegative, got $vals"))
    total = sum(vals)
    total > 0.0 || throw(ArgumentError("swing scores must have a strictly positive sum"))
    w = vals ./ total
    ranks = _compute_ranks_desc(vals)

    consistent = true
    if expected_order !== nothing
        ord = Symbol[Symbol(x) for x in expected_order]
        length(ord) == length(crit) && Set(ord) == Set(crit) ||
            throw(ArgumentError("expected_order must be a permutation of criteria $crit"))
        idx_map = Dict{Symbol,Int}(c => i for (i, c) in enumerate(crit))
        for k in 1:(length(ord) - 1)
            if vals[idx_map[ord[k]]] < vals[idx_map[ord[k + 1]]] - 1e-12
                consistent = false
                break
            end
        end
    end
    return MCDAWeightResult(crit, w, :swing, vals, ranks, consistent)
end

function _roc_weights_from_ranks(ranks_in::Vector{Float64})
    K = length(ranks_in)
    # Precompute pure ROC values w_(k) = (1/K) * ∑_{j=k}^K (1/j)
    roc = Vector{Float64}(undef, K)
    for k in 1:K
        roc[k] = sum(1.0 / j for j in k:K) / K
    end
    # Sort ascending by rank (rank 1 = most important), averaging tied positions
    perm = sortperm(ranks_in)
    w = Vector{Float64}(undef, K)
    i = 1
    while i <= K
        j = i
        while j < K && isapprox(ranks_in[perm[j + 1]], ranks_in[perm[i]]; atol=1e-12)
            j += 1
        end
        avg_w = mean(roc[i:j])
        for m in i:j
            w[perm[m]] = avg_w
        end
        i = j + 1
    end
    return w
end

"""
    smart_weights(inputs; method=:smart, criteria=nothing) -> MCDAWeightResult
    smart_weights(K::Integer; method=:smarter, criteria=nothing) -> MCDAWeightResult

Compute multi-criteria attribute weights via SMART, SMARTS, or SMARTER
(Edwards 1977; Edwards & Barron 1994, *OBHDP* 60:306–325):

- `method = :smart` or `:smarts`: normalises positive importance or swing points
  `w_i = p_i / ∑_j p_j`.
- `method = :smarter`: computes exact **Rank Order Centroid (ROC)** weights from criterion
  importance ranks (`1` = most important, ties averaged symmetrically across tied positions):
  ```math
  w_{(k)} = \\frac{1}{K} \\sum_{j=k}^{K} \\frac{1}{j}, \\qquad k = 1, \\dots, K.
  ```
  Calling `smart_weights(K; method=:smarter)` returns the canonical `K`-criterion ROC
  weights for ranks `1:K`.
"""
function smart_weights(inputs;
                       method::Symbol=:smart,
                       criteria::Union{Nothing,AbstractVector}=nothing)
    method in (:smart, :smarts, :smarter) ||
        throw(ArgumentError("method must be :smart, :smarts, or :smarter, got :$method"))
    crit, vals = _parse_criteria_values(inputs, criteria)
    K = length(vals)
    K >= 1 || throw(ArgumentError("inputs must be non-empty"))
    allunique(crit) || throw(ArgumentError("criteria labels must be distinct: $crit"))

    if method === :smarter
        all(x -> isfinite(x) && x > 0.0, vals) ||
            throw(ArgumentError("SMARTER ranks must be finite and strictly positive, got $vals"))
        w = _roc_weights_from_ranks(vals)
        ranks = _compute_ranks_desc(w)
        return MCDAWeightResult(crit, w, :smarter, vals, ranks, true)
    else
        all(x -> isfinite(x) && x >= 0.0, vals) ||
            throw(ArgumentError("SMART/SMARTS points must be finite and nonnegative, got $vals"))
        total = sum(vals)
        total > 0.0 || throw(ArgumentError("SMART/SMARTS points must have a positive sum"))
        w = vals ./ total
        ranks = _compute_ranks_desc(vals)
        return MCDAWeightResult(crit, w, method, vals, ranks, true)
    end
end

function smart_weights(K::Integer;
                       method::Symbol=:smarter,
                       criteria::Union{Nothing,AbstractVector}=nothing)
    method === :smarter ||
        throw(ArgumentError("integer-count signature `smart_weights(K)` is only defined for method=:smarter, got :$method"))
    Ki = Int(K)
    Ki >= 1 || throw(ArgumentError("K must be >= 1, got $K"))
    return smart_weights(collect(1:Ki); method=:smarter, criteria)
end

# ==============================================================================
# 3. Auditable Elicitation Protocol Card
# ==============================================================================

"""
    ElicitationProtocolCard(; protocol, study_name, target_variables, experts,
                            facilitator="", n_rounds=1, n_seed_questions=0,
                            aggregation_method=:linear, notes="",
                            diagnostics=Dict{Symbol,Any}())

Structured, immutable provenance record documenting an expert elicitation workshop and its
quantitative diagnostics. Compatible with `Tables.jl` and with
`ResilienceCore.derivation_events` / `ResilienceCore.derivation_ledger`.
"""
struct ElicitationProtocolCard
    protocol::Symbol
    study_name::Symbol
    target_variables::Vector{Symbol}
    experts::Vector{Symbol}
    facilitator::String
    n_rounds::Int
    n_seed_questions::Int
    aggregation_method::Symbol
    notes::String
    diagnostics::Dict{Symbol,Any}

    function ElicitationProtocolCard(; protocol::Union{Symbol,AbstractString},
                                     study_name::Union{Symbol,AbstractString},
                                     target_variables::AbstractVector,
                                     experts::AbstractVector,
                                     facilitator::AbstractString="",
                                     n_rounds::Integer=1,
                                     n_seed_questions::Integer=0,
                                     aggregation_method::Union{Symbol,AbstractString}=:linear,
                                     notes::AbstractString="",
                                     diagnostics::AbstractDict=Dict{Symbol,Any}())
        tvs = Symbol[Symbol(v) for v in target_variables]
        exps = Symbol[Symbol(e) for e in experts]
        isempty(tvs) && throw(ArgumentError("target_variables must be non-empty"))
        isempty(exps) && throw(ArgumentError("experts must be non-empty"))
        nr = Int(n_rounds)
        ns = Int(n_seed_questions)
        nr >= 1 || throw(ArgumentError("n_rounds must be >= 1, got $n_rounds"))
        ns >= 0 ||
            throw(ArgumentError("n_seed_questions must be >= 0, got $n_seed_questions"))
        diag = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(diagnostics))
        return new(Symbol(protocol), Symbol(study_name), tvs, exps, String(facilitator), nr,
                   ns, Symbol(aggregation_method), String(notes), diag)
    end
end
