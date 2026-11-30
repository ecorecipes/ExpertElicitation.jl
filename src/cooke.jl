# Cooke's Classical Model for performance-weighted expert elicitation
# (Cooke 1991, *Experts in Uncertainty*, Oxford University Press).

# ==============================================================================
# 1. Data Structures
# ==============================================================================

"""
    SeedQuestion(name, realization; intrinsic_low=nothing, intrinsic_high=nothing,
                 support_low=-Inf, support_high=Inf, scale=:uniform)

Immutable calibration (seed) question with known true `realization` used to score expert
statistical accuracy (calibration) and informativeness in Cooke's Classical Model.

- `intrinsic_low` and `intrinsic_high`: optional explicit intrinsic-range endpoints
  `[L*, U*]`. When `nothing` (default), Cooke's `k`-percent overshoot rule computes them
  from the range of expert assessments and `realization`.
- `support_low` and `support_high`: optional physical domain bounds clamping the overshoot
  range (e.g., `[0.0, 1.0]` for probabilities).
- `scale`: background measure for relative information, `:uniform` (default) or
  `:log_uniform` (requires strictly positive intrinsic range).
"""
struct SeedQuestion
    name::Symbol
    realization::Float64
    intrinsic_low::Union{Nothing,Float64}
    intrinsic_high::Union{Nothing,Float64}
    support_low::Float64
    support_high::Float64
    scale::Symbol

    function SeedQuestion(name::Union{Symbol,AbstractString}, realization::Real;
                          intrinsic_low::Union{Nothing,Real}=nothing,
                          intrinsic_high::Union{Nothing,Real}=nothing,
                          support_low::Real=-Inf,
                          support_high::Real=Inf,
                          scale::Symbol=:uniform)
        r = Float64(realization)
        isfinite(r) ||
            throw(ArgumentError("seed realization must be finite, got $realization"))
        scale in (:uniform, :log_uniform) ||
            throw(ArgumentError("scale must be :uniform or :log_uniform, got :$scale"))
        il = intrinsic_low === nothing ? nothing : Float64(intrinsic_low)
        ih = intrinsic_high === nothing ? nothing : Float64(intrinsic_high)
        if il !== nothing
            isfinite(il) || throw(ArgumentError("intrinsic_low must be finite, got $il"))
        end
        if ih !== nothing
            isfinite(ih) || throw(ArgumentError("intrinsic_high must be finite, got $ih"))
        end
        if il !== nothing && ih !== nothing && !(il < ih)
            throw(QuantileOrderError(:intrinsic_range, [il, ih],
                                     "intrinsic_low ($il) must be < intrinsic_high ($ih)"))
        end
        sl = Float64(support_low)
        sh = Float64(support_high)
        (!isnan(sl) && !isnan(sh) && sl < sh) ||
            throw(QuantileOrderError(:support, [sl, sh],
                                     "support_low ($sl) must be < support_high ($sh)"))
        (sl <= r <= sh) ||
            throw(QuantileOrderError(:realization, [sl, r, sh],
                                     "seed realization $r lies outside support [$sl, $sh]"))
        if scale === :log_uniform && r <= 0.0
            throw(ArgumentError("log_uniform scale requires strictly positive realization, got $r"))
        end
        return new(Symbol(name), r, il, ih, sl, sh, scale)
    end
end

"""
    TargetQuestion(name; intrinsic_low=nothing, intrinsic_high=nothing,
                   support_low=-Inf, support_high=Inf, scale=:uniform)

Optional metadata for an unknown target question in [`cooke_classical_model`](@ref),
allowing explicit intrinsic-range bounds, physical support clamping, or `:log_uniform`
background measure.
"""
struct TargetQuestion
    name::Symbol
    intrinsic_low::Union{Nothing,Float64}
    intrinsic_high::Union{Nothing,Float64}
    support_low::Float64
    support_high::Float64
    scale::Symbol

    function TargetQuestion(name::Union{Symbol,AbstractString};
                            intrinsic_low::Union{Nothing,Real}=nothing,
                            intrinsic_high::Union{Nothing,Real}=nothing,
                            support_low::Real=-Inf,
                            support_high::Real=Inf,
                            scale::Symbol=:uniform)
        scale in (:uniform, :log_uniform) ||
            throw(ArgumentError("scale must be :uniform or :log_uniform, got :$scale"))
        il = intrinsic_low === nothing ? nothing : Float64(intrinsic_low)
        ih = intrinsic_high === nothing ? nothing : Float64(intrinsic_high)
        if il !== nothing && ih !== nothing && !(il < ih)
            throw(QuantileOrderError(:intrinsic_range, [il, ih],
                                     "intrinsic_low ($il) must be < intrinsic_high ($ih)"))
        end
        sl = Float64(support_low)
        sh = Float64(support_high)
        (!isnan(sl) && !isnan(sh) && sl < sh) ||
            throw(QuantileOrderError(:support, [sl, sh],
                                     "support_low ($sl) must be < support_high ($sh)"))
        return new(Symbol(name), il, ih, sl, sh, scale)
    end
end

"""
    ExpertAssessment(expert, seed_quantiles, target_quantiles=Matrix{Float64}(undef, 0, size(seed_quantiles, 2));
                     probs=[0.05, 0.50, 0.95])

Immutable matrix of elicited quantiles from one expert across calibration seed questions
(`size(seed_quantiles) == (M, r)`) and target questions (`size(target_quantiles) == (T, r)`),
evaluated at cumulative probabilities `probs` (default `[0.05, 0.50, 0.95]`).

Every row of `seed_quantiles` and `target_quantiles` must be finite and strictly increasing;
otherwise [`QuantileOrderError`](@ref) is thrown.
"""
struct ExpertAssessment
    expert::Symbol
    probs::Vector{Float64}
    seed_quantiles::Matrix{Float64}
    target_quantiles::Matrix{Float64}

    function ExpertAssessment(expert::Union{Symbol,AbstractString},
                              seed_quantiles::AbstractMatrix{<:Real},
                              target_quantiles::AbstractMatrix{<:Real}=Matrix{Float64}(undef,
                                                                                       0,
                                                                                       size(seed_quantiles,
                                                                                            2));
                              probs::AbstractVector{<:Real}=[0.05, 0.50, 0.95])
        p = Float64[Float64(x) for x in probs]
        length(p) >= 1 ||
            throw(ArgumentError("probs must contain at least one quantile level"))
        for i in eachindex(p)
            (isfinite(p[i]) && 0.0 < p[i] < 1.0) ||
                throw(QuantileOrderError(:probs, p,
                                         "quantile probabilities must lie in (0, 1), got $(p[i])"))
            if i > 1 && !(p[i] > p[i - 1])
                throw(QuantileOrderError(:probs, p,
                                         "quantile probabilities must be strictly increasing"))
            end
        end
        sq = Matrix{Float64}(seed_quantiles)
        tq = Matrix{Float64}(target_quantiles)
        size(sq, 2) == length(p) ||
            throw(ArgumentError("seed_quantiles has $(size(sq, 2)) columns but probs has length $(length(p))"))
        size(tq, 2) == length(p) ||
            throw(ArgumentError("target_quantiles has $(size(tq, 2)) columns but probs has length $(length(p))"))
        size(sq, 1) >= 1 ||
            throw(ArgumentError("seed_quantiles must have at least 1 seed question"))
        for (tag, mat) in ((:seed_quantiles, sq), (:target_quantiles, tq))
            for r in axes(mat, 1)
                row = vec(mat[r, :])
                for c in eachindex(row)
                    isfinite(row[c]) ||
                        throw(QuantileOrderError(tag, row,
                                                 "non-finite quantile $(row[c]) in $tag row $r for expert :$expert"))
                    if c > 1 && !(row[c] > row[c - 1])
                        throw(QuantileOrderError(tag, row,
                                                 "non-increasing quantiles in $tag row $r for expert :$expert: $row"))
                    end
                end
            end
        end
        return new(Symbol(expert), p, sq, tq)
    end
end

"""
    CookeAlphaTrace

One candidate significance threshold `alpha` evaluated during optimal significance-level
selection in [`cooke_classical_model`](@ref).
"""
struct CookeAlphaTrace
    alpha::Float64
    n_active_experts::Int
    dm_calibration::Float64
    dm_information::Float64
    dm_combined_score::Float64
    weights::Vector{Float64}
end

"""
    CookeResult

Complete immutable output of Cooke's Classical Model ([`cooke_classical_model`](@ref)),
comparing the performance-weighted Decision Maker (PW-DM, global or item weights at optimal
significance threshold `alpha_star`) against the equal-weight Decision Maker (EW-DM).
"""
struct CookeResult
    experts::Vector{Symbol}
    seed_names::Vector{Symbol}
    target_names::Vector{Symbol}
    probs::Vector{Float64}
    overshoot::Float64
    item_weights::Bool
    power::Float64
    calibration::Vector{Float64}
    information_seed::Vector{Float64}
    information_all::Vector{Float64}
    information_matrix_seed::Matrix{Float64}
    information_matrix_target::Matrix{Float64}
    unnormalized_weights::Vector{Float64}
    global_weights::Vector{Float64}
    item_weights_seed::Matrix{Float64}
    item_weights_target::Matrix{Float64}
    equal_weights::Vector{Float64}
    alpha_star::Float64
    alpha_trace::Vector{CookeAlphaTrace}
    dm_seed_quantiles::Matrix{Float64}
    dm_target_quantiles::Matrix{Float64}
    dm_calibration::Float64
    dm_information_seed::Float64
    dm_information_all::Float64
    dm_combined_score::Float64
    ew_seed_quantiles::Matrix{Float64}
    ew_target_quantiles::Matrix{Float64}
    ew_calibration::Float64
    ew_information_seed::Float64
    ew_information_all::Float64
    ew_combined_score::Float64
    seed_intrinsic_ranges::Vector{Tuple{Float64,Float64}}
    target_intrinsic_ranges::Vector{Tuple{Float64,Float64}}
end

"""
    CookeCrossValidation

Out-of-sample leave-one-seed-out cross-validation diagnostics for Cooke's Classical Model,
produced by [`cooke_cross_validate`](@ref).
"""
struct CookeCrossValidation
    seed_names::Vector{Symbol}
    experts::Vector{Symbol}
    probs::Vector{Float64}
    pw_oos_calibration::Float64
    pw_oos_information::Float64
    pw_oos_combined::Float64
    ew_oos_calibration::Float64
    ew_oos_information::Float64
    ew_oos_combined::Float64
    fold_alphas::Vector{Float64}
    fold_weights::Matrix{Float64}
    pw_oos_quantiles::Matrix{Float64}
    ew_oos_quantiles::Matrix{Float64}
    pw_oos_bins::Vector{Int}
    ew_oos_bins::Vector{Int}
end

# ==============================================================================
# 2. Core Scoring Functions
# ==============================================================================

function _bin_probabilities(probs::AbstractVector{<:Real})
    r = length(probs)
    p = Vector{Float64}(undef, r + 1)
    p[1] = Float64(probs[1])
    for k in 2:r
        p[k] = Float64(probs[k]) - Float64(probs[k - 1])
    end
    p[r + 1] = 1.0 - Float64(probs[r])
    return p
end

function _realization_bin(x::Float64, qs::AbstractVector{<:Real})
    for k in eachindex(qs)
        x <= qs[k] && return k
    end
    return length(qs) + 1
end

function _relative_information(s::AbstractVector{<:Real}, p::AbstractVector{<:Real})
    acc = 0.0
    @inbounds for k in eachindex(s)
        sk = Float64(s[k])
        pk = Float64(p[k])
        if sk > 0.0
            pk > 0.0 ||
                throw(ArgumentError("theoretical bin probability p[$k] must be > 0 where s[$k] > 0"))
            acc += sk * log(sk / pk)
        end
    end
    return max(0.0, acc)
end

"""
    cooke_calibration_score(s_emp, p_theor, M; power=1.0) -> Float64

Compute Cooke's (1991) exact statistical accuracy (calibration) score for `M` seed questions:

```math
C(e) = 1 - F_{\\chi^2_{K - 1}}\\!\\bigl(2 M_{\\mathrm{eff}} I(s \\| p)\\bigr),
\\qquad I(s \\| p) = \\sum_{k : s_k > 0} s_k \\ln\\!\\left(\\frac{s_k}{p_k}\\right),
```

where `s_emp` is the empirical proportion of seed realizations falling into each of the `K`
inter-quantile bins, `p_theor` is the theoretical inter-quantile probability vector (e.g.,
`[0.05, 0.45, 0.45, 0.05]` for `[0.05, 0.50, 0.95]` quantiles), and `M_eff = power * M`
(default `power = 1.0`). Evaluates the upper tail directly via `ccdf(Chisq(K - 1), ...)` to
preserve accuracy in extreme tails.
"""
function cooke_calibration_score(s_emp::AbstractVector{<:Real},
                                 p_theor::AbstractVector{<:Real},
                                 M::Real;
                                 power::Real=1.0)
    length(s_emp) == length(p_theor) ||
        throw(ArgumentError("s_emp length ($(length(s_emp))) must equal p_theor length ($(length(p_theor)))"))
    K = length(p_theor)
    K >= 2 || throw(ArgumentError("at least 2 inter-quantile bins are required, got $K"))
    Mf = Float64(M)
    pf = Float64(power)
    (isfinite(Mf) && Mf > 0.0) || throw(ArgumentError("M must be finite and > 0, got $M"))
    (isfinite(pf) && pf > 0.0) ||
        throw(ArgumentError("power must be finite and > 0, got $power"))
    s = Float64[Float64(x) for x in s_emp]
    p = Float64[Float64(x) for x in p_theor]
    all(x -> isfinite(x) && x >= 0.0, s) ||
        throw(ArgumentError("s_emp entries must be finite and nonnegative"))
    all(x -> isfinite(x) && x > 0.0, p) ||
        throw(ArgumentError("p_theor entries must be finite and strictly positive"))
    abs(sum(s) - 1.0) <= 1e-8 ||
        throw(ArgumentError("s_emp must sum to 1, got $(sum(s))"))
    abs(sum(p) - 1.0) <= 1e-8 ||
        throw(ArgumentError("p_theor must sum to 1, got $(sum(p))"))
    rel_info = _relative_information(s, p)
    stat = 2.0 * pf * Mf * rel_info
    return Distributions.ccdf(Chisq(K - 1), stat)
end

"""
    cooke_information_score(quantiles, intrinsic_low, intrinsic_high, probs=[0.05, 0.50, 0.95];
                            scale=:uniform) -> Float64

Compute Cooke's (1991) Shannon relative information score of an expert's assessed
`quantiles` at cumulative probabilities `probs` against the uniform (`scale = :uniform`)
or log-uniform (`scale = :log_uniform`) background measure on the intrinsic range
`[intrinsic_low, intrinsic_high]`:

```math
I(e, i) = \\sum_{k=1}^{r+1} p_k \\ln\\!\\left(\\frac{p_k}{b_k}\\right) \\ge 0,
```

where `b_k` is the background mass of the `k`-th inter-quantile interval. Equals `0.0` if
and only if the expert's quantiles coincide with the background distribution on
`[intrinsic_low, intrinsic_high]`.
"""
function cooke_information_score(quantiles::AbstractVector{<:Real},
                                 intrinsic_low::Real,
                                 intrinsic_high::Real,
                                 probs::AbstractVector{<:Real}=[0.05, 0.50, 0.95];
                                 scale::Symbol=:uniform)
    r = length(probs)
    length(quantiles) == r ||
        throw(ArgumentError("quantiles length ($(length(quantiles))) must equal probs length ($r)"))
    scale in (:uniform, :log_uniform) ||
        throw(ArgumentError("scale must be :uniform or :log_uniform, got :$scale"))
    lo = Float64(intrinsic_low)
    hi = Float64(intrinsic_high)
    qs = Float64[Float64(x) for x in quantiles]
    ps = Float64[Float64(x) for x in probs]
    (isfinite(lo) && isfinite(hi) && lo < hi) ||
        throw(QuantileOrderError(:intrinsic_range, [lo, hi],
                                 "intrinsic range must satisfy intrinsic_low < intrinsic_high, got [$lo, $hi]"))
    for i in eachindex(qs)
        isfinite(qs[i]) || throw(QuantileOrderError(:quantiles, qs, "non-finite quantile"))
        if i > 1 && !(qs[i] > qs[i - 1])
            throw(QuantileOrderError(:quantiles, qs,
                                     "quantiles must be strictly increasing, got $qs"))
        end
        (isfinite(ps[i]) && 0.0 < ps[i] < 1.0) ||
            throw(QuantileOrderError(:probs, ps, "probs must lie strictly in (0, 1)"))
        if i > 1 && !(ps[i] > ps[i - 1])
            throw(QuantileOrderError(:probs, ps, "probs must be strictly increasing"))
        end
    end
    (lo < qs[1] && qs[end] < hi) ||
        throw(QuantileOrderError(:quantiles, qs,
                                 "quantiles $qs must lie strictly inside intrinsic range ($lo, $hi)"))
    p_bins = _bin_probabilities(ps)
    z = Vector{Float64}(undef, r + 2)
    if scale === :uniform
        z[1] = lo
        for k in 1:r
            z[k + 1] = qs[k]
        end
        z[r + 2] = hi
    else
        lo > 0.0 ||
            throw(ArgumentError("log_uniform scale requires intrinsic_low > 0, got $lo"))
        z[1] = log(lo)
        for k in 1:r
            z[k + 1] = log(qs[k])
        end
        z[r + 2] = log(hi)
    end
    span = z[r + 2] - z[1]
    b = Float64[(z[k + 1] - z[k]) / span for k in 1:(r + 1)]
    return _relative_information(p_bins, b)
end

# ==============================================================================
# 3. Intrinsic Range & Exact Minimum-Information DM Quantile Pooling
# ==============================================================================

function _intrinsic_range(expert_quantiles::Matrix{Float64}, overshoot::Float64;
                          realization::Union{Nothing,Float64}=nothing,
                          explicit_low::Union{Nothing,Float64}=nothing,
                          explicit_high::Union{Nothing,Float64}=nothing,
                          support_low::Float64=-Inf,
                          support_high::Float64=Inf,
                          scale::Symbol=:uniform)
    # expert_quantiles has shape (E, r) for a single item
    min_q = minimum(@view expert_quantiles[:, 1])
    max_q = maximum(@view expert_quantiles[:, end])
    raw_lo = realization === nothing ? min_q : min(min_q, realization)
    raw_hi = realization === nothing ? max_q : max(max_q, realization)
    span = raw_hi - raw_lo
    pad = overshoot * (span > 0.0 ? span : max(1.0, abs(raw_lo)))

    L_star = if explicit_low !== nothing
        explicit_low
    elseif scale === :log_uniform
        raw_lo > 0.0 ||
            throw(ArgumentError("log_uniform scale requires strictly positive assessments and realizations"))
        # k-percent overshoot on log scale guarantees strictly positive L*
        l_span = log(raw_hi) - log(raw_lo)
        exp(log(raw_lo) - overshoot * (l_span > 0.0 ? l_span : 1.0))
    else
        raw_lo - pad
    end
    U_star = if explicit_high !== nothing
        explicit_high
    elseif scale === :log_uniform
        l_span = log(raw_hi) - log(raw_lo)
        exp(log(raw_hi) + overshoot * (l_span > 0.0 ? l_span : 1.0))
    else
        raw_hi + pad
    end

    if explicit_low === nothing && isfinite(support_low) && L_star < support_low
        L_star = support_low < min_q ? support_low : min_q - 0.5 * (min_q - support_low)
    end
    if explicit_high === nothing && isfinite(support_high) && U_star > support_high
        U_star = support_high > max_q ? support_high : max_q + 0.5 * (support_high - max_q)
    end

    (L_star < min_q && max_q < U_star) ||
        throw(QuantileOrderError(:intrinsic_range, [L_star, min_q, max_q, U_star],
                                 "intrinsic range [$L_star, $U_star] must strictly enclose all expert quantiles [$min_q, $max_q]"))
    return (L_star, U_star)
end

function _piecewise_uniform_cdf(x::Float64, knots::Vector{Float64},
                                cdf_knots::Vector{Float64})
    x <= knots[1] && return 0.0
    x >= knots[end] && return 1.0
    idx = searchsortedlast(knots, x)
    if idx >= length(knots)
        return 1.0
    end
    t = (x - knots[idx]) / (knots[idx + 1] - knots[idx])
    return cdf_knots[idx] + t * (cdf_knots[idx + 1] - cdf_knots[idx])
end

function _pool_piecewise_uniform_quantiles(item_quantiles::Matrix{Float64},
                                           weights::Vector{Float64},
                                           L_star::Float64,
                                           U_star::Float64,
                                           probs::Vector{Float64};
                                           scale::Symbol=:uniform)
    # item_quantiles: E × r for one item; weights sum to 1
    E, r = size(item_quantiles)
    use_log = (scale === :log_uniform)
    lo = use_log ? log(L_star) : L_star
    hi = use_log ? log(U_star) : U_star
    cdf_knots = vcat(0.0, probs, 1.0)

    active = Int[e for e in 1:E if weights[e] > 0.0]
    knots_list = Vector{Vector{Float64}}(undef, length(active))
    grid = Float64[lo, hi]
    for (idx, e) in enumerate(active)
        ke = Vector{Float64}(undef, r + 2)
        ke[1] = lo
        for j in 1:r
            v = use_log ? log(item_quantiles[e, j]) : item_quantiles[e, j]
            ke[j + 1] = v
            push!(grid, v)
        end
        ke[r + 2] = hi
        knots_list[idx] = ke
    end
    sort!(grid)
    unique!(grid)

    # Evaluate exact pooled CDF at every breakpoint
    F_grid = Vector{Float64}(undef, length(grid))
    for g in eachindex(grid)
        xg = grid[g]
        acc = 0.0
        for (idx, e) in enumerate(active)
            acc += weights[e] * _piecewise_uniform_cdf(xg, knots_list[idx], cdf_knots)
        end
        F_grid[g] = clamp(acc, 0.0, 1.0)
    end
    F_grid[1] = 0.0
    F_grid[end] = 1.0

    # Exact piecewise-linear inversion for each target quantile probability
    dm_q = Vector{Float64}(undef, r)
    for j in 1:r
        pj = probs[j]
        k = findfirst(>=(pj), F_grid)
        val = if k === nothing
            grid[end]
        elseif k == 1
            grid[1]
        elseif F_grid[k] == F_grid[k - 1]
            grid[k - 1]
        else
            t = (pj - F_grid[k - 1]) / (F_grid[k] - F_grid[k - 1])
            grid[k - 1] + t * (grid[k] - grid[k - 1])
        end
        dm_q[j] = use_log ? exp(val) : val
    end
    return dm_q
end

function _evaluate_dm(seed_reals::Vector{Float64},
                      seed_scales::Vector{Symbol},
                      seed_ranges::Vector{Tuple{Float64,Float64}},
                      seed_tensor::Array{Float64,3},
                      weights_per_seed::Matrix{Float64},
                      probs::Vector{Float64},
                      p_bins::Vector{Float64},
                      power::Float64)
    M = length(seed_reals)
    r = length(probs)
    K = r + 1
    dm_seed_q = Matrix{Float64}(undef, M, r)
    counts = zeros(Int, K)
    info_sum = 0.0
    for m in 1:M
        L_star, U_star = seed_ranges[m]
        w_m = vec(weights_per_seed[m, :])
        q_m = _pool_piecewise_uniform_quantiles(seed_tensor[:, m, :], w_m, L_star, U_star,
                                                probs; scale=seed_scales[m])
        dm_seed_q[m, :] .= q_m
        counts[_realization_bin(seed_reals[m], q_m)] += 1
        info_sum += cooke_information_score(q_m, L_star, U_star, probs;
                                            scale=seed_scales[m])
    end
    s_emp = counts ./ M
    cal = cooke_calibration_score(s_emp, p_bins, M; power)
    info = info_sum / M
    return dm_seed_q, cal, info, cal * info
end

function _normalize_weights_checked(raw::Vector{Float64})
    s = sum(raw)
    s > 0.0 || return nothing
    return raw ./ s
end

"""
    cooke_classical_model(seeds, experts; targets=nothing, overshoot=0.10,
                          alpha_grid=:auto, item_weights=false, power=1.0) -> CookeResult

Run Cooke's (1991) Classical Model of performance-weighted expert elicitation across `M`
[`SeedQuestion`](@ref)s and `E` [`ExpertAssessment`](@ref)s.

- **Calibration** `C(e)`: exact χ² tail probability from seed realizations.
- **Information** `I(e, i)`: Shannon relative information against the uniform (or
  log-uniform) background measure on the `overshoot`-expanded intrinsic range
  `[L_i*, U_i*]` (default `overshoot = 0.10`, Cooke's 10% overshoot rule).
- **Optimal significance level `α*`**: when `alpha_grid === :auto`, evaluates `α = 0.0`
  together with every distinct positive expert calibration score `C(e)` and chooses the
  threshold maximising the Decision Maker's combined score `C(DM(α)) · I_seed(DM(α))`.
  Pass a numeric vector for `alpha_grid` to evaluate custom thresholds (e.g., `[0.0]` for
  unthresholded performance weights or `[0.05]` for a fixed 5% cutoff).
- **Global vs item weights**: `item_weights = false` (default) sets global weights
  `w_e ∝ 1[C(e) ≥ α*] · C(e) · I_seed(e)`; `item_weights = true` sets item-specific weights
  `w_{e,i} ∝ 1[C(e) ≥ α*] · C(e) · I(e, i)`.
- Always computes the equal-weight Decision Maker (`EW-DM`) alongside the performance-weighted
  Decision Maker (`PW-DM`) for direct comparison.
"""
function cooke_classical_model(seeds::AbstractVector{SeedQuestion},
                               experts::AbstractVector{ExpertAssessment};
                               targets::Union{Nothing,AbstractVector{TargetQuestion}}=nothing,
                               overshoot::Real=0.10,
                               alpha_grid::Union{Symbol,AbstractVector{<:Real}}=:auto,
                               item_weights::Bool=false,
                               power::Real=1.0)
    M = length(seeds)
    E = length(experts)
    M >= 1 || throw(ArgumentError("at least 1 SeedQuestion is required"))
    E >= 1 || throw(ArgumentError("at least 1 ExpertAssessment is required"))
    ov = Float64(overshoot)
    (isfinite(ov) && ov > 0.0) ||
        throw(ArgumentError("overshoot must be finite and > 0, got $overshoot"))
    pw = Float64(power)
    (isfinite(pw) && pw > 0.0) ||
        throw(ArgumentError("power must be finite and > 0, got $power"))

    probs = copy(experts[1].probs)
    r = length(probs)
    T = size(experts[1].target_quantiles, 1)
    for e in experts
        size(e.seed_quantiles, 1) == M ||
            throw(ArgumentError("expert :$(e.expert) has $(size(e.seed_quantiles, 1)) seed rows, expected $M"))
        size(e.target_quantiles, 1) == T ||
            throw(ArgumentError("expert :$(e.expert) has $(size(e.target_quantiles, 1)) target rows, expected $T"))
        e.probs == probs ||
            throw(ArgumentError("all experts must share identical quantile probs; mismatch for :$(e.expert)"))
    end
    exp_names = Symbol[e.expert for e in experts]
    allunique(exp_names) || throw(ArgumentError("expert identifiers must be distinct"))

    seed_names = Symbol[s.name for s in seeds]
    seed_reals = Float64[s.realization for s in seeds]
    seed_scales = Symbol[s.scale for s in seeds]

    target_objs = if targets === nothing
        TargetQuestion[TargetQuestion(Symbol(:target_, t)) for t in 1:T]
    else
        length(targets) == T ||
            throw(ArgumentError("targets length ($(length(targets))) must match target_quantiles rows ($T)"))
        collect(TargetQuestion, targets)
    end
    target_names = Symbol[t.name for t in target_objs]
    target_scales = Symbol[t.scale for t in target_objs]

    # Assemble 3D tensors (E, M, r) and (E, T, r)
    seed_tensor = Array{Float64,3}(undef, E, M, r)
    target_tensor = Array{Float64,3}(undef, E, T, r)
    for (ei, e) in enumerate(experts)
        seed_tensor[ei, :, :] .= e.seed_quantiles
        if T > 0
            target_tensor[ei, :, :] .= e.target_quantiles
        end
    end

    # Intrinsic ranges
    seed_ranges = Vector{Tuple{Float64,Float64}}(undef, M)
    for m in 1:M
        s = seeds[m]
        seed_ranges[m] = _intrinsic_range(seed_tensor[:, m, :], ov;
                                          realization=s.realization,
                                          explicit_low=s.intrinsic_low,
                                          explicit_high=s.intrinsic_high,
                                          support_low=s.support_low,
                                          support_high=s.support_high,
                                          scale=s.scale)
    end
    target_ranges = Vector{Tuple{Float64,Float64}}(undef, T)
    for t in 1:T
        tq = target_objs[t]
        target_ranges[t] = _intrinsic_range(target_tensor[:, t, :], ov;
                                            explicit_low=tq.intrinsic_low,
                                            explicit_high=tq.intrinsic_high,
                                            support_low=tq.support_low,
                                            support_high=tq.support_high,
                                            scale=tq.scale)
    end

    # Expert calibration and information scores
    p_bins = _bin_probabilities(probs)
    K = r + 1
    cal = Vector{Float64}(undef, E)
    info_mat_seed = Matrix{Float64}(undef, E, M)
    info_mat_target = Matrix{Float64}(undef, E, T)
    for ei in 1:E
        counts = zeros(Int, K)
        for m in 1:M
            q_em = vec(seed_tensor[ei, m, :])
            counts[_realization_bin(seed_reals[m], q_em)] += 1
            L_s, U_s = seed_ranges[m]
            info_mat_seed[ei, m] = cooke_information_score(q_em, L_s, U_s, probs;
                                                           scale=seed_scales[m])
        end
        cal[ei] = cooke_calibration_score(counts ./ M, p_bins, M; power=pw)
        for t in 1:T
            q_et = vec(target_tensor[ei, t, :])
            L_t, U_t = target_ranges[t]
            info_mat_target[ei, t] = cooke_information_score(q_et, L_t, U_t, probs;
                                                             scale=target_scales[t])
        end
    end
    info_seed = Float64[mean(@view info_mat_seed[ei, :]) for ei in 1:E]
    info_all = Float64[(sum(@view info_mat_seed[ei, :]) +
                        (T > 0 ? sum(@view info_mat_target[ei, :]) : 0.0)) / (M + T)
                       for ei in 1:E]

    # Candidate alpha grid
    alphas = if alpha_grid === :auto
        cand = Float64[0.0]
        for c in cal
            c > 0.0 && push!(cand, c)
        end
        sort!(unique!(cand))
    elseif alpha_grid isa AbstractVector
        isempty(alpha_grid) && throw(ArgumentError("alpha_grid must be non-empty"))
        a_vec = Float64[Float64(a) for a in alpha_grid]
        all(a -> isfinite(a) && 0.0 <= a <= 1.0, a_vec) ||
            throw(ArgumentError("alpha_grid values must lie in [0, 1]"))
        sort!(unique!(a_vec))
    else
        throw(ArgumentError("alpha_grid must be :auto or a numeric vector"))
    end

    # Evaluate each candidate alpha threshold
    trace = CookeAlphaTrace[]
    best_idx = 0
    best_combined = -1.0
    best_seed_q = Matrix{Float64}(undef, M, r)
    best_w_seed = Matrix{Float64}(undef, M, E)
    best_w_global = fill(1.0 / E, E)

    for a in alphas
        active_mask = cal .>= a
        raw_global = Float64[active_mask[ei] ? cal[ei] * info_seed[ei] : 0.0 for ei in 1:E]
        w_global = _normalize_weights_checked(raw_global)
        w_global === nothing && continue

        w_seed_mat = Matrix{Float64}(undef, M, E)
        if item_weights
            ok = true
            for m in 1:M
                raw_m = Float64[active_mask[ei] ? cal[ei] * info_mat_seed[ei, m] : 0.0
                                for ei in 1:E]
                wm = _normalize_weights_checked(raw_m)
                if wm === nothing
                    ok = false
                    break
                end
                w_seed_mat[m, :] .= wm
            end
            ok || continue
        else
            for m in 1:M
                w_seed_mat[m, :] .= w_global
            end
        end

        dm_sq, dm_c, dm_i, dm_comb = _evaluate_dm(seed_reals, seed_scales, seed_ranges,
                                                  seed_tensor, w_seed_mat, probs, p_bins,
                                                  pw)
        n_act = count(>(0.0), w_global)
        push!(trace, CookeAlphaTrace(a, n_act, dm_c, dm_i, dm_comb, w_global))
        if dm_comb > best_combined + 1e-15
            best_combined = dm_comb
            best_idx = length(trace)
            best_seed_q = dm_sq
            best_w_seed = w_seed_mat
            best_w_global = w_global
        end
    end

    # Fallback if every threshold eliminated all experts (e.g., all cal == 0)
    if best_idx == 0
        w_eq = fill(1.0 / E, E)
        w_seed_mat = repeat(w_eq', M, 1)
        dm_sq, dm_c, dm_i, dm_comb = _evaluate_dm(seed_reals, seed_scales, seed_ranges,
                                                  seed_tensor, w_seed_mat, probs, p_bins,
                                                  pw)
        push!(trace, CookeAlphaTrace(0.0, E, dm_c, dm_i, dm_comb, w_eq))
        best_idx = 1
        best_seed_q = dm_sq
        best_w_seed = w_seed_mat
        best_w_global = w_eq
    end

    chosen = trace[best_idx]
    alpha_star = chosen.alpha
    unnorm_w = Float64[cal[ei] >= alpha_star ? cal[ei] * info_seed[ei] : 0.0 for ei in 1:E]

    # Target item weights and DM target quantiles
    w_target_mat = Matrix{Float64}(undef, T, E)
    dm_target_q = Matrix{Float64}(undef, T, r)
    dm_info_target_sum = 0.0
    for t in 1:T
        if item_weights
            raw_t = Float64[cal[ei] >= alpha_star ? cal[ei] * info_mat_target[ei, t] : 0.0
                            for ei in 1:E]
            wt = _normalize_weights_checked(raw_t)
            w_target_mat[t, :] .= wt === nothing ? best_w_global : wt
        else
            w_target_mat[t, :] .= best_w_global
        end
        L_t, U_t = target_ranges[t]
        q_t = _pool_piecewise_uniform_quantiles(target_tensor[:, t, :],
                                                vec(w_target_mat[t, :]), L_t, U_t, probs;
                                                scale=target_scales[t])
        dm_target_q[t, :] .= q_t
        dm_info_target_sum += cooke_information_score(q_t, L_t, U_t, probs;
                                                      scale=target_scales[t])
    end
    dm_info_all = (chosen.dm_information * M + dm_info_target_sum) / (M + T)

    # Equal-weight Decision Maker (EW-DM)
    ew = fill(1.0 / E, E)
    ew_seed_mat = repeat(ew', M, 1)
    ew_seed_q, ew_cal, ew_info_seed, ew_comb = _evaluate_dm(seed_reals, seed_scales,
                                                            seed_ranges, seed_tensor,
                                                            ew_seed_mat, probs, p_bins, pw)
    ew_target_q = Matrix{Float64}(undef, T, r)
    ew_info_target_sum = 0.0
    for t in 1:T
        L_t, U_t = target_ranges[t]
        q_t = _pool_piecewise_uniform_quantiles(target_tensor[:, t, :], ew, L_t, U_t, probs;
                                                scale=target_scales[t])
        ew_target_q[t, :] .= q_t
        ew_info_target_sum += cooke_information_score(q_t, L_t, U_t, probs;
                                                      scale=target_scales[t])
    end
    ew_info_all = (ew_info_seed * M + ew_info_target_sum) / (M + T)

    return CookeResult(exp_names, seed_names, target_names, probs, ov, item_weights, pw,
                       cal, info_seed, info_all, info_mat_seed, info_mat_target, unnorm_w,
                       best_w_global, best_w_seed, w_target_mat, ew, alpha_star, trace,
                       best_seed_q, dm_target_q, chosen.dm_calibration,
                       chosen.dm_information, dm_info_all, chosen.dm_combined_score,
                       ew_seed_q, ew_target_q, ew_cal, ew_info_seed, ew_info_all, ew_comb,
                       seed_ranges, target_ranges)
end

"""
    cooke_cross_validate(seeds, experts; overshoot=0.10, alpha_grid=:auto,
                         item_weights=false, power=1.0) -> CookeCrossValidation

Perform leave-one-seed-out cross-validation of Cooke's Classical Model.

For each seed question `m ∈ 1:M`, fits [`cooke_classical_model`](@ref) on the remaining
`M - 1` seed questions (including optimal `α*` re-selection) and predicts the held-out
seed `m` with both the performance-weighted DM (`PW-DM`) and equal-weight DM (`EW-DM`).
Returns out-of-sample calibration, mean information, combined score, and per-fold weight
stability diagnostics.
"""
function cooke_cross_validate(seeds::AbstractVector{SeedQuestion},
                              experts::AbstractVector{ExpertAssessment};
                              overshoot::Real=0.10,
                              alpha_grid::Union{Symbol,AbstractVector{<:Real}}=:auto,
                              item_weights::Bool=false,
                              power::Real=1.0)
    M = length(seeds)
    E = length(experts)
    M >= 2 ||
        throw(ArgumentError("cooke_cross_validate requires at least 2 seed questions"))
    full = cooke_classical_model(seeds, experts; overshoot, alpha_grid, item_weights, power)
    probs = full.probs
    r = length(probs)
    p_bins = _bin_probabilities(probs)
    K = r + 1

    fold_alphas = Vector{Float64}(undef, M)
    fold_weights = Matrix{Float64}(undef, M, E)
    pw_oos_q = Matrix{Float64}(undef, M, r)
    ew_oos_q = Matrix{Float64}(undef, M, r)
    pw_bins = Vector{Int}(undef, M)
    ew_bins = Vector{Int}(undef, M)
    pw_counts = zeros(Int, K)
    ew_counts = zeros(Int, K)
    pw_info_sum = 0.0
    ew_info_sum = 0.0

    for m in 1:M
        train_idx = Int[i for i in 1:M if i != m]
        train_seeds = seeds[train_idx]
        s_m = seeds[m]
        L_m, U_m = full.seed_intrinsic_ranges[m]
        held_target = [TargetQuestion(s_m.name; intrinsic_low=L_m, intrinsic_high=U_m,
                                      support_low=s_m.support_low,
                                      support_high=s_m.support_high, scale=s_m.scale)]
        train_experts = ExpertAssessment[ExpertAssessment(e.expert,
                                                          e.seed_quantiles[train_idx, :],
                                                          e.seed_quantiles[m:m, :];
                                                          probs=e.probs) for e in experts]
        fit_m = cooke_classical_model(train_seeds, train_experts; targets=held_target,
                                      overshoot, alpha_grid, item_weights, power)
        fold_alphas[m] = fit_m.alpha_star
        fold_weights[m, :] .= fit_m.global_weights
        q_pw = vec(fit_m.dm_target_quantiles[1, :])
        q_ew = vec(fit_m.ew_target_quantiles[1, :])
        pw_oos_q[m, :] .= q_pw
        ew_oos_q[m, :] .= q_ew

        b_pw = _realization_bin(s_m.realization, q_pw)
        b_ew = _realization_bin(s_m.realization, q_ew)
        pw_bins[m] = b_pw
        ew_bins[m] = b_ew
        pw_counts[b_pw] += 1
        ew_counts[b_ew] += 1
        pw_info_sum += cooke_information_score(q_pw, L_m, U_m, probs; scale=s_m.scale)
        ew_info_sum += cooke_information_score(q_ew, L_m, U_m, probs; scale=s_m.scale)
    end

    pw_cal = cooke_calibration_score(pw_counts ./ M, p_bins, M; power)
    ew_cal = cooke_calibration_score(ew_counts ./ M, p_bins, M; power)
    pw_info = pw_info_sum / M
    ew_info = ew_info_sum / M

    return CookeCrossValidation(full.seed_names, full.experts, probs, pw_cal, pw_info,
                                pw_cal * pw_info, ew_cal, ew_info, ew_cal * ew_info,
                                fold_alphas, fold_weights, pw_oos_q, ew_oos_q, pw_bins,
                                ew_bins)
end
