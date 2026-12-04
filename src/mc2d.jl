# Two-dimensional (second-order) Monte Carlo risk analysis engine matching CRAN `mc2d`
# (Pouillot & Delignette-Muller 2010, *Int. J. Food Microbiol.* 142:330-340), separating
# aleatory variability (V, dim 1) from epistemic uncertainty (U, dim 2) with Iman-Conover
# (1982) rank correlation, Latin Hypercube Sampling, truncation, probability trees,
# ECDF uncertainty envelopes, exceedance probabilities, and V/U tornado sensitivity.

# ==============================================================================
# 1. MCNode Core Type, Accessors & Dimension/Type Promotion
# ==============================================================================

const _VALID_MC_TYPES = (:zero, :V, :U, :VU)

"""
    MCNode{T<:Real}(data::Array{T,3}, type::Symbol)

Immutable two-dimensional Monte Carlo array node matching CRAN `mc2d::mcnode`.

Stores a 3D array `data` of shape `(nsv, nsu, nvariates)` whose dimensions represent:
1. **Variability (`V`)**: aleatory replicates (`nsv`; `1` for `:zero` and `:U` nodes).
2. **Uncertainty (`U`)**: epistemic replicates (`nsu`; `1` for `:zero` and `:V` nodes).
3. **Variates**: multivariate components (`nvariates`, usually `1`).

Node `type` is one of `:zero`, `:V`, `:U`, or `:VU`. Construct nodes with [`mc_data`](@ref),
[`mc_stoc`](@ref), [`mc_probtree`](@ref), [`mc_apply`](@ref), or standard arithmetic
operators (`+`, `-`, `*`, `/`, `^`, `min`, `max`, `log`, `exp`, `sqrt`, `abs`, `clamp`).
"""
struct MCNode{T <: Real}
    data::Array{T, 3}
    type::Symbol

    function MCNode{T}(data::AbstractArray{<:Real, 3}, type::Symbol) where {T <: Real}
        type in _VALID_MC_TYPES ||
            throw(ArgumentError("MCNode type must be one of $_VALID_MC_TYPES, got :$type"))
        nsv, nsu, nv = size(data)
        (nsv >= 1 && nsu >= 1 && nv >= 1) ||
            throw(ArgumentError("MCNode dimensions must all be >= 1, got ($nsv, $nsu, $nv)"))
        if type === :zero && (nsv != 1 || nsu != 1)
            throw(ArgumentError(":zero MCNode must have nsv == 1 and nsu == 1, got ($nsv, $nsu, $nv)"))
        elseif type === :V && nsu != 1
            throw(ArgumentError(":V MCNode must have nsu == 1, got ($nsv, $nsu, $nv)"))
        elseif type === :U && nsv != 1
            throw(ArgumentError(":U MCNode must have nsv == 1, got ($nsv, $nsu, $nv)"))
        end
        arr = Array{T, 3}(undef, nsv, nsu, nv)
        @inbounds for i in eachindex(arr)
            arr[i] = T(data[i])
        end
        return new{T}(arr, type)
    end
end

function MCNode(data::AbstractArray{T, 3}, type::Symbol) where {T <: Real}
    return MCNode{T}(data, type)
end

"""
    mc_type(node::MCNode) -> Symbol

Return the two-dimensional Monte Carlo classification of `node` (`:zero`, `:V`, `:U`, or
`:VU`).
"""
mc_type(n::MCNode) = n.type

"""
    mc_dims(node::MCNode) -> Tuple{Int,Int,Int}

Return the `(nsv, nsu, nvariates)` dimensions of `node`.
"""
mc_dims(n::MCNode) = size(n.data)

"""
    ndvar(node::MCNode) -> Int
    ndvar(model::MCModel) -> Int

Return the number of aleatory variability replicates (`nsv`, dimension 1).
"""
ndvar(n::MCNode) = size(n.data, 1)

"""
    ndunc(node::MCNode) -> Int
    ndunc(model::MCModel) -> Int

Return the number of epistemic uncertainty replicates (`nsu`, dimension 2).
"""
ndunc(n::MCNode) = size(n.data, 2)

"""
    nvariates(node::MCNode) -> Int

Return the number of variate components (`nvariates`, dimension 3) of `node`.
"""
nvariates(n::MCNode) = size(n.data, 3)

Base.size(n::MCNode) = size(n.data)
Base.size(n::MCNode, d::Integer) = size(n.data, d)
Base.length(n::MCNode) = length(n.data)
Base.eltype(::Type{MCNode{T}}) where {T} = T
Base.eltype(n::MCNode{T}) where {T} = T
Base.getindex(n::MCNode, I...) = getindex(n.data, I...)
Base.:(==)(a::MCNode, b::MCNode) = (a.type === b.type && a.data == b.data)

function _combine_mc_types(types::AbstractVector{Symbol})
    has_v = false
    has_u = false
    for t in types
        if t === :V || t === :VU
            has_v = true
        end
        if t === :U || t === :VU
            has_u = true
        end
    end
    if has_v && has_u
        return :VU
    elseif has_v
        return :V
    elseif has_u
        return :U
    else
        return :zero
    end
end

function _promote_mc_shapes(nodes::AbstractVector{<:MCNode})
    nsv = 1
    nsu = 1
    nv = 1
    types = Symbol[]
    for n in nodes
        push!(types, n.type)
        sv, su, s3 = size(n.data)
        if sv > 1
            if nsv == 1
                nsv = sv
            elseif nsv != sv
                throw(DimensionMismatch("incompatible variability dimensions ($nsv vs $sv)"))
            end
        end
        if su > 1
            if nsu == 1
                nsu = su
            elseif nsu != su
                throw(DimensionMismatch("incompatible uncertainty dimensions ($nsu vs $su)"))
            end
        end
        if s3 > 1
            if nv == 1
                nv = s3
            elseif nv != s3
                throw(DimensionMismatch("incompatible nvariates dimensions ($nv vs $s3)"))
            end
        end
    end
    return _combine_mc_types(types), nsv, nsu, nv
end

@inline function _mc_elem(n::MCNode, i::Int, j::Int, k::Int)
    sv, su, s3 = size(n.data)
    @inbounds return n.data[sv == 1 ? 1 : i, su == 1 ? 1 : j, s3 == 1 ? 1 : k]
end

@inline _mc_elem(x::Real, ::Int, ::Int, ::Int) = x

# ==============================================================================
# 2. Node Construction: mc_data, mc_stoc, mc_probtree, mc_apply & Arithmetic
# ==============================================================================

"""
    mc_data(val; type=:zero, nsv=1, nsu=1, nvariates=1) -> MCNode

Construct a deterministic or empirically supplied [`MCNode`](@ref) of type `:zero`, `:V`,
`:U`, or `:VU` from a scalar, vector, matrix, or 3D array (matching CRAN `mc2d::mcdata`).
"""
function mc_data(
        val::Real;
        type::Symbol = :zero,
        nsv::Integer = 1,
        nsu::Integer = 1,
        nvariates::Integer = 1
    )
    type in _VALID_MC_TYPES ||
        throw(ArgumentError("type must be one of $_VALID_MC_TYPES, got :$type"))
    sv = (type === :zero || type === :U) ? 1 : Int(nsv)
    su = (type === :zero || type === :V) ? 1 : Int(nsu)
    nv = Int(nvariates)
    (sv >= 1 && su >= 1 && nv >= 1) ||
        throw(ArgumentError("nsv, nsu, and nvariates must all be >= 1"))
    return MCNode(fill(val, sv, su, nv), type)
end

function mc_data(
        val::AbstractVector{<:Real};
        type::Symbol = :zero,
        nsv::Integer = 1,
        nsu::Integer = 1,
        nvariates::Integer = 1
    )
    type in _VALID_MC_TYPES ||
        throw(ArgumentError("type must be one of $_VALID_MC_TYPES, got :$type"))
    isempty(val) && throw(ArgumentError("val must be non-empty"))
    n = length(val)
    sv = Int(nsv)
    su = Int(nsu)
    nv = Int(nvariates)
    if type === :zero
        arr = reshape(collect(val), 1, 1, n)
        return MCNode(arr, :zero)
    elseif type === :V
        sv_eff = (sv == 1 && nv == 1) ? n : sv
        sv_eff * nv == n ||
            throw(DimensionMismatch("vector length $n does not match (:V) shape ($sv_eff, 1, $nv)"))
        return MCNode(reshape(collect(val), sv_eff, 1, nv), :V)
    elseif type === :U
        su_eff = (su == 1 && nv == 1) ? n : su
        su_eff * nv == n ||
            throw(DimensionMismatch("vector length $n does not match (:U) shape (1, $su_eff, $nv)"))
        return MCNode(reshape(collect(val), 1, su_eff, nv), :U)
    else
        sv * su * nv == n ||
            throw(DimensionMismatch("vector length $n does not match (:VU) shape ($sv, $su, $nv)"))
        return MCNode(reshape(collect(val), sv, su, nv), :VU)
    end
end

function mc_data(
        val::AbstractMatrix{<:Real};
        type::Symbol = :VU,
        nsv::Integer = 1,
        nsu::Integer = 1,
        nvariates::Integer = 1
    )
    type in _VALID_MC_TYPES ||
        throw(ArgumentError("type must be one of $_VALID_MC_TYPES, got :$type"))
    r, c = size(val)
    if type === :VU
        return MCNode(reshape(collect(val), r, c, 1), :VU)
    elseif type === :V
        return MCNode(reshape(collect(val), r, 1, c), :V)
    elseif type === :U
        return MCNode(reshape(collect(val), 1, r, c), :U)
    else
        (r == 1 && c == 1) ||
            throw(DimensionMismatch(":zero MCNode requires 1x1 matrix, got $(size(val))"))
        return MCNode(reshape(collect(val), 1, 1, 1), :zero)
    end
end

function mc_data(
        val::AbstractArray{<:Real, 3};
        type::Symbol = :VU,
        nsv::Integer = 1,
        nsu::Integer = 1,
        nvariates::Integer = 1
    )
    return MCNode(copy(val), type)
end

function _draw_from_dist_u(
        d::Distributions.UnivariateDistribution, u::Float64,
        rtrunc::Bool, linf::Float64, lsup::Float64
    )
    if !rtrunc
        return Float64(Distributions.quantile(d, clamp(u, 1.0e-15, 1.0 - 1.0e-15)))
    end
    linf < lsup ||
        throw(ArgumentError("truncation bounds must satisfy linf < lsup, got [$linf, $lsup]"))
    p_lo = if !isfinite(linf)
        0.0
    elseif d isa Distributions.DiscreteUnivariateDistribution
        clamp(
            Float64(Distributions.cdf(d, linf)) - Float64(Distributions.pdf(d, linf)),
            0.0, 1.0
        )
    else
        clamp(Float64(Distributions.cdf(d, linf)), 0.0, 1.0)
    end
    p_hi = !isfinite(lsup) ? 1.0 : clamp(Float64(Distributions.cdf(d, lsup)), 0.0, 1.0)
    p_hi > p_lo ||
        throw(ArgumentError("truncation interval [$linf, $lsup] has zero probability mass under $d"))
    p = p_lo + clamp(u, 1.0e-15, 1.0 - 1.0e-15) * (p_hi - p_lo)
    val = Float64(Distributions.quantile(d, clamp(p, 1.0e-15, 1.0 - 1.0e-15)))
    return clamp(val, linf, lsup)
end

function _lhs_uniforms(rng::AbstractRNG, n::Int)
    perm = randperm(rng, n)
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        out[i] = (perm[i] - 1.0 + clamp(rand(rng), 1.0e-12, 1.0 - 1.0e-12)) / n
    end
    return out
end

function _fill_slice_from_dist!(
        out::Array{Float64, 3},
        d::Distributions.UnivariateDistribution,
        type::Symbol, j::Int, k::Int, nsv::Int, nsu::Int,
        lhs::Bool, rtrunc::Bool, linf::Float64, lsup::Float64,
        rng::AbstractRNG
    )
    if type === :V || type === :VU
        if lhs
            us = _lhs_uniforms(rng, nsv)
            @inbounds for i in 1:nsv
                out[i, j, k] = _draw_from_dist_u(d, us[i], rtrunc, linf, lsup)
            end
        elseif rtrunc
            @inbounds for i in 1:nsv
                out[i, j, k] = _draw_from_dist_u(d, rand(rng), true, linf, lsup)
            end
        else
            @inbounds for i in 1:nsv
                out[i, j, k] = Float64(rand(rng, d))
            end
        end
    elseif type === :U
        if lhs
            us = _lhs_uniforms(rng, nsu)
            @inbounds for u_idx in 1:nsu
                out[1, u_idx, k] = _draw_from_dist_u(d, us[u_idx], rtrunc, linf, lsup)
            end
        elseif rtrunc
            @inbounds for u_idx in 1:nsu
                out[1, u_idx, k] = _draw_from_dist_u(d, rand(rng), true, linf, lsup)
            end
        else
            @inbounds for u_idx in 1:nsu
                out[1, u_idx, k] = Float64(rand(rng, d))
            end
        end
    else
        # :zero
        out[1, 1, k] = rtrunc ? _draw_from_dist_u(d, rand(rng), true, linf, lsup) :
            Float64(rand(rng, d))
    end
    return nothing
end

"""
    mc_stoc(dist_or_ctor, type=:V, args...; nsv=nothing, nsu=nothing, nvariates=nothing,
            lhs=false, rtrunc=false, linf=-Inf, lsup=Inf,
            rng=Xoshiro(1)) -> MCNode{Float64}

Sample a stochastic [`MCNode`](@ref) of type `:V`, `:U`, `:VU`, or `:zero`, matching CRAN
`mc2d::mcstoc`.

Supports two calling forms:
1. **Distribution instance**: pass any `Distributions.UnivariateDistribution`,
   [`FittedElicitation`](@ref), [`LinearPool`](@ref), [`LogarithmicPool`](@ref), or
   [`MedianPool`](@ref) (with no trailing `args`).
2. **Hierarchical constructor**: pass any distribution constructor or callable `ctor`
   (e.g. `Normal`, `PERT`, `LogNormal`, `Poisson`) followed by scalar and/or [`MCNode`](@ref)
   parameter arguments `args...`, automatically propagating shapes across `(nsv, nsu,
   nvariates)` (e.g. `mc_stoc(Normal, :VU, mu_U, sd_U; nsv=500)`).

Options:
- `nsv`, `nsu`, `nvariates`: dimensions (defaulting to `1001`, `101`, `1` when not inferred
  from `MCNode` arguments).
- `lhs = true`: Latin Hypercube Sampling (stratified quantiles per variability or
  uncertainty slice).
- `rtrunc = true, linf = ..., lsup = ...`: exact inverse-CDF truncation to `[linf, lsup]`.
- `rng`: deterministic random number generator (default `Xoshiro(1)`).
"""
function mc_stoc(
        dist_or_ctor,
        type::Symbol = :V,
        args...;
        nsv::Union{Nothing, Integer} = nothing,
        nsu::Union{Nothing, Integer} = nothing,
        nvariates::Union{Nothing, Integer} = nothing,
        lhs::Bool = false,
        rtrunc::Bool = false,
        linf::Real = -Inf,
        lsup::Real = Inf,
        rng::AbstractRNG = Xoshiro(1)
    )
    type in _VALID_MC_TYPES ||
        throw(ArgumentError("type must be one of $_VALID_MC_TYPES, got :$type"))
    lo_t = Float64(linf)
    hi_t = Float64(lsup)
    if rtrunc && !(!isnan(lo_t) && !isnan(hi_t) && lo_t < hi_t)
        throw(ArgumentError("truncation bounds must satisfy linf < lsup, got [$linf, $lsup]"))
    end

    # Form 1: direct distribution or FittedElicitation instance
    if dist_or_ctor isa Distributions.UnivariateDistribution ||
            dist_or_ctor isa FittedElicitation
        isempty(args) ||
            throw(ArgumentError("extra parameter args are only allowed when passing a distribution constructor, not an instance $(typeof(dist_or_ctor))"))
        d = _unwrap_dist(dist_or_ctor)
        sv = (type === :zero || type === :U) ? 1 : (nsv === nothing ? 1001 : Int(nsv))
        su = (type === :zero || type === :V) ? 1 : (nsu === nothing ? 101 : Int(nsu))
        nv = nvariates === nothing ? 1 : Int(nvariates)
        (sv >= 1 && su >= 1 && nv >= 1) ||
            throw(ArgumentError("nsv, nsu, and nvariates must be >= 1"))
        out = Array{Float64, 3}(undef, sv, su, nv)
        if type === :VU
            for k in 1:nv, j in 1:su
                _fill_slice_from_dist!(
                    out, d, :VU, j, k, sv, su, lhs, rtrunc, lo_t, hi_t,
                    rng
                )
            end
        else
            for k in 1:nv
                _fill_slice_from_dist!(
                    out, d, type, 1, k, sv, su, lhs, rtrunc, lo_t, hi_t,
                    rng
                )
            end
        end
        return MCNode{Float64}(out, type)
    end

    # Form 2: distribution constructor / callable with scalar and/or MCNode arguments
    mc_args = MCNode[a for a in args if a isa MCNode]
    arg_sv = 1
    arg_su = 1
    arg_nv = 1
    if !isempty(mc_args)
        _, arg_sv, arg_su, arg_nv = _promote_mc_shapes(mc_args)
    end

    if (type === :zero || type === :U) && arg_sv > 1
        throw(ArgumentError(":$type node cannot depend on variability (:V/:VU) arguments"))
    end
    if (type === :zero || type === :V) && arg_su > 1
        throw(ArgumentError(":$type node cannot depend on uncertainty (:U/:VU) arguments"))
    end

    sv = if type === :zero || type === :U
        1
    elseif nsv !== nothing
        sv_req = Int(nsv)
        (arg_sv == 1 || arg_sv == sv_req) ||
            throw(DimensionMismatch("nsv=$sv_req incompatible with argument variability dimension $arg_sv"))
        sv_req
    else
        arg_sv > 1 ? arg_sv : 1001
    end

    su = if type === :zero || type === :V
        1
    elseif nsu !== nothing
        su_req = Int(nsu)
        (arg_su == 1 || arg_su == su_req) ||
            throw(DimensionMismatch("nsu=$su_req incompatible with argument uncertainty dimension $arg_su"))
        su_req
    else
        arg_su > 1 ? arg_su : 101
    end

    nv = if nvariates !== nothing
        nv_req = Int(nvariates)
        (arg_nv == 1 || arg_nv == nv_req) ||
            throw(DimensionMismatch("nvariates=$nv_req incompatible with argument nvariates $arg_nv"))
        nv_req
    else
        arg_nv
    end
    (sv >= 1 && su >= 1 && nv >= 1) ||
        throw(ArgumentError("nsv, nsu, and nvariates must be >= 1"))

    out = Array{Float64, 3}(undef, sv, su, nv)
    # Fast path: parameters do not vary along the sampling axis
    if (type === :VU || type === :V) && arg_sv == 1
        for k in 1:nv, j in 1:su
            p_tuple = ntuple(m -> _mc_elem(args[m], 1, j, k), length(args))
            d_jk = _unwrap_dist(dist_or_ctor(p_tuple...))
            _fill_slice_from_dist!(
                out, d_jk, type, j, k, sv, su, lhs, rtrunc, lo_t, hi_t,
                rng
            )
        end
        return MCNode{Float64}(out, type)
    elseif type === :U && arg_su == 1
        for k in 1:nv
            p_tuple = ntuple(m -> _mc_elem(args[m], 1, 1, k), length(args))
            d_k = _unwrap_dist(dist_or_ctor(p_tuple...))
            _fill_slice_from_dist!(out, d_k, :U, 1, k, sv, su, lhs, rtrunc, lo_t, hi_t, rng)
        end
        return MCNode{Float64}(out, type)
    end

    # General elementwise path (parameters vary along the active sampling axis)
    for k in 1:nv
        if type === :U
            us = lhs ? _lhs_uniforms(rng, su) : Float64[]
            for j in 1:su
                p_tuple = ntuple(m -> _mc_elem(args[m], 1, j, k), length(args))
                d_cell = _unwrap_dist(dist_or_ctor(p_tuple...))
                out[1, j, k] = if lhs
                    _draw_from_dist_u(d_cell, us[j], rtrunc, lo_t, hi_t)
                elseif rtrunc
                    _draw_from_dist_u(d_cell, rand(rng), true, lo_t, hi_t)
                else
                    Float64(rand(rng, d_cell))
                end
            end
        else
            for j in 1:su
                us = lhs ? _lhs_uniforms(rng, sv) : Float64[]
                for i in 1:sv
                    p_tuple = ntuple(m -> _mc_elem(args[m], i, j, k), length(args))
                    d_cell = _unwrap_dist(dist_or_ctor(p_tuple...))
                    out[i, j, k] = if lhs
                        _draw_from_dist_u(d_cell, us[i], rtrunc, lo_t, hi_t)
                    elseif rtrunc
                        _draw_from_dist_u(d_cell, rand(rng), true, lo_t, hi_t)
                    else
                        Float64(rand(rng, d_cell))
                    end
                end
            end
        end
    end
    return MCNode{Float64}(out, type)
end

"""
    mc_probtree(weights, branches; type=nothing, nsv=nothing, nsu=nothing,
                rng=Xoshiro(1)) -> MCNode{Float64}

Hierarchical probability-tree / mixture node selecting among `branches` with nonnegative
`weights` (scalars and/or [`MCNode`](@ref)s), matching CRAN `mc2d::mcprobtree`.

Each `(v, u, variate)` cell normalises the branch weights at that cell and draws a branch
index according to those probabilities.
"""
function mc_probtree(
        weights::AbstractVector,
        branches::AbstractVector;
        type::Union{Nothing, Symbol} = nothing,
        nsv::Union{Nothing, Integer} = nothing,
        nsu::Union{Nothing, Integer} = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )
    nb = length(branches)
    nb >= 1 || throw(ArgumentError("mc_probtree requires at least 1 branch"))
    length(weights) == nb ||
        throw(ArgumentError("weights length ($(length(weights))) must equal branches length ($nb)"))

    all_nodes = MCNode[]
    for w in weights
        w isa MCNode && push!(all_nodes, w)
    end
    for b in branches
        b isa MCNode && push!(all_nodes, b)
    end

    inferred_type, inf_sv, inf_su, inf_nv = isempty(all_nodes) ? (:zero, 1, 1, 1) :
        _promote_mc_shapes(all_nodes)
    out_type = type === nothing ? inferred_type : type
    out_type in _VALID_MC_TYPES ||
        throw(ArgumentError("type must be one of $_VALID_MC_TYPES, got :$out_type"))

    sv = if out_type === :zero || out_type === :U
        inf_sv == 1 ||
            throw(ArgumentError(":$out_type mc_probtree cannot contain variability nodes"))
        1
    elseif nsv !== nothing
        sv_req = Int(nsv)
        (inf_sv == 1 || inf_sv == sv_req) ||
            throw(DimensionMismatch("nsv=$sv_req incompatible with branch/weight variability dimension $inf_sv"))
        sv_req
    else
        inf_sv
    end

    su = if out_type === :zero || out_type === :V
        inf_su == 1 ||
            throw(ArgumentError(":$out_type mc_probtree cannot contain uncertainty nodes"))
        1
    elseif nsu !== nothing
        su_req = Int(nsu)
        (inf_su == 1 || inf_su == su_req) ||
            throw(DimensionMismatch("nsu=$su_req incompatible with branch/weight uncertainty dimension $inf_su"))
        su_req
    else
        inf_su
    end

    out = Array{Float64, 3}(undef, sv, su, inf_nv)
    w_buf = Vector{Float64}(undef, nb)
    for k in 1:inf_nv, j in 1:su, i in 1:sv
        w_sum = 0.0
        for b in 1:nb
            wb = Float64(_mc_elem(weights[b], i, j, k))
            (isfinite(wb) && wb >= 0.0) ||
                throw(ArgumentError("mc_probtree weights must be finite and nonnegative, got $wb"))
            w_buf[b] = wb
            w_sum += wb
        end
        w_sum > 0.0 ||
            throw(ArgumentError("mc_probtree branch weights must sum to > 0 at cell ($i, $j, $k)"))
        u = rand(rng) * w_sum
        cum = 0.0
        chosen = nb
        for b in 1:nb
            cum += w_buf[b]
            if u <= cum
                chosen = b
                break
            end
        end
        out[i, j, k] = Float64(_mc_elem(branches[chosen], i, j, k))
    end
    return MCNode{Float64}(out, out_type)
end

"""
    mc_apply(f, args...) -> MCNode

Apply callable `f` elementwise across one or more [`MCNode`](@ref)s (and optional `Real`
scalars) with exact `mc2d` node-type and dimension promotion (`:zero ∘ :V -> :V`,
`:V ∘ :U -> :VU`, `:V ∘ :VU -> :VU`, `:U ∘ :VU -> :VU`).
"""
function mc_apply(f, args...)
    mc_args = MCNode[a for a in args if a isa MCNode]
    isempty(mc_args) &&
        throw(ArgumentError("mc_apply requires at least one MCNode argument"))
    out_type, nsv, nsu, nv = _promote_mc_shapes(mc_args)
    nargs = length(args)
    v1 = f(ntuple(m -> _mc_elem(args[m], 1, 1, 1), nargs)...)
    T = typeof(v1)
    out = Array{T, 3}(undef, nsv, nsu, nv)
    @inbounds for k in 1:nv, j in 1:nsu, i in 1:nsv
        out[i, j, k] = f(ntuple(m -> _mc_elem(args[m], i, j, k), nargs)...)
    end
    return MCNode{T}(out, out_type)
end

# Base arithmetic & elementary functions on MCNode
for op in (:+, :-, :*, :/, :^, :min, :max)
    @eval begin
        Base.$op(a::MCNode, b::MCNode) = mc_apply(Base.$op, a, b)
        Base.$op(a::MCNode, b::Real) = mc_apply(Base.$op, a, b)
        Base.$op(a::Real, b::MCNode) = mc_apply(Base.$op, a, b)
    end
end

for uop in (:-, :log, :exp, :sqrt, :abs)
    @eval Base.$uop(a::MCNode) = mc_apply(Base.$uop, a)
end

function Base.clamp(a::MCNode, lo::Real, hi::Real)
    return mc_apply(
        let lo = lo, hi = hi
            x -> clamp(x, lo, hi)
        end, a
    )
end

# ==============================================================================
# 3. Iman & Conover (1982) Rank Correlation (cor_nodes / mc2d::cornode)
# ==============================================================================

function _iman_conover_reorder!(
        cols::Matrix{Float64}, P::AbstractMatrix{Float64},
        rng::AbstractRNG
    )
    # cols has shape (N, k); reorders each column in place preserving exact marginals
    N, k = size(cols)
    scores = Float64[Float64(Distributions.quantile(Normal(), i / (N + 1.0))) for i in 1:N]
    M = Matrix{Float64}(undef, N, k)
    for j in 1:k
        perm = randperm(rng, N)
        @inbounds for i in 1:N
            M[i, j] = scores[perm[i]]
        end
    end
    # Exact sample correlation whitening: M* = M * (Q^{-1})' * P' has exact cor(M*) == P*P'
    T_cov = (M' * M) ./ N
    sds = Float64[sqrt(max(T_cov[j, j], 1.0e-15)) for j in 1:k]
    T_cor = Matrix{Float64}(undef, k, k)
    for a in 1:k, b in 1:k
        T_cor[a, b] = T_cov[a, b] / (sds[a] * sds[b])
    end
    Q = cholesky(Symmetric(T_cor)).L
    M_star = (P * (Q \ M'))'

    x_sorted = Vector{Float64}(undef, N)
    for j in 1:k
        @inbounds for i in 1:N
            x_sorted[i] = cols[i, j]
        end
        sort!(x_sorted)
        ord = sortperm(@view M_star[:, j])
        @inbounds for r in 1:N
            cols[ord[r], j] = x_sorted[r]
        end
    end
    return nothing
end

"""
    cor_nodes(nodes::MCNode...; target, method=:spearman,
              rng=Xoshiro(1)) -> Tuple{Vararg{MCNode}}

Induce a target rank or linear correlation structure across `k >= 2` [`MCNode`](@ref)s via
Iman & Conover (1982) normal-scores Cholesky reordering (matching CRAN `mc2d::cornode`).

- Preserves every node's exact marginal multiset bit-for-bit (`sort(new) == sort(old)`).
- `target`: scalar `ρ ∈ (-1, 1)` for `k = 2` nodes, or a symmetric positive-definite
  `k × k` correlation matrix with unit diagonal.
- `method`: `:spearman` (default, using the exact `2 * sin(π * ρ / 6)` normal-scores
  correlation mapping) or `:pearson`.
- All input nodes must share the same `mc_type` (`:V`, `:U`, or `:VU`) and dimensions; for
  `:VU` nodes, reordering is applied independently within each uncertainty replicate.
"""
function cor_nodes(
        nodes::MCNode...;
        target::Union{Real, AbstractMatrix{<:Real}},
        method::Symbol = :spearman,
        rng::AbstractRNG = Xoshiro(1)
    )
    k = length(nodes)
    k >= 2 || throw(ArgumentError("cor_nodes requires at least 2 MCNodes, got $k"))
    method in (:spearman, :pearson) ||
        throw(ArgumentError("method must be :spearman or :pearson, got :$method"))

    t0 = nodes[1].type
    t0 === :zero && throw(ArgumentError("cor_nodes cannot correlate :zero nodes"))
    dims0 = size(nodes[1].data)
    for n in nodes
        n.type === t0 ||
            throw(ArgumentError("all nodes in cor_nodes must have the same mc_type (:$t0 vs :$(n.type))"))
        size(n.data) == dims0 ||
            throw(DimensionMismatch("all nodes in cor_nodes must have matching dims ($dims0 vs $(size(n.data)))"))
    end

    C = if target isa Real
        k == 2 ||
            throw(ArgumentError("scalar target correlation requires exactly 2 nodes, got $k"))
        ρ = Float64(target)
        (isfinite(ρ) && -1.0 < ρ < 1.0) ||
            throw(ArgumentError("target correlation must lie strictly in (-1, 1), got $target"))
        Float64[1.0 ρ; ρ 1.0]
    else
        size(target) == (k, k) ||
            throw(DimensionMismatch("target correlation matrix must be $k×$k, got $(size(target))"))
        Cm = Matrix{Float64}(target)
        all(isfinite, Cm) ||
            throw(ArgumentError("target correlation matrix must be finite"))
        isapprox(Cm, Cm'; atol = 1.0e-10) ||
            throw(ArgumentError("target correlation matrix must be symmetric"))
        for i in 1:k
            isapprox(Cm[i, i], 1.0; atol = 1.0e-10) ||
                throw(ArgumentError("target correlation matrix diagonal entries must equal 1"))
            Cm[i, i] = 1.0
        end
        Cm
    end

    R = copy(C)
    if method === :spearman
        for i in 1:k, j in 1:k
            if i != j
                R[i, j] = 2.0 * sin(π * C[i, j] / 6.0)
            end
        end
    end
    F = cholesky(Symmetric(R); check = false)
    if !issuccess(F)
        F = cholesky(Symmetric(C); check = false)
        issuccess(F) ||
            throw(ArgumentError("target correlation matrix must be positive definite"))
    end
    P = F.L

    nsv, nsu, nv = dims0
    N = t0 === :U ? nsu : nsv
    N > k ||
        throw(ArgumentError("sample size along correlated dimension ($N) must exceed number of nodes ($k)"))

    out_arrays = [copy(Float64.(n.data)) for n in nodes]
    cols = Matrix{Float64}(undef, N, k)

    if t0 === :U
        for v in 1:nv
            for j in 1:k, u in 1:nsu
                cols[u, j] = out_arrays[j][1, u, v]
            end
            _iman_conover_reorder!(cols, P, rng)
            for j in 1:k, u in 1:nsu
                out_arrays[j][1, u, v] = cols[u, j]
            end
        end
    else
        # :V (nsu == 1) or :VU (independent per uncertainty replicate u)
        for v in 1:nv, u in 1:nsu
            for j in 1:k, i in 1:nsv
                cols[i, j] = out_arrays[j][i, u, v]
            end
            _iman_conover_reorder!(cols, P, rng)
            for j in 1:k, i in 1:nsv
                out_arrays[j][i, u, v] = cols[i, j]
            end
        end
    end

    return ntuple(j -> MCNode{Float64}(out_arrays[j], t0), k)
end

# ==============================================================================
# 4. MCModel Container, 2D Summaries, ECDF Envelopes & Exceedance Probabilities
# ==============================================================================

"""
    MCModel(pairs::Pair...)
    MCModel(; kwargs...)

Ordered, named collection of compatible [`MCNode`](@ref)s forming a two-dimensional Monte
Carlo risk model (matching CRAN `mc2d::mc`).

Supports `model[:name]`, `keys(model)`, `haskey(model, :name)`, `ndvar(model)`,
`ndunc(model)`, `Tables.rows(model)`, [`mc_summary`](@ref), [`tornado_variability`](@ref),
[`tornado_uncertainty`](@ref), and [`mc_to_sample_belief`](@ref).
"""
struct MCModel
    names::Vector{Symbol}
    nodes::Vector{MCNode}
    nsv::Int
    nsu::Int

    function MCModel(names::AbstractVector{Symbol}, nodes::AbstractVector{<:MCNode})
        isempty(names) && throw(ArgumentError("MCModel requires at least 1 MCNode"))
        length(names) == length(nodes) ||
            throw(ArgumentError("names length ($(length(names))) must equal nodes length ($(length(nodes)))"))
        allunique(names) || throw(ArgumentError("MCModel node names must be distinct"))
        nsv = 1
        nsu = 1
        for n in nodes
            sv, su, _ = size(n.data)
            if sv > 1
                if nsv == 1
                    nsv = sv
                elseif nsv != sv
                    throw(DimensionMismatch("incompatible variability dimensions in MCModel ($nsv vs $sv)"))
                end
            end
            if su > 1
                if nsu == 1
                    nsu = su
                elseif nsu != su
                    throw(DimensionMismatch("incompatible uncertainty dimensions in MCModel ($nsu vs $su)"))
                end
            end
        end
        return new(collect(Symbol, names), MCNode[n for n in nodes], nsv, nsu)
    end
end

function MCModel(pairs::Pair...)
    isempty(pairs) &&
        throw(ArgumentError("MCModel requires at least 1 `name => node` pair"))
    ns = Symbol[Symbol(first(p)) for p in pairs]
    nd = MCNode[]
    for p in pairs
        v = last(p)
        v isa MCNode ||
            throw(ArgumentError("MCModel values must be MCNode, got $(typeof(v)) for :$(first(p))"))
        push!(nd, v)
    end
    return MCModel(ns, nd)
end

function MCModel(; kwargs...)
    isempty(kwargs) && throw(ArgumentError("MCModel requires at least 1 named MCNode"))
    ns = Symbol[Symbol(k) for k in keys(kwargs)]
    nd = MCNode[]
    for (k, v) in pairs(kwargs)
        v isa MCNode ||
            throw(ArgumentError("MCModel values must be MCNode, got $(typeof(v)) for :$k"))
        push!(nd, v)
    end
    return MCModel(ns, nd)
end

Base.keys(m::MCModel) = copy(m.names)
Base.length(m::MCModel) = length(m.names)
Base.haskey(m::MCModel, name::Symbol) = name in m.names
ndvar(m::MCModel) = m.nsv
ndunc(m::MCModel) = m.nsu

function Base.getindex(m::MCModel, name::Symbol)
    idx = findfirst(==(name), m.names)
    idx === nothing && throw(KeyError(name))
    return m.nodes[idx]
end

function _validate_lim(lim)
    length(lim) == 2 || throw(ArgumentError("lim must have length 2, got $(length(lim))"))
    l1 = Float64(lim[1])
    l2 = Float64(lim[2])
    (isfinite(l1) && isfinite(l2) && 0.0 <= l1 < l2 <= 1.0) ||
        throw(ArgumentError("lim must satisfy 0 <= lim[1] < lim[2] <= 1, got [$l1, $l2]"))
    return (l1, l2)
end

function _prob_stat_name(p::Float64)
    pct = round(100.0 * p; digits = 4)
    s = isinteger(pct) ? string(Int(pct)) : replace(string(pct), "." => "_")
    return Symbol("q", s)
end

"""
    MCSummary

Two-dimensional Monte Carlo summary of an [`MCNode`](@ref) produced by [`mc_summary`](@ref)
(matching CRAN `mc2d::summary.mc`).

Summarises aleatory variability statistics (`:mean`, `:sd`, and variability quantiles
`probs`) across epistemic uncertainty replicates with `median`, `mean`, and `lim` credible
bounds `(lower, upper)`. Implements `Tables.jl` row access.
"""
struct MCSummary
    name::Symbol
    type::Symbol
    nsv::Int
    nsu::Int
    nvariates::Int
    probs::Vector{Float64}
    lim::Tuple{Float64, Float64}
    stat_names::Vector{Symbol}
    median::Vector{Float64}
    mean::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
end

"""
    mc_summary(node::MCNode; probs=[0.025, 0.25, 0.5, 0.75, 0.975], lim=[0.025, 0.975],
               name=:node, variate=1) -> MCSummary
    mc_summary(model::MCModel; probs=[0.025, 0.25, 0.5, 0.75, 0.975], lim=[0.025, 0.975],
               variate=1) -> Vector{MCSummary}

Summarise variability moments (`mean`, `sd`) and variability quantiles `probs` across
epistemic uncertainty replicates with `median`, `mean`, and `lim` credible bounds (matching
CRAN `mc2d::summary.mc`). Handles `:VU`, `:V`, `:U`, and `:zero` nodes cleanly.
"""
function mc_summary(
        node::MCNode;
        probs::AbstractVector{<:Real} = [0.025, 0.25, 0.5, 0.75, 0.975],
        lim::AbstractVector{<:Real} = [0.025, 0.975],
        name::Union{Symbol, AbstractString} = :node,
        variate::Integer = 1
    )
    ps = Float64[Float64(p) for p in probs]
    all(p -> isfinite(p) && 0.0 <= p <= 1.0, ps) ||
        throw(ArgumentError("probs must lie in [0, 1]"))
    lim_t = _validate_lim(lim)
    vi = Int(variate)
    (1 <= vi <= nvariates(node)) ||
        throw(ArgumentError("variate must lie in 1:$(nvariates(node)), got $variate"))

    nsv, nsu, nv = size(node.data)
    stat_names = vcat(Symbol[:mean, :sd], Symbol[_prob_stat_name(p) for p in ps])
    n_stats = length(stat_names)

    # Compute (n_stats × nsu) matrix of variability statistics per uncertainty replicate
    mat = Matrix{Float64}(undef, n_stats, nsu)
    for u in 1:nsu
        col = Float64[Float64(node.data[i, u, vi]) for i in 1:nsv]
        mat[1, u] = mean(col)
        mat[2, u] = nsv > 1 ? std(col) : 0.0
        for (pi, p) in enumerate(ps)
            mat[2 + pi, u] = nsv > 1 ? Float64(Statistics.quantile(col, p)) : col[1]
        end
    end

    med_v = Vector{Float64}(undef, n_stats)
    mean_v = Vector{Float64}(undef, n_stats)
    lo_v = Vector{Float64}(undef, n_stats)
    hi_v = Vector{Float64}(undef, n_stats)
    for s in 1:n_stats
        row = vec(mat[s, :])
        if nsu == 1
            med_v[s] = row[1]
            mean_v[s] = row[1]
            lo_v[s] = row[1]
            hi_v[s] = row[1]
        else
            med_v[s] = median(row)
            mean_v[s] = mean(row)
            lo_v[s] = Float64(Statistics.quantile(row, lim_t[1]))
            hi_v[s] = Float64(Statistics.quantile(row, lim_t[2]))
        end
    end
    return MCSummary(
        Symbol(name), node.type, nsv, nsu, nv, ps, lim_t, stat_names, med_v,
        mean_v, lo_v, hi_v
    )
end

function mc_summary(
        model::MCModel;
        probs::AbstractVector{<:Real} = [0.025, 0.25, 0.5, 0.75, 0.975],
        lim::AbstractVector{<:Real} = [0.025, 0.975],
        variate::Integer = 1
    )
    return MCSummary[
        mc_summary(model.nodes[i]; probs, lim, name = model.names[i], variate)
            for i in eachindex(model.names)
    ]
end

"""
    mc_ecdf_envelope(node::MCNode; probs=range(0.01, 0.99; length=99),
                     lim=[0.025, 0.975], variate=1) -> NamedTuple

Compute the two-dimensional Monte Carlo ECDF quantile envelope `(; probs, median, mean,
lower, upper)` across epistemic uncertainty replicates at cumulative probability levels
`probs` (the canonical 2D-MC "spaghetti / confidence band" CDF plot data).
"""
function mc_ecdf_envelope(
        node::MCNode;
        probs::AbstractVector{<:Real} = range(0.01, 0.99; length = 99),
        lim::AbstractVector{<:Real} = [0.025, 0.975],
        variate::Integer = 1
    )
    ps = Float64[Float64(p) for p in probs]
    isempty(ps) && throw(ArgumentError("probs must be non-empty"))
    all(p -> isfinite(p) && 0.0 <= p <= 1.0, ps) ||
        throw(ArgumentError("probs must lie in [0, 1]"))
    lim_t = _validate_lim(lim)
    vi = Int(variate)
    (1 <= vi <= nvariates(node)) ||
        throw(ArgumentError("variate must lie in 1:$(nvariates(node)), got $variate"))

    nsv, nsu, _ = size(node.data)
    np = length(ps)
    q_mat = Matrix{Float64}(undef, np, nsu)
    for u in 1:nsu
        col = Float64[Float64(node.data[i, u, vi]) for i in 1:nsv]
        if nsv == 1
            q_mat[:, u] .= col[1]
        else
            sort!(col)
            for (pi, p) in enumerate(ps)
                q_mat[pi, u] = Float64(Statistics.quantile(col, p; sorted = true))
            end
        end
    end

    med_v = Vector{Float64}(undef, np)
    mean_v = Vector{Float64}(undef, np)
    lo_v = Vector{Float64}(undef, np)
    hi_v = Vector{Float64}(undef, np)
    for pi in 1:np
        row = vec(q_mat[pi, :])
        if nsu == 1
            med_v[pi] = row[1]
            mean_v[pi] = row[1]
            lo_v[pi] = row[1]
            hi_v[pi] = row[1]
        else
            med_v[pi] = median(row)
            mean_v[pi] = mean(row)
            lo_v[pi] = Float64(Statistics.quantile(row, lim_t[1]))
            hi_v[pi] = Float64(Statistics.quantile(row, lim_t[2]))
        end
    end
    return (; probs = ps, median = med_v, mean = mean_v, lower = lo_v, upper = hi_v)
end

"""
    mc_prob(node::MCNode, threshold; direction=:gt, lim=[0.025, 0.975],
            variate=1) -> NamedTuple

Estimate the aleatory variability exceedance probability `P(X ∘ threshold)` (where `∘` is
`:gt` `>`, `:ge` `>=`, `:lt` `<`, or `:le` `<=`) together with its epistemic uncertainty
distribution across `1:ndunc(node)`:

Returns `(; threshold, direction, mean, median, lower, upper, draws)`.
"""
function mc_prob(
        node::MCNode, threshold::Real;
        direction::Symbol = :gt,
        lim::AbstractVector{<:Real} = [0.025, 0.975],
        variate::Integer = 1
    )
    direction in (:gt, :ge, :lt, :le) ||
        throw(ArgumentError("direction must be :gt, :ge, :lt, or :le, got :$direction"))
    lim_t = _validate_lim(lim)
    vi = Int(variate)
    (1 <= vi <= nvariates(node)) ||
        throw(ArgumentError("variate must lie in 1:$(nvariates(node)), got $variate"))
    thr = Float64(threshold)
    isfinite(thr) || throw(ArgumentError("threshold must be finite, got $threshold"))

    nsv, nsu, _ = size(node.data)
    draws = Vector{Float64}(undef, nsu)
    for u in 1:nsu
        cnt = 0
        @inbounds for i in 1:nsv
            x = Float64(node.data[i, u, vi])
            hit = if direction === :gt
                x > thr
            elseif direction === :ge
                x >= thr
            elseif direction === :lt
                x < thr
            else
                x <= thr
            end
            hit && (cnt += 1)
        end
        draws[u] = cnt / nsv
    end
    lo = nsu == 1 ? draws[1] : Float64(Statistics.quantile(draws, lim_t[1]))
    hi = nsu == 1 ? draws[1] : Float64(Statistics.quantile(draws, lim_t[2]))
    return (;
        threshold = thr, direction = direction, mean = mean(draws), median = median(draws),
        lower = lo, upper = hi, draws = draws,
    )
end

# ==============================================================================
# 5. Rank Correlations & 2D Tornado Sensitivity (tornado / tornadounc)
# ==============================================================================

function _average_ranks(x::AbstractVector{Float64})
    n = length(x)
    perm = sortperm(x)
    ranks = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && x[perm[j + 1]] == x[perm[i]]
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

function _pearson_cor(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    n >= 2 || return 0.0
    mx = mean(x)
    my = mean(y)
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    @inbounds for i in 1:n
        dx = x[i] - mx
        dy = y[i] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    end
    (sxx > 0.0 && syy > 0.0) || return 0.0
    return clamp(sxy / sqrt(sxx * syy), -1.0, 1.0)
end

function _kendall_tau_b(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    n >= 2 || return 0.0
    conc = 0
    disc = 0
    ties_x = 0
    ties_y = 0
    ties_xy = 0
    @inbounds for i in 1:(n - 1)
        xi = x[i]
        yi = y[i]
        for j in (i + 1):n
            dx = xi - x[j]
            dy = yi - y[j]
            if dx == 0.0 && dy == 0.0
                ties_xy += 1
            elseif dx == 0.0
                ties_x += 1
            elseif dy == 0.0
                ties_y += 1
            elseif (dx > 0.0) == (dy > 0.0)
                conc += 1
            else
                disc += 1
            end
        end
    end
    n0 = div(n * (n - 1), 2)
    denom_x = n0 - ties_x - ties_xy
    denom_y = n0 - ties_y - ties_xy
    (denom_x > 0 && denom_y > 0) || return 0.0
    return clamp((conc - disc) / sqrt(Float64(denom_x) * Float64(denom_y)), -1.0, 1.0)
end

function _cor_pair(x::AbstractVector{Float64}, y::AbstractVector{Float64}, method::Symbol)
    if method === :spearman
        return _pearson_cor(_average_ranks(x), _average_ranks(y))
    elseif method === :pearson
        return _pearson_cor(x, y)
    elseif method === :kendall
        return _kendall_tau_b(x, y)
    else
        throw(ArgumentError("method must be :spearman, :kendall, or :pearson, got :$method"))
    end
end

"""
    TornadoResult

Variability-dimension tornado sensitivity analysis produced by [`tornado_variability`](@ref)
(matching CRAN `mc2d::tornado`), ranking inputs in descending order of `abs(median)`
correlation with `output` along the variability axis (`V`), with epistemic uncertainty
bounds `(lower, upper)` across `1:ndunc`. Implements `Tables.jl` row access.
"""
struct TornadoResult
    output::Symbol
    method::Symbol
    lim::Tuple{Float64, Float64}
    inputs::Vector{Symbol}
    median::Vector{Float64}
    mean::Vector{Float64}
    lower::Vector{Float64}
    upper::Vector{Float64}
    correlations::Matrix{Float64}
end

"""
    tornado_variability(model::MCModel, output::Symbol; inputs=nothing, method=:spearman,
                        lim=[0.025, 0.975]) -> TornadoResult

Compute Spearman, Kendall, or Pearson correlations between each variability-bearing input
(`:V` or `:VU`) and `output` along the variability dimension (`V`), summarised across all
epistemic uncertainty replicates (`U`) with `median`, `mean`, and `lim` credible bounds
(matching CRAN `mc2d::tornado`). Inputs are sorted descending by `abs(median)`.
"""
function tornado_variability(
        model::MCModel,
        output::Symbol;
        inputs::Union{Nothing, AbstractVector{Symbol}} = nothing,
        method::Symbol = :spearman,
        lim::AbstractVector{<:Real} = [0.025, 0.975]
    )
    method in (:spearman, :kendall, :pearson) ||
        throw(ArgumentError("method must be :spearman, :kendall, or :pearson, got :$method"))
    lim_t = _validate_lim(lim)
    haskey(model, output) || throw(KeyError(output))
    out_node = model[output]
    (out_node.type === :V || out_node.type === :VU) && ndvar(out_node) >= 3 ||
        throw(ArgumentError("output :$output must be a :V or :VU node with ndvar >= 3"))

    cand_inputs = if inputs === nothing
        Symbol[
            n
                for n in model.names
                if n !== output && (model[n].type === :V || model[n].type === :VU)
        ]
    else
        for s in inputs
            haskey(model, s) || throw(KeyError(s))
        end
        Symbol[s for s in inputs if model[s].type === :V || model[s].type === :VU]
    end
    isempty(cand_inputs) &&
        throw(ArgumentError("no variability-bearing (:V or :VU) input nodes available for tornado_variability"))

    nsv = model.nsv
    nsu = model.nsu
    ni = length(cand_inputs)
    corr_mat = Matrix{Float64}(undef, ni, nsu)
    x_buf = Vector{Float64}(undef, nsv)
    y_buf = Vector{Float64}(undef, nsv)

    for u in 1:nsu
        ou = ndunc(out_node) == 1 ? 1 : u
        @inbounds for i in 1:nsv
            y_buf[i] = Float64(out_node.data[i, ou, 1])
        end
        for (ii, inp_name) in enumerate(cand_inputs)
            inp_node = model[inp_name]
            iu = ndunc(inp_node) == 1 ? 1 : u
            @inbounds for i in 1:nsv
                x_buf[i] = Float64(inp_node.data[i, iu, 1])
            end
            corr_mat[ii, u] = _cor_pair(x_buf, y_buf, method)
        end
    end

    med_v = Vector{Float64}(undef, ni)
    mean_v = Vector{Float64}(undef, ni)
    lo_v = Vector{Float64}(undef, ni)
    hi_v = Vector{Float64}(undef, ni)
    for ii in 1:ni
        row = vec(corr_mat[ii, :])
        med_v[ii] = median(row)
        mean_v[ii] = mean(row)
        lo_v[ii] = nsu == 1 ? row[1] : Float64(Statistics.quantile(row, lim_t[1]))
        hi_v[ii] = nsu == 1 ? row[1] : Float64(Statistics.quantile(row, lim_t[2]))
    end

    ord = sortperm(abs.(med_v); rev = true)
    return TornadoResult(
        output, method, lim_t, cand_inputs[ord], med_v[ord], mean_v[ord],
        lo_v[ord], hi_v[ord], corr_mat[ord, :]
    )
end

"""
    TornadoUncertaintyResult

Epistemic uncertainty-dimension tornado sensitivity analysis produced by
[`tornado_uncertainty`](@ref) (matching CRAN `mc2d::tornadounc`), quantifying how strongly
each uncertain input (`:U` or `:VU`) drives epistemic uncertainty in the output's mean and
variability quantiles `probs`. Implements `Tables.jl` row access.
"""
struct TornadoUncertaintyResult
    output::Symbol
    method::Symbol
    inputs::Vector{Symbol}
    stat_names::Vector{Symbol}
    probs::Vector{Float64}
    include_mean::Bool
    correlations::Matrix{Float64}
end

"""
    tornado_uncertainty(model::MCModel, output::Symbol; inputs=nothing, probs=[0.5, 0.95],
                        include_mean=true, method=:spearman) -> TornadoUncertaintyResult

Compute Spearman, Kendall, or Pearson correlations in the epistemic uncertainty dimension
(`U`) between uncertain inputs (`:U` or `:VU`) and summary statistics (mean and/or
variability quantiles `probs`) of `output`, matching CRAN `mc2d::tornadounc`.

Inputs are sorted descending by maximum absolute correlation across the requested output
statistics, identifying which epistemic parameters most warrant further data collection.
"""
function tornado_uncertainty(
        model::MCModel,
        output::Symbol;
        inputs::Union{Nothing, AbstractVector{Symbol}} = nothing,
        probs::AbstractVector{<:Real} = [0.5, 0.95],
        include_mean::Bool = true,
        method::Symbol = :spearman
    )
    method in (:spearman, :kendall, :pearson) ||
        throw(ArgumentError("method must be :spearman, :kendall, or :pearson, got :$method"))
    ps = Float64[Float64(p) for p in probs]
    all(p -> isfinite(p) && 0.0 <= p <= 1.0, ps) ||
        throw(ArgumentError("probs must lie in [0, 1]"))
    (include_mean || !isempty(ps)) ||
        throw(ArgumentError("at least one of include_mean=true or non-empty probs is required"))
    haskey(model, output) || throw(KeyError(output))
    out_node = model[output]
    (out_node.type === :U || out_node.type === :VU) && ndunc(out_node) >= 3 ||
        throw(ArgumentError("output :$output must be a :U or :VU node with ndunc >= 3"))

    cand_inputs = if inputs === nothing
        Symbol[
            n
                for n in model.names
                if n !== output && (model[n].type === :U || model[n].type === :VU)
        ]
    else
        for s in inputs
            haskey(model, s) || throw(KeyError(s))
        end
        Symbol[s for s in inputs if model[s].type === :U || model[s].type === :VU]
    end
    isempty(cand_inputs) &&
        throw(ArgumentError("no uncertainty-bearing (:U or :VU) input nodes available for tornado_uncertainty"))

    nsu = ndunc(out_node)
    out_nsv = ndvar(out_node)
    stat_names = Symbol[]
    include_mean && push!(stat_names, :mean)
    for p in ps
        push!(stat_names, _prob_stat_name(p))
    end
    n_stats = length(stat_names)

    # Collapse output along V for each U replicate
    out_stats = Matrix{Float64}(undef, nsu, n_stats)
    for u in 1:nsu
        col = Float64[Float64(out_node.data[i, u, 1]) for i in 1:out_nsv]
        s_idx = 0
        if include_mean
            s_idx += 1
            out_stats[u, s_idx] = mean(col)
        end
        if out_nsv > 1 && !isempty(ps)
            sort!(col)
            for p in ps
                s_idx += 1
                out_stats[u, s_idx] = Float64(Statistics.quantile(col, p; sorted = true))
            end
        else
            for _ in ps
                s_idx += 1
                out_stats[u, s_idx] = col[1]
            end
        end
    end

    ni = length(cand_inputs)
    corr_mat = Matrix{Float64}(undef, ni, n_stats)
    for (ii, inp_name) in enumerate(cand_inputs)
        inp_node = model[inp_name]
        inp_nsv = ndvar(inp_node)
        if inp_nsv == 1
            x_u = Float64[Float64(inp_node.data[1, u, 1]) for u in 1:nsu]
            for s in 1:n_stats
                corr_mat[ii, s] = _cor_pair(x_u, vec(out_stats[:, s]), method)
            end
        else
            # :VU input: correlate matching V-summary statistic against output statistic
            inp_stats = Matrix{Float64}(undef, nsu, n_stats)
            for u in 1:nsu
                col = Float64[Float64(inp_node.data[i, u, 1]) for i in 1:inp_nsv]
                s_idx = 0
                if include_mean
                    s_idx += 1
                    inp_stats[u, s_idx] = mean(col)
                end
                if !isempty(ps)
                    sort!(col)
                    for p in ps
                        s_idx += 1
                        inp_stats[u, s_idx] = Float64(
                            Statistics.quantile(
                                col, p;
                                sorted = true
                            )
                        )
                    end
                end
            end
            for s in 1:n_stats
                corr_mat[ii, s] = _cor_pair(
                    vec(inp_stats[:, s]), vec(out_stats[:, s]),
                    method
                )
            end
        end
    end

    strength = Float64[maximum(abs, @view corr_mat[ii, :]) for ii in 1:ni]
    ord = sortperm(strength; rev = true)
    return TornadoUncertaintyResult(
        output, method, cand_inputs[ord], stat_names, ps,
        include_mean, corr_mat[ord, :]
    )
end

const _SensVOIRow = @NamedTuple{
    parameter::Symbol,
    dimension::Symbol,
    spearman_r::Float64,
    abs_spearman_r::Float64,
    spearman_lower::Float64,
    spearman_upper::Float64,
    evppi::Float64,
    evppi_se::Float64,
    evppi_share::Float64,
    sensitivity_rank::Int,
    voi_rank::Int,
    rank_shift::Int,
}

const _PriorityInversion = @NamedTuple{
    higher_sensitivity::Symbol,
    higher_voi::Symbol,
    sens_diff::Float64,
    evppi_diff::Float64,
    kind::Symbol,
}

"""
    MCSensitivityVOI

`Tables.jl`-compatible diagnostic comparison of two-dimensional Monte Carlo sensitivity
analysis ([`tornado_variability`](@ref) for aleatory `V` inputs, [`tornado_uncertainty`](@ref)
for epistemic `U` inputs) against continuous epistemic Expected Value of Partial Perfect
Information (EVPPI), produced by [`mc_sensitivity_vs_voi`](@ref).

Fields:
- `focal_action::Symbol`: action whose 2D-MC outcome was used for tornado correlations.
- `evpi::Float64`, `evpi_se::Float64`: overall epistemic EVPI and its Monte Carlo SE.
- `method::Symbol`: `DecisionAnalysis.jl` EVPPI estimator name.
- `rows::Vector`: per-parameter summary rows containing `parameter`, `dimension` (`:V` or
  `:U`), `spearman_r`, `abs_spearman_r`, `spearman_lower`, `spearman_upper`, `evppi` (`0.0`
  for `:V` nodes), `evppi_se`, `evppi_share`, `sensitivity_rank`, `voi_rank`, and
  `rank_shift = sensitivity_rank - voi_rank`.
- `priority_inversions::Vector`: detected pairs `(higher_sensitivity, higher_voi, sens_diff,
  evppi_diff, kind)` where sensitivity rank strictly reverses VOI priority
  (`:aleatory_vs_epistemic` or `:epistemic_rank_reversal`).
- `has_priority_inversion::Bool`: `true` iff `!isempty(priority_inversions)`.
- `tornado_v::Union{Nothing, TornadoResult}`: underlying variability tornado result.
- `tornado_u::TornadoUncertaintyResult`: underlying uncertainty tornado result.
"""
struct MCSensitivityVOI
    focal_action::Symbol
    evpi::Float64
    evpi_se::Float64
    method::Symbol
    rows::Vector{_SensVOIRow}
    priority_inversions::Vector{_PriorityInversion}
    has_priority_inversion::Bool
    tornado_v::Union{Nothing, TornadoResult}
    tornado_u::TornadoUncertaintyResult
end
