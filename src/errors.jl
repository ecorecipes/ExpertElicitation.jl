# Typed exception hierarchy: domain errors raise concrete subtypes of
# `ElicitationError`; invalid arguments raise `ArgumentError`; never call bare `error(...)`.

"""
    ElicitationError <: Exception

Abstract root exception type for domain errors raised by `ExpertElicitation.jl`.
"""
abstract type ElicitationError <: Exception end

"""
    QuantileOrderError(field::Symbol, values::AbstractVector{<:Real}, message::AbstractString)

Raised when elicited quantile probabilities, elicited quantile values, roulette bin edges,
or IDEA four-step bounds violate monotonicity or support-bound invariants.
"""
struct QuantileOrderError <: ElicitationError
    field::Symbol
    values::Vector{Float64}
    message::String
    function QuantileOrderError(
            field::Symbol, values::AbstractVector{<:Real},
            message::AbstractString
        )
        return new(field, Float64[Float64(v) for v in values], String(message))
    end
end

function Base.showerror(io::IO, e::QuantileOrderError)
    print(io, "QuantileOrderError(", e.field, "): ", e.message)
    return nothing
end

"""
    AHPConsistencyError(cr::Real, threshold::Real, message::AbstractString)

Raised when an Analytic Hierarchy Process (AHP) pairwise comparison matrix fails positive
reciprocity validation or exceeds a requested consistency-ratio threshold.
"""
struct AHPConsistencyError <: ElicitationError
    cr::Float64
    threshold::Float64
    message::String
    function AHPConsistencyError(cr::Real, threshold::Real, message::AbstractString)
        return new(Float64(cr), Float64(threshold), String(message))
    end
end

function Base.showerror(io::IO, e::AHPConsistencyError)
    print(
        io, "AHPConsistencyError(CR=", round(e.cr; sigdigits = 4), ", threshold=",
        round(e.threshold; sigdigits = 4), "): ", e.message
    )
    return nothing
end

"""
    ElicitationFitError(family::Symbol, message::AbstractString)

Raised when a parametric distribution family is incompatible with supplied support bounds
or fails to yield a valid finite distribution fit.
"""
struct ElicitationFitError <: ElicitationError
    family::Symbol
    message::String
    function ElicitationFitError(family::Symbol, message::AbstractString)
        return new(family, String(message))
    end
end

function Base.showerror(io::IO, e::ElicitationFitError)
    print(io, "ElicitationFitError(:", e.family, "): ", e.message)
    return nothing
end

"""
    MissingElicitationExtensionError(fn::Symbol, pkg::Symbol)

Raised when a weak-dependency extension entry point (`fn`) is invoked before its optional
companion package (`pkg`) has been loaded via `using`.
"""
struct MissingElicitationExtensionError <: ElicitationError
    fn::Symbol
    pkg::Symbol
end

function Base.showerror(io::IO, e::MissingElicitationExtensionError)
    print(
        io, "MissingElicitationExtensionError: `", e.fn,
        "` requires optional package `", e.pkg, "`; run `using ", e.pkg, "` first."
    )
    return nothing
end
