# Shared presentation helpers for the ExpertElicitation.jl vignettes.
# Nothing here computes an elicitation result; every number comes from
# ExpertElicitation (and DecisionAnalysis / BayesianNetworks / ResilienceCore where loaded).

using Markdown: Markdown
using Plots: Plots

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # GR without a display
Plots.default(;
    size = (660, 390), dpi = 200, legend = :outertopright, framestyle = :box,
    titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 9,
    left_margin = 4Plots.mm, bottom_margin = 4Plots.mm, linewidth = 2
)

"""
    fmt(x; digits=3)

Format a value for a Markdown table cell.
"""
fmt(x::Bool; digits = 3) = x ? "yes" : "-"
fmt(x::Integer; digits = 3) = string(x)
function fmt(x::Rational; digits = 3)
    return isone(denominator(x)) ? string(numerator(x)) : fmt(Float64(x); digits)
end
function fmt(x::AbstractFloat; digits = 3)
    isnan(x) && return "NaN"
    isinf(x) && return x > 0 ? "Inf" : "-Inf"
    r = round(x; digits)
    return r == round(r) ? string(Int(round(r))) : string(r)
end
fmt(x::Symbol; digits = 3) = "`" * String(x) * "`"
fmt(x::AbstractVector{Symbol}; digits = 3) = isempty(x) ? "none" : join(fmt.(x), ", ")
fmt(::Nothing; digits = 3) = "none"
fmt(x; digits = 3) = string(x)

"""
    md_table(header, rows; digits=3)

Build a Markdown table from `header` and `rows`.
"""
function md_table(header, rows; digits = 3)
    cell(x) = x isa AbstractString ? x : fmt(x; digits)
    io = IOBuffer()
    println(io, "| ", join(cell.(header), " | "), " |")
    println(io, "|:--", repeat("|--:", length(header) - 1), "|")
    for r in rows
        println(io, "| ", join(cell.(r), " | "), " |")
    end
    return Markdown.parse(String(take!(io)))
end

"""
    grouped_bars(group_labels, series_labels, M; kwargs...)

A grouped bar chart: one cluster of bars per row of `M` and one bar per column.
"""
function grouped_bars(group_labels, series_labels, M::AbstractMatrix; kwargs...)
    n, k = size(M)
    width = 0.8 / k
    lo, hi = min(0.0, minimum(M)), max(0.0, maximum(M))
    pad = 0.08 * (hi - lo)
    plt = Plots.plot(;
        xticks = (1:n, String.(group_labels)),
        ylims = (lo == 0.0 ? 0.0 : lo - pad, hi + pad), kwargs...
    )
    for j in 1:k
        Plots.bar!(
            plt, (1:n) .+ (j - (k + 1) / 2) * width, Float64.(M[:, j]);
            bar_width = width, label = String(series_labels[j]), linewidth = 0.5
        )
    end
    Plots.hline!(plt, [0.0]; color = :black, linewidth = 1, label = "")
    return plt
end

"""
    png_figure(plot)

Wrap a plot so Quarto emits a PNG image directly (compatible with GFM, HTML and PDF).
"""
struct PNGFigure{P}
    plot::P
end
png_figure(plot) = PNGFigure(plot)
Base.show(io::IO, m::MIME"image/png", f::PNGFigure) = show(io, m, f.plot)
Base.show(io::IO, ::MIME"text/plain", ::PNGFigure) = print(io, "figure")
