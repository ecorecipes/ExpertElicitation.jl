using Documenter
using EcologicalInterfaces
using ExpertElicitation

DocMeta.setdocmeta!(ExpertElicitation, :DocTestSetup, :(using ExpertElicitation);
                    recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

reference = Any["API Reference" => ["Elicitation distributions (PERT, Metalog, bounded & empirical)" => "api/distributions.md",
                                    "Distribution fitting, IDEA and Cooke's Classical Model" => "api/fitting_cooke.md",
                                    "IDEA / SHELF workshops, feedback, calibration & I/O" => "api/workshop.md",
                                    "Two-dimensional Monte Carlo (mc2d)" => "api/mc2d.md",
                                    "Opinion pooling, divergences and structured CPTs" => "api/pooling_cpt.md",
                                    "MCDA weights and protocol provenance" => "api/mcda_weights.md",
                                    "Ecosystem interfaces, extensions and exceptions" => "api/extensions.md"]]

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
isempty(tutorials) || push!(pages, "Case Studies & Tutorials" => tutorials)
append!(pages, reference)

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "ExpertElicitation.jl"), remotes=ei_remotes)
else
    (; remotes=nothing)
end

# Strict build: no `warnonly`, so any missing docstring, broken `@ref`, or failing doctest
# fails the documentation build.
makedocs(;
         remote_kw...,
         modules=[ExpertElicitation, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="ExpertElicitation.jl",
         authors="Simon Frost",
         format=Documenter.HTML(;
                                prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/ExpertElicitation.jl",
                                repolink="https://github.com/ecorecipes/ExpertElicitation.jl",
                                edit_link="main"),
         pages=pages)

"--no-deploy" in ARGS || deploydocs(;
                                    repo="github.com/ecorecipes/ExpertElicitation.jl.git",
                                    devbranch="main")
