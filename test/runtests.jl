using Test
using ExpertElicitation
using Distributions
using EcologicalInterfaces
using LinearAlgebra
using Random
using Statistics
using Tables

@testset "ExpertElicitation" begin
    # Must run BEFORE loading weak-dependency packages so MissingElicitationExtensionError
    # stubs are genuinely exercised.
    include("test_extension_stubs.jl")

    using BayesianNetworks: BayesianNetworks
    using DecisionAnalysis: DecisionAnalysis
    using JSON: JSON
    using ResilienceCore: ResilienceCore

    include("test_fitting.jl")
    include("test_distributions.jl")
    include("test_workshop.jl")
    include("test_mc2d.jl")
    include("test_cooke.jl")
    include("test_pooling.jl")
    include("test_cpt.jl")
    include("test_mcda_weights.jl")
    include("test_extensions.jl")
    include("test_v013.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
    include("test_docstrings.jl")
    include("test_aqua.jl")
    include("test_jet.jl")
end
