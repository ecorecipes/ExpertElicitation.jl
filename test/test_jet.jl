using JET
using ExpertElicitation
using Test

@testset "JET static analysis" begin
    JET.test_package(
        ExpertElicitation; target_modules = (ExpertElicitation,),
        toplevel_logger = nothing
    )
end
