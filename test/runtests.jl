using SimpleContinuation
using Test
using SafeTestsets

@time begin
    @time @safetestset "Functions" begin
        include("test_functions.jl")
    end
    @time @safetestset "Return Codes" begin
        include("test_retcodes.jl")
    end
    @time @safetestset "Example" begin
        include("test_example.jl")
    end
    @time @safetestset "Jacobian Reuse Implementation" begin
        include("test_jac_reuse.jl")
    end
    @time @safetestset "Callbacks" begin
        include("test_callbacks.jl")
    end
    @time @safetestset "Initial Tangents" begin
        include("test_tangent.jl")
    end
end
