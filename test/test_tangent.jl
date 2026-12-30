using Test, SimpleContinuation

function scalar_test_fun!(F, x, λ)
    F[1] = (λ + x[1] - x[1]^3 / 3)
end

function scalar_fun_ujac!(J, F, x, λ)
    scalar_test_fun!(F, x, λ)
    J[1,1] = 1 - x[1]^2
end

function scalar_fun_jac!(J, F, x, λ)
    scalar_test_fun!(F, x, λ)
    J[1,1] = 1 - x[1]^2
    J[1,2] = 1
end

f_min_time = (F, u, s) -> scalar_test_fun!(F, u, s)
Jz_min_time = (J, F, u, s) -> scalar_fun_ujac!(J, F, u, s)
J_min_time = (J, F, u, s) -> scalar_fun_jac!(J, F, u, s)

u0 = [-2.1038034027355]
λ0 = -1.0

# Testing the nullspace initial tangent
prob = ContinuationProblem(
        ContinuationFunction{Val{true}}(f_min_time, Jz_min_time, J_min_time),
        u0,
        λ0,
        (-1.0, 1.0),
)
alg = PALC(; predicter=Bordered())
cache = continuation(
    prob,
    alg;
    both_sides=false,
    ds0=1e-2,
    dsmin=1e-2,
    dsmax=0.1,
    newton_tol=1e-9,
    max_cont_steps=1000,
    initial_tangent = NullspaceInitialTangent()
)

# Ensure we end at right bound
@test cache.br[end][2] == 1.0

# Do a continuation going the other way (should terminate immediately)
cache = continuation(
    prob,
    alg;
    both_sides=false,
    ds0=-1e-2,
    dsmin=1e-2,
    dsmax=0.1,
    newton_tol=1e-9,
    max_cont_steps=1000,
    initial_tangent = NullspaceInitialTangent(),
)
# Ensure we end at left bound
@test cache.br[end][2] == -1.0

# Using the secant-fallback if we can't initialize with nullspace
function testfun!(F, z, λ)
    x, y = z
    F .= [x * (x - λ), y]
    return nothing
end

function testfun_ujac!(Ju, F, z, λ)
    x, y = z
    testfun!(F, z, λ)
    Ju .= [
        2x - λ 0.0; 0.0 1.0
    ]
    return nothing
end

function testfun_jac!(J, F, z, λ)
    x, y = z
    testfun!(F, z, λ)
    J .= [
        2x - λ  0.0  -x
        0.0     1.0   0.0
    ]
end

f_min_time = (F, u, s) -> testfun!(F, u, s)
Jz_min_time = (J, F, u, s) -> testfun_ujac!(J, F, u, s)
J_min_time = (J, F, u, s) -> testfun_jac!(J, F, u, s)
u0 = [0.,0.]
λ0 = 0.0
prob = ContinuationProblem(
        ContinuationFunction{Val{true}}(f_min_time, Jz_min_time, J_min_time),
        u0,
        λ0,
        (-1.0, 1.0),
)
alg = PALC(; predicter=Bordered())
cache = continuation(
    prob,
    alg;
    both_sides=false,
    ds0=1e-2,
    dsmin=1e-2,
    dsmax=0.1,
    newton_tol=1e-9,
    max_cont_steps=1000,
    initial_tangent = NullspaceInitialTangent(SecantInitialTangent()),
    trace=ContinuationSteps()
)
@test cache.br[end][2]==1.0

# This way should fail (no fallback method)
try 
    err_cache = continuation(
    prob,
    alg;
    both_sides=false,
    ds0=1e-2,
    dsmin=1e-2,
    dsmax=0.1,
    newton_tol=1e-9,
    max_cont_steps=1000,
    initial_tangent = NullspaceInitialTangent(),
    )
catch e
    @test isa(e, ErrorException)
end