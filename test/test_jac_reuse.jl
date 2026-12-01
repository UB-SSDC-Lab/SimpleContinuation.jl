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

u0 = [-2.0]
λ0 = -1.0

prob = ContinuationProblem(
        ContinuationFunction{Val{true}}(f_min_time, Jz_min_time, J_min_time),
        u0,
        λ0,
        (λ0, 1.0),
)
alg = PALC(; predicter=Bordered(), linsolve=SimpleContinuation.NonlinearSolve.MKLLUFactorization())
cache_no_reuse = continuation(
    prob,
    alg;
    both_sides=false,
    ds0=1e-2,
    dsmin=1e-2,
    dsmax=0.1,
    max_cont_steps=1000,
    max_newton_iters=10,
    correction_iters=10,
    detection_callback=FoldBifurcationDetectionCallback(),
    save_verbose=true
)

cache_reuse = continuation(
    prob,
    alg;
    both_sides=false,
    ds0=1e-2,
    dsmin=1e-2,
    dsmax=0.1,
    max_cont_steps=1000,
    max_newton_iters=1,
    correction_iters=10,
    detection_callback=FoldBifurcationDetectionCallback(),
    save_verbose=true
)

