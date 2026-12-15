"""
    continuation(p::ContinuationProblem, alg::PALC; kwargs...)

Function to run the continuation loop with PALC.

# Arguments
- `p::ContinuationProblem`: The continuation problem to solve.
- `alg::PALC`: The PALC algorithm to use for continuation.

# Kwargs
- `both_sides::Bool=false`: Whether to continue in both directions of the continuation parameter.
- `ds0::Float64=1e-2`: Initial step size for continuation.
- `dsmin::Float64=1e-6`: Minimum step size for continuation.
- `dsmax::Float64=1.0`: Maximum step size for continuation.
- `initial_tangent::AbstractInitialTangent=SecantInitialTangent()`: The method to compute the initial tangent vector.
- `max_cont_steps::Int=1000`: Maximum number of continuation steps to perform.
- `correction_iters::Int=10`: Maximum number of Newton iterations for the correction step.
- `newton_tol::Float64=1e-10`: Tolerance for Newton iterations
- `newton_max_resid::Float64=1.0`: Maximum residual for Newton iterations.
- `max_newton_iters::Int=10`: Maximum number of Newton iterations before switching to a chord method (reusing the Jacobian). Set equal to `correction_iters` to disable this feature.
- `term_callback::Union{Nothing, AbstractContinuationCallback}=nothing`: A callback function to determine when to terminate the continuation process.
- `analysis_callback::Union{Nothing, AnalysisContinuationCallback}=nothing`: A callback function to perform analysis at each continuation step.
- `detection_callback::Union{Nothing, AbstractContinuationCallback}=nothing`: A callback function to detect specific events during continuation.
- `trace::AbstractTraceLevel=Silent()`: An object to handle tracing/logging of the continuation process.
- `save_verbose::Bool=false`: Whether to save additional information at each step for verbose output.
- `step_limiter::Union{Nothing, CorrectionStepLimiter}=nothing`: A step limiter to control the size of the correction step.
- `n_threshold::Int=5`: Threshold for increasing PALC step size on successful corrections. Smaller values correspond to a more conservative step-size controller. Default: 6
"""
function continuation(
    p::ContinuationProblem,
    alg::PALC;
    both_sides=false,
    ds0=1e-2,
    dsmin=1e-6,
    dsmax=1.0,
    initial_tangent=SecantInitialTangent(),
    max_cont_steps=1000,
    correction_iters=10,
    newton_tol=1e-10,
    newton_max_resid=1.0,
    max_newton_iters=10,
    term_callback=nothing,
    analysis_callback=nothing,
    detection_callback=nothing,
    trace=Silent(),
    save_verbose=false,
    step_limiter=nothing,
    n_threshold=6,
)
    # Construct PALC Cache
    cache = PALCCache(p, alg, ds0)

    # Wrap user provided callback functions
    handled_term_callback = handle_termination_callback(term_callback, cache, alg, p)
    handled_detection_callback = handle_detection_callback(detection_callback, cache, alg, p)

    # Construct numerical method cache
    solvers = PALCSolverCache(p, alg, cache, correction_iters, newton_tol, newton_max_resid, max_newton_iters)

    # Initialize continuation
    initialize_palc!(initial_tangent, cache, alg, p, solvers, trace, dsmin, dsmax)

    # Continuation loop
    continuation!(
        cache,
        alg,
        p,
        solvers,
        dsmin,
        dsmax,
        max_cont_steps,
        handled_term_callback,
        analysis_callback,
        handled_detection_callback,
        trace,
        save_verbose,
        step_limiter,
        n_threshold
    )
    if both_sides
        prepare_continuation_in_reverse_direction!(cache, ds0)
        continuation!(
            cache,
            alg,
            p,
            solvers,
            dsmin,
            dsmax,
            max_cont_steps,
            handled_term_callback,
            analysis_callback,
            handled_detection_callback,
            trace,
            save_verbose,
            step_limiter,
            n_threshold
        )
    end

    return cache
end

function continuation!(
    cache::PALCCache,
    alg::PALC,
    p::ContinuationProblem,
    solvers::PALCSolverCache,
    dsmin,
    dsmax,
    max_cont_steps,
    term_callback,
    analysis_callback,
    detection_callback,
    trace,
    save_verbose,
    step_limiter,
    n_thresh
)
    # Initialize the callback(s)
    initialize!(term_callback, cache, alg, p)
    initialize!(detection_callback, cache, alg, p)

    # Continuation loop
    iter = 0
    done = false
    success = false
    while !done
        iter += 1

        # Perform prediction step
        palc_prediction!(cache, alg, p, solvers, trace)

        # Perform correction step
        success, terminate_continuation = palc_correction!(
            cache, alg, p, solvers, dsmin, dsmax, term_callback, analysis_callback, detection_callback, step_limiter, trace, n_thresh
        )

        # Save addtl info
        success && save_verbose_step_info!(cache, save_verbose)

        if iter >= max_cont_steps
            done = true
            cache.ret = :Maxiters
        elseif !success # If correction step failed, end the process
            done = true
            # cache ret should be set within correction to determine failure condition (currently this is limited to min stepsize)
        elseif success && terminate_continuation # termination is due to callback or hitting bound, consider successful
            done = true
            # cache ret should be set within correction to determine termination condition
        end
    end
    return nothing
end

function save_verbose_step_info!(cache, save_verbose)
    
    if save_verbose
        push!(cache.tangents, copy(cache.δuλ0))
        push!(cache.predictions, copy(cache.uλpred))
        push!(cache.dss, cache.ds)
    end

    return nothing

end

function prepare_continuation_in_reverse_direction!(cache::PALCCache, ds0)
    # Set arc length
    cache.ds = -ds0

    # Set current iterate
    u0 = cache.br[1][1]
    λ0 = cache.br[1][2]
    set_successful_iterate!(cache, u0, λ0, false)

    # Reset tangent (don't need to change direction because
    # the sign of ds has been changed)
    update_tangent!(cache, cache.δuλ0_initial)

    # Flip elements in br
    reverse!(cache.br)

    return nothing
end
