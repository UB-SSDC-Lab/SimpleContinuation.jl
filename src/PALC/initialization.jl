# Initial tangent options
abstract type AbstractInitialTangent end

# Constructs initial tangent using the secant method with a single natural continuation step
"""
    SecantInitialTangent <: AbstractInitialTangent

Constructs initial tangent using the secant method with a single natural continuation step.

# Fields 
- `step_scale_factor::Float64`: The scale factor used to perturb the natural continuation parameter, as a fraction of the initial step size.
"""
struct SecantInitialTangent <: AbstractInitialTangent
    step_scale_factor::Float64

    @doc"""
        SecantInitialTangent(; step_scale_factor=1e-6)
    
    Constructor for `SecantInitialTangent`.
    
    # Kwargs
    - `step_scale_factor::Float64`: The scale factor used to perturb the natural continuation parameter, as a fraction of the initial step size. Default: `1e-6`
    """
    function SecantInitialTangent(; step_scale_factor=1e-6)
        new(step_scale_factor)
    end
end

# Constructs initial tangent using the bordered method, using every base-vector
"""
    BorderedInitialTangent{I} <: AbstractInitialTangent

Constructs initial tangent using the bordered method, using every base-vector.

# Fields
- `positive_search_order::Bool`: Whether to search for a base-vector in the positive or negative direction. Default: `true`
- `search_order::I`: A user provided vector of integers specifying the order in which to search for a base-vector. If not provided, the default is to search in the positive direction.
"""
struct BorderedInitialTangent{I} <: AbstractInitialTangent
    positive_search_order::Bool
    search_order::I

    @doc"""
        BorderedInitialTangent(; positive_search_order=true)

    Constructor for `BorderedInitialTangent`. Sets `search_order` to `nothing`. See struct docs for details.
    
    # Kwargs
    - `positive_search_order::Bool`: Whether to search for a base-vector in the positive or negative direction. Default: `true`
    """
    function BorderedInitialTangent(; positive_search_order=true)
        new{Nothing}(positive_search_order, nothing)
    end

    @doc"""
        BorderedInitialTangent(search_order::I) where {I<:AbstractVector}

    Constructor for `BorderedInitialTangent`. Sets `positive_search_order` to `true`. See struct docs for details.
    
    # Arguments
    - `search_order::I`: A user provided vector of integers specifying the order in which to search for a base-vector. Must be an integer vector.
    """
    function BorderedInitialTangent(search_order::I) where {I<:AbstractVector}
        if !(eltype(search_order) <: Integer)
            throw(ArgumentError("The search order must be an integer vector!"))
        end
        new{I}(true, search_order)
    end
end
function get_search_order(bit::BorderedInitialTangent{Nothing}, n)
    return bit.positive_search_order ? (1:(n + 1)) : ((n + 1):-1:1)
end
function get_search_order(bit::BorderedInitialTangent, n)
    return bit.search_order
end

"""
    UserInitialTangent <: AbstractInitialTangent

Constructs initial tangent using a user provided tangent vector.
"""
struct UserInitialTangent <: AbstractInitialTangent
    initial_tangent::Vector{Float64}

    @doc"""
        UserInitialTangent(user_initial_tangent::AbstractVector)
    
    Constructor for `UserInitialTangent`. See struct docs for details.

    # Arguments
    - `user_initial_tangent::AbstractVector`: A user provided tangent vector. Must be a vector of length n + 1, where n is the dimension of the system.
    """
    function UserInitialTangent(user_initial_tangent)
        initial_tangent = Vector{Float64}(undef, length(user_initial_tangent))
        initial_tangent .= user_initial_tangent
        return new(initial_tangent)
    end
end

"""
    NullspaceInitialTangent <: AbstractInitialTangent

Calculates the initial tangent directly from the nullspace of the rectangular system jacobian.

# Fields
- `fallback_to_secant::Bool`: whether or not to fallback to a secant approach in the event of failure
- `secant_fallback::Union{Nothing, SecantInitialTangent}`: The secant method to use in case of failure

Note: This approach may fail if startind directly on a:
    - fold point: The method always selects the positive-λ direction, which may be unpredictable at a fold, due to floating point imprecision. If exactly at a fold, δλ=0, and the calculated null vector is used.
    - fork (or any point rank deficient by > 1). The method will error. Currently, there is no catch for this case, so the error will be a `DimensionMismatch` that occurs at `δuλ0 .= nullspace(J)`.
"""
struct NullspaceInitialTangent <: AbstractInitialTangent 
    fallback_to_secant::Bool # whether or not to try secant method when we can't use this
    secant_fallback::Union{Nothing, SecantInitialTangent}

    @doc """
        NullspaceInitialTangent()

    Constructor for `NullspaceInitialTangent`. See struct docs for details.
    """
    function NullspaceInitialTangent()
        return new(false, nothing)
    end

    @doc """
        NullspaceInitialTangent(secant_method)

    Constructor for `NullspaceInitialTangent` providing a fallback to a secant method in event of failure. See struct docs for details.
    """
    function NullspaceInitialTangent(secant_method)
        return new(true, secant_method)
    end
end

# === Tangent Computation Methods
function compute_initial_tangent(
    method::SecantInitialTangent,
    cache::PALCCache,
    alg::PALC,
    prob::ContinuationProblem,
    solvers,
    trace::AbstractTraceLevel,
    dsmin,
    dsmax
)   
    done = false
    while !done
        # Perturb the natural continuation parameter to construct initial tangent
        λ_pert = method.step_scale_factor * cache.ds
        perturb_natural_continuation_parameter!(cache, λ_pert)

        # Print trace if desired
        print_initialization_trace(cache, trace, 2)

        # Resolve the problem with perturbed parameter
        u_sol, retcode = solve_natural_nlp!(solvers, cache.u0, trace)

        if SciMLBase.successful_retcode(retcode)
            # Compute and set the initial tangent
            u0 = cache.u0                       # The current solution (from first solve)
            n = length(u0)
            δuλ0 = cache.δuλ0                   # The predicted tangent direction

            # Set secant direction
            δuλ0[1:n] .= u_sol .- cache.u0
            δuλ0[end] = λ_pert

            # Normalize the tangent direction and ensure it is in the positive λ direction
            sf = λ_pert < 0 ? -1.0 : 1.0
            n_inv = sf / norm(δuλ0)
            δuλ0 .*= n_inv

            update_tangent!(cache, δuλ0)        # Update the tangent direction in cache
            cache.δuλ0_initial .= δuλ0          # Save initial tangent
            done = true
        elseif abs(cache.ds) == dsmin # we have tried with the smallest allowable ds and still failed, so error.
            error(
                "Solve to compute initial tangent failed! Consider reducing dsmin or perturbation size."
            )
        else
            scale_and_clamp_ds!(cache, 0.5, dsmin, dsmax) # we are not yet at ds=dsmin, so scale and re-try
        end
    end
    return nothing
end

function compute_initial_tangent(
    method::NullspaceInitialTangent,
    cache::PALCCache,
    alg::PALC,
    prob::ContinuationProblem,
    solvers,
    trace::AbstractTraceLevel,
    dsmin,
    dsmax
)

    δuλ0 = cache.δuλ0
    J = cache.Jfun
    fun = prob.f

    # Evaluate Jacobian and find nullspace
    eval_J!(J, cache.Ffun, cache.uλ0, fun)

    nullJ = nullspace(J)

    if size(nullJ, 2) == 1 # We have a well-defined nullspace, proceed normally
        δuλ0 .= nullspace(J)
        
        # Ensure tangent is in positive-λ direction (sign info for step is carried by cache.ds)
        α = sign(δuλ0[end]) != 0 ? sign(δuλ0[end]) : 1.0 # if δλ=0.0, use calculated null vector. Otherwise, ensure positive direction in λ
        δuλ0 .*= α

        # Save initial tangent
        cache.δuλ0_initial .= δuλ0

        # Update tangent
        update_tangent!(cache, δuλ0) 

        # Print trace if desired
        print_initialization_trace(cache, trace, 2)
    elseif method.fallback_to_secant
        print_initialization_trace(cache, trace, 4)
        compute_initial_tangent(method.secant_fallback, cache, alg, prob, solvers, trace, dsmin, dsmax)
    else
        error("Nullspace direction not unique! Consider a different initialization method")
    end
    return nothing
end

function compute_initial_tangent(
    method::UserInitialTangent,
    cache::PALCCache,
    alg::PALC,
    prob::ContinuationProblem,
    solvers,
    trace::AbstractTraceLevel,
    dsmin, 
    dsmax
)
    # Get user tangent
    n = length(cache.u0)
    initial_tangent = method.initial_tangent
    if length(initial_tangent) != length(cache.u0) + 1
        error("The provided initial tangent must be of length $(n + 1)!")
    end

    # Scale user tangent
    sf = initial_tangent[end] < 0 ? -1.0 : 1.0
    n_inv = sf / norm(initial_tangent)
    initial_tangent .*= n_inv

    # Update tangent and save the initial tangent
    update_tangent!(cache, initial_tangent)
    cache.δuλ0_initial .= initial_tangent
end

function compute_initial_tangent(
    method::BorderedInitialTangent,
    cache::PALCCache,
    alg::PALC,
    prob::ContinuationProblem,
    solvers,
    trace::AbstractTraceLevel,
    dsmin,
    dsmax
)
    n = length(cache.u0)
    uλpred = cache.uλpred
    uλpred[1:n] .= cache.u0
    uλpred[end] = cache.λ0

    A = cache.bordered_mat
    δuλ0 = cache.δuλ0
    δuλ0 .= 0.0

    iterates = get_search_order(method, n)
    if maximum(iterates) > n + 1
        error(
            "The user provided base direction search order contains an integer that is " *
            "greater than n + 1!",
        )
    end

    for i in iterates
        # Set the tangent direction
        δuλ0[i] = 1.0
        update_tangent!(cache, δuλ0)

        # Solve PALC nonlinear problem
        uλ, retcode = solve_palc_nlp!(solvers, uλpred, trace)

        # If successful update the tangent direction and return
        if SciMLBase.successful_retcode(retcode)
            # Set bordered matrix
            eval_J!(cache.Jfun, cache.Ffun, uλ, prob.f)
            A[1:n, 1:(n + 1)] .= cache.Jfun
            ddotdu1!(view(A, n + 1, 1:n), cache.δu0, alg.inner_prod)
            A[n + 1, n + 1] = ddotdλ1(cache.δλ0, alg.inner_prod)

            # Solve the linear system
            set_lp_matrix!(solvers, A)
            x = solve_lp!(solvers)

            # Scale the new tangent
            xn = sqrt(alg.inner_prod(view(x, 1:n), x[n + 1]))
            α = x[end] < 0 ? -1.0 / xn : 1.0 / xn
            x .*= α

            # Update the tangent direction
            update_tangent!(cache, x)
            return nothing
        end

        # Null element of the tangent direction
        δuλ0[i] = 0.0
    end

    # If we reach here, then we failed to compute the tangent
    error("Solve to compute initial tangent failed!")

    return nothing
end

function initialize_palc!(
    initial_tangent::AbstractInitialTangent,
    cache::PALCCache,
    alg::PALC,
    p::ContinuationProblem,
    solvers,
    trace::AbstractTraceLevel,
    dsmin, 
    dsmax
)
    # Get information from the problem
    u0 = p.u0
    λ0 = p.λ0

    # check for initial guess satisfaction
    if any(@closure(x->abs(x)>solvers.nlp_tol), solvers.n_nlp.fu)
        # If it does not satisfy, we need to solve:
        # Make sure our current iterate is the initial guess provided by user
        # NOTE: We pass the final argument of false so that this initial point is not
        # added to the points on the zero-curve
        set_successful_iterate!(cache, u0, λ0, false)

        # Set natural continuation parameter
        set_natural_continuation_parameter!(cache, λ0)

        # Print trace if desired
        print_initialization_trace(cache, trace, 1)

        # Solve initial problem with user provided guess
        u_sol, retcode = solve_natural_nlp!(solvers, u0, trace)

        # Update current iterate if solve successful, otherwise error
        if SciMLBase.successful_retcode(retcode)
            set_successful_iterate!(cache, u_sol, λ0, true)
        else
            error("Initial solve failed with user provided guess!")
        end
    else
        # If it does satisfy, set the current iterate to the user provided guess
        set_successful_iterate!(cache, u0, λ0, true)

        # also print trace if desired
        print_initialization_trace(cache, trace, 3)

    end

    # Compute the initial tangent
    compute_initial_tangent(initial_tangent, cache, alg, p, solvers, trace, dsmin, dsmax)

    return nothing
end

function print_initialization_trace(cache::PALCCache, trace::Silent, stage::Int)
    return nothing
end
function print_initialization_trace(
    cache::PALCCache, trace::NonSilentTraceLevel, stage::Int
)
    if stage == 1
        println("Initializing PALC Algorithm:")
        println("  Solving with provided guess: λ = $(cache.λn)")
    elseif stage == 2
        println("  Computing initial tangent:   λ = $(cache.λn)")
    elseif stage==3
        println("Initializing PALC Algorithm:")
        println("  Provided guess satisfies tolerances: λ = $(cache.λn)")
    elseif stage==4
        println("Initial tangent computation failed. Attempting secant-based tangent initialization.")
    end
    return nothing
end
