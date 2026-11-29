# End-to-end training.

"""
    train(ekf, θ0, st, data; loss = FilterLoss(), optimizer = OptimiserChain(ClipNorm(10.0), Adam(1e-3)),
          iters = 300, window = nothing, batchsize = 8, checkpoint = 0,
          rng = Random.default_rng(), log_every = 25, callback = nothing) -> (θ, history)

Minimise the filter loss with Optimisers.jl and Zygote. `history` holds the loss of
every iteration (`NaN` for iterations that were skipped).

Unrolling the filter over many steps behaves like a deep RNN, so the default optimiser
clips the global gradient norm.

* `window = nothing`: every iteration uses the full trajectories in `data`.
* `window = L`: every iteration samples `batchsize` random `L`-step windows
  (truncated backpropagation). Windows are initialised from ground truth when
  available.
* `checkpoint`: segment length for gradient checkpointing (see
  [`trajectory_loss`](@ref)); useful when training on long full trajectories.
* `callback(iter, θ, loss)`: return `true` to stop early.

An iteration whose loss or gradient is not finite, or whose innovation covariance
loses positive definiteness, is skipped with a warning, and the parameters stay
unchanged. Training stops with an error after `max_failures` consecutive skips.
"""
function train(ekf::DiffEKF, θ0, st, data;
               loss::FilterLoss = FilterLoss(),
               optimizer = OptimiserChain(ClipNorm(10.0), Adam(1e-3)),
               iters::Integer = 300,
               window::Union{Nothing, Integer} = nothing,
               batchsize::Integer = 8,
               checkpoint::Integer = 0,
               rng::AbstractRNG = Random.default_rng(),
               log_every::Integer = 25,
               max_failures::Integer = 10,
               callback = nothing)
    isempty(data) && throw(ArgumentError("the dataset is empty"))
    iters >= 0 || throw(ArgumentError("iters must be ≥ 0"))
    batchsize >= 1 || throw(ArgumentError("batchsize must be ≥ 1"))
    θ = copy(θ0)
    opt_state = Optimisers.setup(optimizer, θ)
    history = Float64[]
    failures = 0
    objective(p, batch) = dataset_loss(ekf, p, st, batch, loss; checkpoint)
    for it in 1:iters
        batch = window === nothing ? data : random_windows(rng, data, window, batchsize)
        l, g = _loss_and_gradient(objective, θ, batch)
        if g === nothing
            failures += 1
            failures >= max_failures &&
                error("training failed $failures iterations in a row (non-finite loss or gradient, or a non-positive-definite innovation covariance)")
            @warn "Skipping iteration $it: non-finite loss or gradient, or a non-positive-definite innovation covariance." maxlog = 5
            push!(history, NaN)
            continue
        end
        failures = 0
        opt_state, θ = Optimisers.update!(opt_state, θ, g)
        push!(history, l)
        if log_every > 0 && (it == 1 || it % log_every == 0)
            @info "iter $it" loss = l
        end
        callback !== nothing && callback(it, θ, l) === true && break
    end
    return θ, history
end

# (loss, gradient), or (NaN, nothing) when the step is numerically unusable
function _loss_and_gradient(objective, θ, batch)
    l, grads = try
        Zygote.withgradient(p -> objective(p, batch), θ)
    catch err
        err isa Union{PosDefException, DomainError, SingularException} || rethrow()
        return NaN, nothing
    end
    g = grads[1]
    (g === nothing || !isfinite(l) || !all(isfinite, g)) && return NaN, nothing
    return l, g
end

"""
    optimization_problem(ekf, θ0, st, data; loss = FilterLoss(), checkpoint = 0, adtype = AutoZygote())

Wrap the filter loss in an `Optimization.OptimizationProblem`, so any Optimization.jl
solver can be used. Available after `using Optimization`:

```julia
using Optimization, OptimizationOptimisers
prob = optimization_problem(ekf, θ0, st, data; loss = FilterLoss(mse_weight = 10.0))
res  = solve(prob, OptimiserChain(ClipNorm(10.0), Adam(1e-3)); maxiters = 300)
θ    = res.u
```
"""
function optimization_problem end
