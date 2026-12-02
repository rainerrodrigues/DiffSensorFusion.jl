"""
    filter_state_at(f::DEKF, θ, st, traj, k; static = true) -> (x, P)

Filtered state estimate and covariance after the first `k` steps of `traj`
(`k = 0` returns `traj.x0, traj.P0`). Not differentiated: used to warm-start windows.
"""
function filter_state_at(f::DEKF, θ, st, traj, k::Int; static::Bool = true)
    k == 0 && return traj.x0, traj.P0
    sub = (; traj.x0, traj.P0, U = traj.U[1:k], Z = _slice(traj.Z, 1:k))
    r = run_filter(f, θ, st, sub; static)
    return r.X̂[end], r.P̂[end]
end

"""
    random_window(traj, len, rng, f::DEKF, θ, st; warmstart = :filter)

Cut a random length-`len` sub-trajectory out of `traj` for truncated backprop.

The window needs an initial `(x0, P0)` that matches its first step:
- `warmstart = :filter` (default): run the filter with the current parameters `θ` over the
  steps before the window and use its estimate and covariance. Needs no ground truth.
- `warmstart = :truth`: use the true state just before the window with `traj.P0`
  (requires `traj.X`).

Windows starting at step 1 always use `traj.x0, traj.P0`.
"""
function random_window(traj, len::Int, rng::AbstractRNG, f::DEKF, θ, st; warmstart::Symbol = :filter)
    T = nsteps(traj)
    len >= T && return traj
    s = rand(rng, 1:(T - len + 1))
    r = s:(s + len - 1)
    x0, P0 = if s == 1
        traj.x0, traj.P0
    elseif warmstart === :filter
        filter_state_at(f, θ, st, traj, s - 1)
    elseif warmstart === :truth
        haskey(traj, :X) || throw(ArgumentError("warmstart = :truth requires ground truth traj.X"))
        traj.X[s - 1], traj.P0
    else
        throw(ArgumentError("warmstart must be :filter or :truth, got :$warmstart"))
    end
    w = (; x0, P0, U = traj.U[r], Z = _slice(traj.Z, r))
    return haskey(traj, :X) ? merge(w, (; X = traj.X[r])) : w
end

"""
    train(f::DEKF, θ0, st, trajs; kwargs...) -> (θ, losses)

End-to-end training with Optimization.jl + Zygote. Each iteration averages the loss over
`batchsize` trajectories drawn at random (each optionally cut to a random window).

Keyword arguments
- `maxiters = 300`, `lr = 1e-3`, `clip = 1.0` (gradient-norm clip)
- `window = nothing`: length of random sub-trajectories; `nothing` uses full trajectories
- `batchsize = 1`: trajectories (or windows) averaged per gradient step. Raise it when the
  likelihood is flat in some parameters (noise variances, physical constants): with a single
  window the gradient noise can swamp the true gradient and training stalls short of the optimum.
- `warmstart = :filter`: how windows get their initial state (see [`random_window`](@ref))
- `mse_weight = 0.0`, `nll_weight = 1.0`: loss mix (see [`filter_loss`](@ref))
- `cov_lr_scale = 10.0`: learning-rate multiplier for the covariance parameters `q`, `r`.
  They live in log-like units and usually start an order of magnitude or more from the
  truth, while Adam moves each parameter by at most about `lr` per step; without the boost,
  Q and R are typically still drifting when training stops.
- `phys_lr_scale = 10.0`: the same for learnable physical parameters (`θ.f.phys`, `θ.h.phys`).
- `threaded = true`: compute the batch's gradients in parallel on Julia's threads (start Julia
  with `-t auto`). Results are identical to the serial computation.
- `max_nonfinite = 10`: steps with a NaN/Inf loss or gradient are skipped (no parameter update)
  and counted; training stops with an error after this many in a row, and warns at the end if
  any were skipped.
- `rng`, `callback_every = 25`, `verbose = true`

All trajectories are checked with [`validate_trajectory`](@ref) before training starts.
Returns the parameters after the last iteration (not the iterate with the lowest batch loss,
which would compare losses on different random batches).
"""
function train(f::DEKF, θ0, st, trajs::AbstractVector;
               maxiters::Int = 300, lr = 1e-3, clip = 1.0, window = nothing,
               mse_weight = 0.0, nll_weight = 1.0, warmstart::Symbol = :filter, cov_lr_scale = 10.0,
               phys_lr_scale = 10.0, batchsize::Int = 1, threaded::Bool = true, max_nonfinite::Int = 10,
               rng::AbstractRNG = Random.default_rng(), callback_every::Int = 25, verbose::Bool = true)
    batchsize >= 1 || throw(ArgumentError("batchsize must be ≥ 1"))
    isempty(trajs) && throw(ArgumentError("no trajectories to train on"))
    for (i, t) in enumerate(trajs)
        validate_trajectory(f, t; label = "trajs[$i]")
        mse_weight > 0 && !haskey(t, :X) &&
            throw(ArgumentError("trajs[$i] has no ground truth X, but mse_weight > 0"))
    end
    # Stochastic minibatch of (windowed) trajectories, drawn outside the loss so the loss
    # closure stays pure for Zygote.
    batch = Ref([trajs[1]])
    function resample!(θ)
        batch[] = map(1:batchsize) do _
            t = rand(rng, trajs)
            isnothing(window) ? t : random_window(t, window, rng, f, θ, st; warmstart)
        end
    end
    resample!(θ0)

    # Per-group learning rate: optimise φ = θ ./ scale. Adam's step is invariant to gradient
    # scale, so a step of ~lr in φ is a step of ~scale·lr in θ for the covariance block.
    scale = one.(θ0)
    scale.q .= cov_lr_scale
    scale.r .= cov_lr_scale
    scale.f.phys .= phys_lr_scale
    if is_multisensor(f)
        foreach(s -> getproperty(scale.h, s).phys .= phys_lr_scale, sensor_names(f))
    else
        scale.h.phys .= phys_lr_scale
    end
    # Loss and gradient of one batch element, w.r.t. the scaled parameters φ
    element_loss(φ, b) = filter_loss(f, φ .* scale, st, b; mse_weight, nll_weight)
    function element_value_and_grad(φ, b)
        r = Zygote.withgradient(ϕ -> element_loss(ϕ, b), φ)
        g = r.grad[1]
        return r.val, g === nothing ? zero(φ) : g
    end
    # Batch average; elements run in parallel when threads are available. Summing in batch
    # order keeps the result identical to the serial computation.
    function batch_value_and_grad(φ)
        b = batch[]
        results = if threaded && length(b) > 1 && Threads.nthreads() > 1
            fetch.([Threads.@spawn element_value_and_grad(φ, bi) for bi in b])
        else
            [element_value_and_grad(φ, bi) for bi in b]
        end
        n = length(results)
        return sum(first, results) / n, sum(last, results) ./ n
    end

    losses = Float64[]
    iter = Ref(0)
    skipped = Ref(0)
    streak = Ref(0)
    function fg!(G, φ, _ = nothing)
        l, g = batch_value_and_grad(φ)
        G .= g
        # Optimisers already skips the update when G is non-finite; make it visible and bounded
        if isfinite(l) && all(isfinite, G)
            streak[] = 0
        else
            skipped[] += 1
            streak[] += 1
            G .= NaN   # ensures the update is skipped even if only the loss was non-finite
            streak[] >= max_nonfinite && error(
                "Training stopped: $(streak[]) consecutive steps had a NaN/Inf loss or gradient " *
                "(last at iteration $(iter[] + 1)). The data passed validation, so check the initial " *
                "parameters (e.g. Q0/R0 far too small, physical parameters out of range) and the " *
                "physics/sensor functions for values where they return NaN.")
        end
        return l
    end
    loss(φ, _) = batch_value_and_grad(φ)[1]
    grad!(G, φ, p = nothing) = (fg!(G, φ); G)

    function cb(state, l)
        iter[] += 1
        push!(losses, l)
        if verbose && (iter[] % callback_every == 0 || iter[] == 1)
            @info "iter $(iter[])" loss = round(l; sigdigits = 5)
        end
        resample!(state.u .* scale)   # warm-start the next window with the current parameters
        return false
    end

    optf = OptimizationFunction(loss, AutoZygote(); grad = grad!, fg = fg!)
    prob = OptimizationProblem(optf, θ0 ./ scale)
    opt = OptimiserChain(ClipNorm(clip), Adam(lr))
    # save_best = false: Optimization's default returns the iterate with the lowest loss, but
    # each iteration's loss is on a different random batch, so those losses aren't comparable
    # and "best" would just be the iterate that drew the easiest batch. Return the final one.
    res = solve(prob, opt; maxiters, callback = cb, save_best = false)
    skipped[] > 0 && @warn "Skipped $(skipped[]) of $(iter[]) steps because of a NaN/Inf loss or gradient"
    return res.u .* scale, losses
end
