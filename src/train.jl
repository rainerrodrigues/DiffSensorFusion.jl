"""
    filter_state_at(f::DEKF, θ, st, traj, k; static = true) -> (x, P)

Filtered state estimate and covariance after the first `k` steps of `traj`
(`k = 0` returns `traj.x0, traj.P0`). Not differentiated: used to warm-start windows.
"""
function filter_state_at(f::DEKF, θ, st, traj, k::Int; static::Bool = true)
    k == 0 && return traj.x0, traj.P0
    sub = (; traj.x0, traj.P0, U = traj.U[1:k], Z = traj.Z[1:k])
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
    T = length(traj.Z)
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
    w = (; x0, P0, U = traj.U[r], Z = traj.Z[r])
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
- `rng`, `callback_every = 25`, `verbose = true`
"""
function train(f::DEKF, θ0, st, trajs::AbstractVector;
               maxiters::Int = 300, lr = 1e-3, clip = 1.0, window = nothing,
               mse_weight = 0.0, nll_weight = 1.0, warmstart::Symbol = :filter, cov_lr_scale = 10.0,
               phys_lr_scale = 10.0, batchsize::Int = 1,
               rng::AbstractRNG = Random.default_rng(), callback_every::Int = 25, verbose::Bool = true)
    batchsize >= 1 || throw(ArgumentError("batchsize must be ≥ 1"))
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
    scale.h.phys .= phys_lr_scale
    loss(φ, _) = (θ = φ .* scale;
                  sum(map(b -> filter_loss(f, θ, st, b; mse_weight, nll_weight), batch[])) / length(batch[]))

    losses = Float64[]
    iter = Ref(0)
    function cb(state, l)
        iter[] += 1
        push!(losses, l)
        if verbose && (iter[] % callback_every == 0 || iter[] == 1)
            @info "iter $(iter[])" loss = round(l; sigdigits = 5)
        end
        resample!(state.u .* scale)   # warm-start the next window with the current parameters
        return false
    end

    optf = OptimizationFunction(loss, AutoZygote())
    prob = OptimizationProblem(optf, θ0 ./ scale)
    opt = OptimiserChain(ClipNorm(clip), Adam(lr))
    res = solve(prob, opt; maxiters, callback = cb)
    return res.u .* scale, losses
end
