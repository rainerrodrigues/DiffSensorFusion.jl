"""
    random_window(traj, len, rng; x0_from_truth = true)

Cut a random length-`len` sub-trajectory out of `traj` for truncated backprop.
If ground truth is available and `x0_from_truth`, the window's initial state is the
true state just before the window; otherwise the original `x0` is kept (only sensible
for windows starting at 1).
"""
function random_window(traj, len::Int, rng::AbstractRNG; x0_from_truth::Bool = true)
    T = length(traj.Z)
    len >= T && return traj
    s = rand(rng, 1:(T - len + 1))
    r = s:(s + len - 1)
    x0 = (s > 1 && x0_from_truth && haskey(traj, :X)) ? traj.X[s - 1] : traj.x0
    w = (; x0, P0 = traj.P0, U = traj.U[r], Z = traj.Z[r])
    return haskey(traj, :X) ? merge(w, (; X = traj.X[r])) : w
end

"""
    train(f::DEKF, θ0, st, trajs; kwargs...) -> (θ, losses)

End-to-end training with Optimization.jl + Zygote. Each iteration samples one
trajectory (and optionally a random window of it).

Keyword arguments
- `maxiters = 300`, `lr = 1e-3`, `clip = 1.0` (gradient-norm clip)
- `window = nothing`: length of random sub-trajectories; `nothing` uses full trajectories
- `mse_weight = 0.0`, `nll_weight = 1.0`: loss mix (see [`filter_loss`](@ref))
- `rng`, `callback_every = 25`, `verbose = true`
"""
function train(f::DEKF, θ0, st, trajs::AbstractVector;
               maxiters::Int = 300, lr = 1e-3, clip = 1.0, window = nothing,
               mse_weight = 0.0, nll_weight = 1.0,
               rng::AbstractRNG = Random.default_rng(), callback_every::Int = 25, verbose::Bool = true)
    # Stochastic minibatch: one (windowed) trajectory per iteration, drawn here so
    # the loss closure stays pure for Zygote.
    batch = Ref(trajs[1])
    resample!() = (t = rand(rng, trajs); batch[] = isnothing(window) ? t : random_window(t, window, rng))
    resample!()

    loss(θ, _) = filter_loss(f, θ, st, batch[]; mse_weight, nll_weight)

    losses = Float64[]
    iter = Ref(0)
    function cb(state, l)
        iter[] += 1
        push!(losses, l)
        if verbose && (iter[] % callback_every == 0 || iter[] == 1)
            @info "iter $(iter[])" loss = round(l; sigdigits = 5)
        end
        resample!()
        return false
    end

    optf = OptimizationFunction(loss, AutoZygote())
    prob = OptimizationProblem(optf, θ0)
    opt = OptimiserChain(ClipNorm(clip), Adam(lr))
    res = solve(prob, opt; maxiters, callback = cb)
    return res.u, losses
end
