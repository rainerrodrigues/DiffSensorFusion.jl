# Trajectory container and windowing for truncated backpropagation.

"""
    Trajectory(x0, P0, U, Z; X = nothing, dt = 1.0)
    Trajectory(x0, P0, U, Z, X, dt)

A sequence of `T` steps. The time convention is

    x_k = f(x_{k-1}, U[k]),   Z[k] ≈ h(x_k),   X[k] = true x_k   (k = 1..T)

* `x0`, `P0`: prior mean and covariance at time 0.
* `U`: vector of control inputs.
* `Z`: vector of measurements; an entry can be `nothing` (no measurement at that
  step, e.g. for a slower sensor). The filter then only predicts.
* `X`: ground-truth states, or `nothing` for self-supervised training.
* `dt`: sample time.

The constructor checks that the lengths and sizes are consistent.
"""
struct Trajectory{V, M, UT, ZT, XT, D}
    x0::V
    P0::M
    U::UT
    Z::ZT
    X::XT
    dt::D
    function Trajectory(x0::V, P0::M, U::UT, Z::ZT, X::XT, dt::D) where {V, M, UT, ZT, XT, D}
        n = length(x0)
        size(P0) == (n, n) || throw(DimensionMismatch("P0 is $(size(P0)), expected ($n, $n) for a state of length $n"))
        length(U) == length(Z) || throw(DimensionMismatch("U has $(length(U)) steps but Z has $(length(Z))"))
        X === nothing || length(X) == length(Z) ||
            throw(DimensionMismatch("X has $(length(X)) steps but Z has $(length(Z))"))
        isempty(Z) && throw(ArgumentError("a trajectory needs at least one step"))
        dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
        all(isfinite, x0) && all(isfinite, P0) || throw(ArgumentError("x0 and P0 must be finite"))
        return new{V, M, UT, ZT, XT, D}(x0, P0, U, Z, X, dt)
    end
end

Trajectory(x0, P0, U, Z; X = nothing, dt = 1.0) = Trajectory(x0, P0, U, Z, X, dt)

Base.length(t::Trajectory) = length(t.Z)

function Base.show(io::IO, t::Trajectory)
    nmeas = count(!isnothing, t.Z)
    print(io, "Trajectory(", length(t), " steps, dt = ", t.dt, ", ", nmeas, " measurements",
          t.X === nothing ? "" : ", with ground truth", ")")
end

"""
    window(traj, k0, len; warmstart = nothing, P0 = traj.P0)

The `len`-step sub-trajectory starting at step `k0`. Its controls, measurements and
ground truth are views, so nothing is copied. A window with `k0 > 1` is initialised
from:

* `warmstart` (a [`FilterResult`](@ref) from a previous run): mean
  `warmstart.x[k0-1]` and covariance `warmstart.P[k0-1]`; otherwise
* ground truth `traj.X[k0-1]` with covariance `P0`, when available.
"""
function window(traj::Trajectory, k0::Integer, len::Integer; warmstart = nothing, P0 = traj.P0)
    T = length(traj)
    1 <= len <= T || throw(ArgumentError("window length $len must be in 1:$T"))
    1 <= k0 <= T - len + 1 || throw(ArgumentError("window start $k0 must be in 1:$(T - len + 1)"))
    r = k0:(k0 + len - 1)
    if k0 == 1
        x0, P = traj.x0, traj.P0
    elseif warmstart !== nothing
        isempty(warmstart.P) && throw(ArgumentError("warmstart was run with store_covariances = false"))
        x0, P = warmstart.x[k0 - 1], warmstart.P[k0 - 1]
    elseif traj.X !== nothing
        x0, P = traj.X[k0 - 1], P0
    else
        throw(ArgumentError("a window starting at step $k0 needs `warmstart` or ground truth `X`"))
    end
    X = traj.X === nothing ? nothing : view(traj.X, r)
    return Trajectory(x0, P, view(traj.U, r), view(traj.Z, r), X, traj.dt)
end

"""
    subsequences(traj, len; stride = len, kwargs...)

Split a trajectory into windows of `len` steps (see [`window`](@ref) for the keyword
arguments and how each window is initialised).
"""
function subsequences(traj::Trajectory, len::Integer; stride::Integer = len, kwargs...)
    stride >= 1 || throw(ArgumentError("stride must be ≥ 1, got $stride"))
    return [window(traj, k0, len; kwargs...) for k0 in 1:stride:(length(traj) - len + 1)]
end

"""
    random_windows(rng, data, len, count; kwargs...)

Sample `count` windows of length `len`, uniformly over every possible start position
in the dataset. Trajectories shorter than `len` are skipped. Only the sampled windows
are built, and they are views (see [`window`](@ref)).
"""
function random_windows(rng::AbstractRNG, data, len::Integer, count::Integer; kwargs...)
    starts = [max(length(t) - len + 1, 0) for t in data]   # valid starts per trajectory
    total = sum(starts)
    total > 0 || throw(ArgumentError("no trajectory has at least $len steps"))
    cum = cumsum(starts)
    return map(1:count) do _
        s = rand(rng, 1:total)
        i = searchsortedfirst(cum, s)
        k0 = s - (i == 1 ? 0 : cum[i - 1])
        window(data[i], k0, len; kwargs...)
    end
end
