#=
Trajectory data: a NamedTuple `(; x0, P0, U, Z)` with optional ground truth `X`.
`Z[k]` may be missing (`nothing`, or a vector containing NaN) when the sensor had no
reading at step k; the filter then only predicts.
=#

"""
    is_missing_measurement(z)

`true` if `z` is `nothing` or contains a NaN: the filter skips the update for that step.
A measurement with some NaN components is treated as missing entirely.
"""
is_missing_measurement(::Nothing) = true
is_missing_measurement(z) = any(isnan, z)
ChainRulesCore.@non_differentiable is_missing_measurement(::Any)

"""
    validate_trajectory(f::DEKF, traj; label = "trajectory")

Check that `traj` fits the filter `f` and throw an error that names the problem if not:
required fields, matching lengths of `U`, `Z` (and `X`), dimensions of `x0`, `P0`, every
`U[k]`, `Z[k]` and `X[k]`, and that everything except missing measurements is finite.
Called automatically by [`filter_loss`](@ref), [`run_filter`](@ref) and [`train`](@ref).
"""
function validate_trajectory(f::DEKF, traj; label = "trajectory")
    for k in (:x0, :P0, :U, :Z)
        haskey(traj, k) ||
            throw(ArgumentError("$label is missing field `$k` (expected x0, P0, U, Z and optionally X)"))
    end
    n, m, c = state_dim(f), meas_dim(f), f.transition.ctrl_dim
    T = length(traj.Z)
    T >= 1 || throw(ArgumentError("$label has no steps (Z is empty)"))
    length(traj.U) == T || throw(DimensionMismatch("$label: U has $(length(traj.U)) steps but Z has $T"))
    hasX = haskey(traj, :X)
    hasX && length(traj.X) != T && throw(DimensionMismatch("$label: X has $(length(traj.X)) steps but Z has $T"))

    length(traj.x0) == n || throw(DimensionMismatch("$label: x0 has length $(length(traj.x0)), state dimension is $n"))
    size(traj.P0) == (n, n) || throw(DimensionMismatch("$label: P0 is $(size(traj.P0)), expected ($n, $n)"))
    all(isfinite, traj.x0) || throw(ArgumentError("$label: x0 contains NaN or Inf"))
    all(isfinite, traj.P0) || throw(ArgumentError("$label: P0 contains NaN or Inf"))

    for k in 1:T
        u = traj.U[k]
        length(u) == c || throw(DimensionMismatch("$label: U[$k] has length $(length(u)), control dimension is $c"))
        all(isfinite, u) || throw(ArgumentError("$label: U[$k] contains NaN or Inf"))
        z = traj.Z[k]
        if z !== nothing
            length(z) == m || throw(DimensionMismatch("$label: Z[$k] has length $(length(z)), measurement dimension is $m"))
            any(isinf, z) && throw(ArgumentError("$label: Z[$k] contains Inf (use `nothing` or NaN for a missing reading)"))
        end
        if hasX
            xk = traj.X[k]
            length(xk) == n || throw(DimensionMismatch("$label: X[$k] has length $(length(xk)), state dimension is $n"))
            all(isfinite, xk) || throw(ArgumentError("$label: X[$k] contains NaN or Inf"))
        end
    end
    return nothing
end
ChainRulesCore.@non_differentiable validate_trajectory(::Any, ::Any)
