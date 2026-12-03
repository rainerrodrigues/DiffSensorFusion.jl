#=
Trajectory data: a NamedTuple `(; x0, P0, U, Z)` with optional ground truth `X`.
`Z[k]` may be missing (`nothing`, or a vector containing NaN) when the sensor had no
reading at step k; the filter then only predicts. With several sensors, `Z` is a NamedTuple
of such vectors, one per sensor (any order), each as long as `U`.
=#

"""Number of time steps of a trajectory (`length(traj.U)`)."""
nsteps(traj) = length(traj.U)

"""
    sensor_data(f::DEKF, Z)

`Z` itself for a single-sensor filter; for a multi-sensor filter, the per-sensor measurement
vectors as a NamedTuple in the filter's sensor order (so the data may list sensors in any order).
"""
sensor_data(f::DEKF, Z) = is_multisensor(f) ? NamedTuple{sensor_names(f)}(map(k -> Z[k], sensor_names(f))) : Z
ChainRulesCore.@non_differentiable sensor_data(::Any, ::Any)

# time slicing of the measurement container (one vector, or a NamedTuple of vectors)
_slice(Z::NamedTuple, r) = map(z -> z[r], Z)
_slice(Z::AbstractVector, r) = Z[r]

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
For a multi-sensor filter, `Z` must name exactly the filter's sensors.
Called automatically by [`filter_loss`](@ref), [`run_filter`](@ref) and [`train`](@ref).
"""
function validate_trajectory(f::DEKF, traj; label = "trajectory")
    for k in (:x0, :P0, :U, :Z)
        haskey(traj, k) ||
            throw(ArgumentError("$label is missing field `$k` (expected x0, P0, U, Z and optionally X)"))
    end
    n, c = state_dim(f), f.transition.ctrl_dim
    T = nsteps(traj)
    T >= 1 || throw(ArgumentError("$label has no steps (U is empty)"))
    hasX = haskey(traj, :X)
    hasX && length(traj.X) != T && throw(DimensionMismatch("$label: X has $(length(traj.X)) steps but U has $T"))

    # measurements: one vector, or one per named sensor
    if is_multisensor(f)
        traj.Z isa NamedTuple ||
            throw(ArgumentError("$label: Z must be a NamedTuple with one measurement vector per sensor $(sensor_names(f))"))
        sort(collect(keys(traj.Z))) == sort(collect(sensor_names(f))) ||
            throw(ArgumentError("$label: Z has sensors $(keys(traj.Z)), the filter has $(sensor_names(f))"))
        for s in sensor_names(f)
            _validate_measurements(traj.Z[s], T, f.observation[s].meas_dim, "$label: Z.$s")
        end
    else
        traj.Z isa NamedTuple &&
            throw(ArgumentError("$label: Z is a NamedTuple of sensors, but the filter has a single sensor"))
        _validate_measurements(traj.Z, T, meas_dim(f), "$label: Z")
    end

    length(traj.x0) == n || throw(DimensionMismatch("$label: x0 has length $(length(traj.x0)), state dimension is $n"))
    size(traj.P0) == (n, n) || throw(DimensionMismatch("$label: P0 is $(size(traj.P0)), expected ($n, $n)"))
    all(isfinite, traj.x0) || throw(ArgumentError("$label: x0 contains NaN or Inf"))
    all(isfinite, traj.P0) || throw(ArgumentError("$label: P0 contains NaN or Inf"))

    for k in 1:T
        u = traj.U[k]
        length(u) == c || throw(DimensionMismatch("$label: U[$k] has length $(length(u)), control dimension is $c"))
        all(isfinite, u) || throw(ArgumentError("$label: U[$k] contains NaN or Inf"))
        if hasX
            xk = traj.X[k]
            length(xk) == n || throw(DimensionMismatch("$label: X[$k] has length $(length(xk)), state dimension is $n"))
            all(isfinite, xk) || throw(ArgumentError("$label: X[$k] contains NaN or Inf"))
        end
    end
    return nothing
end
ChainRulesCore.@non_differentiable validate_trajectory(::Any, ::Any)

function _validate_measurements(Z, T, m, label)
    Z isa AbstractVector || throw(ArgumentError("$label must be a vector of measurements"))
    length(Z) == T || throw(DimensionMismatch("$(label) has $(length(Z)) steps but U has $T"))
    for (k, z) in enumerate(Z)
        z === nothing && continue
        length(z) == m || throw(DimensionMismatch("$(label)[$k] has length $(length(z)), measurement dimension is $m"))
        any(isinf, z) && throw(ArgumentError("$(label)[$k] contains Inf (use `nothing` or NaN for a missing reading)"))
    end
end
