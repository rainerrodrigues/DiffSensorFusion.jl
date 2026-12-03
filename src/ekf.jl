"""
    ekf_step(x, P, u, z, f::DEKF, θ, st, Q, R)

One out-of-place (Zygote-safe) EKF predict–update step.

If `z` is missing (`nothing`, or contains NaN; see [`is_missing_measurement`](@ref)), only the
prediction is made and `y`, `S` are `nothing`.

For a multi-sensor filter, `z` and `R` are NamedTuples with one entry per sensor; every sensor
with a reading updates in turn (see [`update_step`](@ref)), and `y`, `S` are NamedTuples.

Works with plain `Vector`/`Matrix` or with `SVector`/`SMatrix` (`x::SVector{n}`,
`z::SVector{m}`, static `P`, `Q`, `R`): the output sizes are read off the types of `x`
and `z`, so the static path is type-stable and the matrix algebra is allocation-free.

Physics Jacobians use [`value_and_jacobian`](@ref); network Jacobians use
[`nn_value_and_jacobian`](@ref). Both have hand-written rrules, so an outer Zygote pass
differentiates correctly through the Jacobians.

Returns a NamedTuple `(x, P, x_pred, P_pred, y, S)`.
"""
function ekf_step(x, P, u, z, f::DEKF, θ, st, Q, R)
    x_pred, P_pred = predict_step(x, P, u, f, θ, st, Q)
    if is_multisensor(f)
        names = sensor_names(f)
        obs, ps, sts = values(f.observation), map(k -> getproperty(θ.h, k), names), values(st.h)
        xu, Pu, ups = _update_sequential(x_pred, P_pred, obs, values(z), ps, sts, values(R))
        y = NamedTuple{names}(map(r -> r.y, ups))
        S = NamedTuple{names}(map(r -> r.S, ups))
        return (; x = xu, P = Pu, x_pred, P_pred, y, S)
    end
    up = update_step(x_pred, P_pred, z, f.observation, θ.h, st.h, R)
    return _with_prediction(up, x_pred, P_pred)
end

# Function barrier: `up` is one of two concrete NamedTuples (reading present or missing).
# Building the result inside a call keeps each return type concrete; building it inline
# gives a NamedTuple with Union fields, which Julia 1.10 can't infer and heap-allocates.
_with_prediction(up, x_pred, P_pred) = (; x = up.x, P = up.P, x_pred, P_pred, y = up.y, S = up.S)

# Hot path for the loss: one step returning (x, P, nll) with concrete types whether or not
# readings are missing, so the loss loop stays type-stable (and allocation-free when static).
function _loss_step(x, P, u, z, f::DEKF, θ, st, Q, R)
    x_pred, P_pred = predict_step(x, P, u, f, θ, st, Q)
    if is_multisensor(f)
        names = sensor_names(f)
        obs, ps, sts = values(f.observation), map(k -> getproperty(θ.h, k), names), values(st.h)
        return _update_nll(x_pred, P_pred, obs, values(z), ps, sts, values(R))
    end
    up = update_step(x_pred, P_pred, z, f.observation, θ.h, st.h, R)
    return up.x, up.P, _nll_or_zero(up)
end

_nll_or_zero(up) = up.y === nothing ? zero(eltype(up.x)) : innovation_nll(up.y, up.S)

_update_nll(x, P, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = (x, P, zero(eltype(x)))
function _update_nll(x, P, obs::Tuple, zs::Tuple, ps::Tuple, sts::Tuple, Rs::Tuple)
    up = update_step(x, P, first(zs), first(obs), first(ps), first(sts), first(Rs))
    xr, Pr, nll = _update_nll(up.x, up.P, Base.tail(obs), Base.tail(zs), Base.tail(ps),
                              Base.tail(sts), Base.tail(Rs))
    return xr, Pr, _nll_or_zero(up) + nll
end

"""
    predict_step(x, P, u, f::DEKF, θ, st, Q) -> (x_pred, P_pred)

EKF prediction only: `x⁻ = f(x, u)`, `P⁻ = F P Fᵀ + Q` with `F = ∂f/∂x`.
"""
function predict_step(x, P, u, f::DEKF, θ, st, Q)
    x_pred, F = transition_and_jacobian(f.transition, x, u, θ.f, st.f)
    return x_pred, symmetrize(F * P * F' + Q)
end

"""
    update_step(x_pred, P_pred, z, obs::HybridObservation, ps, st, R) -> (; x, P, y, S)

EKF measurement update with one sensor (parameters `ps`, Lux state `st`, noise `R`).
A missing `z` leaves the prediction unchanged and returns `y = S = nothing`.
"""
function update_step(x_pred, P_pred, z, obs::HybridObservation, ps, st, R)
    is_missing_measurement(z) && return (; x = x_pred, P = P_pred, y = nothing, S = nothing)

    # Predicted measurement and H = ∂h/∂x
    z_pred, H = observation_and_jacobian(obs, _outval(z), x_pred, ps, st)

    # Innovation (model-specific, e.g. angle-wrapped) and its covariance
    y = obs.residual(z, z_pred)
    S = symmetrize(H * P_pred * H' + R)

    # Kalman gain via a linear solve (K = P⁻Hᵀ S⁻¹, using symmetry of S and P⁻)
    K = (S \ (H * P_pred))'

    # Joseph-form update: keeps P symmetric PSD under roundoff
    x_post = x_pred + K * y
    A = I - K * H
    P_post = symmetrize(A * P_pred * A' + K * R * K')
    return (; x = x_post, P = P_post, y, S)
end

# Sequential update over sensors (aligned tuples), recursing so each sensor's types stay
# concrete. Returns the final (x, P) and a tuple of (y, S) per sensor.
_update_sequential(x, P, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = (x, P, ())
function _update_sequential(x, P, obs::Tuple, zs::Tuple, ps::Tuple, sts::Tuple, Rs::Tuple)
    up = update_step(x, P, first(zs), first(obs), first(ps), first(sts), first(Rs))
    xr, Pr, rest = _update_sequential(up.x, up.P, Base.tail(obs), Base.tail(zs), Base.tail(ps),
                                      Base.tail(sts), Base.tail(Rs))
    return xr, Pr, ((; y = up.y, S = up.S), rest...)
end

symmetrize(A) = (A + A') / 2

# Static/dense conversion selected by a size tag (`Val(n)` = static, `nothing` = dense)
_cv(::Val{N}, v) where {N} = static_vec(Val(N), v)
_cv(::Nothing, v) = v
_cm(::Val{N}, ::Val{M}, A) where {N, M} = static_mat(Val(N), Val(M), A)
_cm(::Nothing, ::Nothing, A) = A
# measurements may be missing: those become `nothing` (predict-only step)
_cvz(md, z) = is_missing_measurement(z) ? nothing : _cv(md, z)

# Measurement / R conversions for one sensor (md = Val or nothing) or several (NamedTuple of md)
_meas_at(md::NamedTuple, Z::NamedTuple, k) = map((m, Zs) -> _cvz(m, Zs[k]), md, Z)
_meas_at(md, Z, k) = _cvz(md, Z[k])
_conv_R(md::NamedTuple, R::NamedTuple) = map((m, r) -> _cm(m, m, r), md, R)
_conv_R(md, R) = _cm(md, md, R)

function _dims(f::DEKF, static::Bool)
    md = if is_multisensor(f)
        static ? map(o -> Val(o.meas_dim), f.observation) : map(_ -> nothing, f.observation)
    else
        static ? Val(meas_dim(f)) : nothing
    end
    return static ? (Val(state_dim(f)), md, Val(f.transition.ctrl_dim)) : (nothing, md, nothing)
end

"""
    innovation_nll(y, S)

Gaussian negative log-likelihood of the innovation (dropping the constant):
`½(log det S + yᵀS⁻¹y)`.
"""
innovation_nll(y, S) = (_logdet(S) + dot(y, S \ y)) / 2

# NLL of one step: zero for a missing reading; summed over sensors for a multi-sensor step
_step_nll(::Nothing, ::Nothing) = 0.0
_step_nll(y::NamedTuple, S::NamedTuple) = sum(map(_step_nll, values(y), values(S)))
_step_nll(y, S) = innovation_nll(y, S)

# ChainRules' logdet rule is for strided matrices; det's rule is generic. S is SPD and small.
_logdet(S::StaticMatrix) = log(det(S))
_logdet(S) = logdet(S)

"""
    filter_loss(f::DEKF, θ, st, traj; mse_weight = 0.0, nll_weight = 1.0, static = true)

Run the dEKF over one trajectory and return the mean per-step loss
`nll_weight * NLL(innovations) + mse_weight * ‖x̂ - x_true‖²`. With several sensors, the
NLL of a step sums over the sensors that had a reading.

`traj` is a NamedTuple with fields `x0`, `P0`, `U`, `Z` (vectors of vectors; for several
sensors `Z` is a NamedTuple of them) and optionally `X` (ground-truth states, required when
`mse_weight > 0`).
`static = true` runs the filter on `SVector`/`SMatrix` (recommended for small states,
roughly n ≤ 20); `static = false` uses heap arrays.
The loop accumulates a scalar instead of mutating arrays, so Zygote can differentiate it.
"""
function filter_loss(f::DEKF, θ, st, traj; mse_weight = 0.0, nll_weight = 1.0, static::Bool = true)
    mse_weight > 0 && !haskey(traj, :X) && throw(ArgumentError("mse_weight > 0 requires ground truth traj.X"))
    validate_trajectory(f, traj)
    return _filter_loss(f, θ, st, traj, sensor_data(f, traj.Z), _dims(f, static)..., mse_weight, nll_weight)
end

function _filter_loss(f::DEKF, θ, st, traj, Z, nd, md, cd, mse_weight, nll_weight)
    Q0, R0 = noise_covariances(f, θ)
    # Function barrier: the loop below is compiled for the concrete types of Q, R, x and P
    # (Julia 1.10 can't infer noise_covariances' result, which would otherwise make every
    # step dynamically dispatched and heap-allocating).
    return _filter_loop(f, θ, st, traj, Z, md, cd, nd, _cm(nd, nd, Q0), _conv_R(md, R0),
                        _cv(nd, traj.x0), _cm(nd, nd, traj.P0), mse_weight, nll_weight)
end

function _filter_loop(f::DEKF, θ, st, traj, Z, md, cd, nd, Q, R, x, P, mse_weight, nll_weight)
    total = zero(eltype(θ))
    T = nsteps(traj)
    for k in 1:T
        x, P, nll = _loss_step(x, P, _cv(cd, traj.U[k]), _meas_at(md, Z, k), f, θ, st, Q, R)
        if nll_weight != 0          # missing readings contribute no likelihood term
            total += nll_weight * nll
        end
        if mse_weight != 0
            total += mse_weight * sum(abs2, x - _cv(nd, traj.X[k]))
        end
    end
    return total / T
end

"""
    run_filter(f::DEKF, θ, st, traj; static = true)

Non-differentiable convenience rollout that records the filtered estimates.
Returns `(; X̂, P̂, innovations, S)` as vectors (of `Vector`s / `Matrix`es) over time.
At steps with a missing measurement, `innovations[k]` and `S[k]` are filled with NaN.
For a multi-sensor filter, `innovations` and `S` are NamedTuples with one such vector per sensor.
"""
function run_filter(f::DEKF, θ, st, traj; static::Bool = true)
    validate_trajectory(f, traj)
    return _run_filter(f, θ, st, traj, sensor_data(f, traj.Z), _dims(f, static)...)
end

function _run_filter(f::DEKF, θ, st, traj, Z, nd, md, cd)
    Q0, R0 = noise_covariances(f, θ)
    return _run_loop(f, θ, st, traj, Z, md, cd, _cm(nd, nd, Q0), _conv_R(md, R0),
                     _cv(nd, traj.x0), _cm(nd, nd, traj.P0))   # function barrier, as above
end

function _run_loop(f::DEKF, θ, st, traj, Z, md, cd, Q, R, x, P)
    X̂, P̂, Ys, Ss = Vector{Float64}[], Matrix{Float64}[], Any[], Any[]
    for k in 1:nsteps(traj)
        out = ekf_step(x, P, _cv(cd, traj.U[k]), _meas_at(md, Z, k), f, θ, st, Q, R)
        x, P = out.x, out.P
        push!(X̂, Vector(x)); push!(P̂, Matrix(P)); push!(Ys, out.y); push!(Ss, out.S)
    end
    if is_multisensor(f)
        names = sensor_names(f)
        innov = NamedTuple{names}(map(s -> _dense_innov([getproperty(y, s) for y in Ys], meas_dim(f)[s]), names))
        S = NamedTuple{names}(map(s -> _dense_cov([getproperty(c, s) for c in Ss], meas_dim(f)[s]), names))
        return (; X̂, P̂, innovations = innov, S)
    end
    return (; X̂, P̂, innovations = _dense_innov(Ys, meas_dim(f)), S = _dense_cov(Ss, meas_dim(f)))
end

_dense_innov(Ys, m) = [y === nothing ? fill(NaN, m) : Vector{Float64}(y) for y in Ys]
_dense_cov(Ss, m) = [S === nothing ? fill(NaN, m, m) : Matrix{Float64}(S) for S in Ss]

"""
    state_rmse(X̂, X; idx = :)

Root-mean-square error between estimated and true state sequences, over components `idx`.
"""
function state_rmse(X̂, X; idx = Colon())
    return sqrt(sum(sum(abs2, (x̂ .- x)[idx]) for (x̂, x) in zip(X̂, X)) / length(X))
end
