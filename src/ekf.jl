"""
    ekf_step(x, P, u, z, f::DEKF, θ, st, Q, R)

One out-of-place (Zygote-safe) EKF predict–update step.

If `z` is missing (`nothing`, or contains NaN; see [`is_missing_measurement`](@ref)), only the
prediction is made and `y`, `S` are `nothing`.

Works with plain `Vector`/`Matrix` or with `SVector`/`SMatrix` (`x::SVector{n}`,
`z::SVector{m}`, static `P`, `Q`, `R`): the output sizes are read off the types of `x`
and `z`, so the static path is type-stable and the matrix algebra is allocation-free.

Physics Jacobians use [`value_and_jacobian`](@ref); network Jacobians use
`ForwardDiff.jacobian` on a `StatefulLuxLayer`, which Lux turns into correct nested AD
under an outer Zygote pass.

Returns a NamedTuple `(x, P, x_pred, P_pred, y, S)`.
"""
function ekf_step(x, P, u, z, f::DEKF, θ, st, Q, R)
    # 1. Predict: x⁻ = f(x, u), P⁻ = F P Fᵀ + Q
    x_pred, P_pred = predict_step(x, P, u, f, θ, st, Q)
    is_missing_measurement(z) && return (; x = x_pred, P = P_pred, x_pred, P_pred, y = nothing, S = nothing)

    # 2. Predicted measurement and H = ∂h/∂x
    z_pred, H = observation_and_jacobian(f.observation, _outval(z), x_pred, θ.h, st.h)

    # 3. Innovation (model-specific, e.g. angle-wrapped) and its covariance
    y = f.observation.residual(z, z_pred)
    S = symmetrize(H * P_pred * H' + R)

    # 4. Kalman gain via a linear solve (K = P⁻Hᵀ S⁻¹, using symmetry of S and P⁻)
    K = (S \ (H * P_pred))'

    # 5. Joseph-form update: keeps P symmetric PSD under roundoff
    x_post = x_pred + K * y
    A = I - K * H
    P_post = symmetrize(A * P_pred * A' + K * R * K')

    return (; x = x_post, P = P_post, x_pred, P_pred, y, S)
end

"""
    predict_step(x, P, u, f::DEKF, θ, st, Q) -> (x_pred, P_pred)

EKF prediction only: `x⁻ = f(x, u)`, `P⁻ = F P Fᵀ + Q` with `F = ∂f/∂x`.
"""
function predict_step(x, P, u, f::DEKF, θ, st, Q)
    x_pred, F = transition_and_jacobian(f.transition, x, u, θ.f, st.f)
    return x_pred, symmetrize(F * P * F' + Q)
end

symmetrize(A) = (A + A') / 2

# Static/dense conversion selected by a size tag (`Val(n)` = static, `nothing` = dense)
_cv(::Val{N}, v) where {N} = static_vec(Val(N), v)
_cv(::Nothing, v) = v
_cm(::Val{N}, ::Val{M}, A) where {N, M} = static_mat(Val(N), Val(M), A)
_cm(::Nothing, ::Nothing, A) = A
# measurements may be missing: those become `nothing` (predict-only step)
_cvz(md, z) = is_missing_measurement(z) ? nothing : _cv(md, z)

_dims(f::DEKF, static::Bool) = static ? (Val(state_dim(f)), Val(meas_dim(f)), Val(f.transition.ctrl_dim)) :
                                        (nothing, nothing, nothing)

"""
    innovation_nll(y, S)

Gaussian negative log-likelihood of the innovation (dropping the constant):
`½(log det S + yᵀS⁻¹y)`.
"""
innovation_nll(y, S) = (_logdet(S) + dot(y, S \ y)) / 2

# ChainRules' logdet rule is for strided matrices; det's rule is generic. S is SPD and small.
_logdet(S::StaticMatrix) = log(det(S))
_logdet(S) = logdet(S)

"""
    filter_loss(f::DEKF, θ, st, traj; mse_weight = 0.0, nll_weight = 1.0, static = true)

Run the dEKF over one trajectory and return the mean per-step loss
`nll_weight * NLL(innovations) + mse_weight * ‖x̂ - x_true‖²`.

`traj` is a NamedTuple with fields `x0`, `P0`, `U`, `Z` (vectors of vectors) and
optionally `X` (ground-truth states, required when `mse_weight > 0`).
`static = true` runs the filter on `SVector`/`SMatrix` (recommended for small states,
roughly n ≤ 20); `static = false` uses heap arrays.
The loop accumulates a scalar instead of mutating arrays, so Zygote can differentiate it.
"""
function filter_loss(f::DEKF, θ, st, traj; mse_weight = 0.0, nll_weight = 1.0, static::Bool = true)
    mse_weight > 0 && !haskey(traj, :X) && throw(ArgumentError("mse_weight > 0 requires ground truth traj.X"))
    validate_trajectory(f, traj)
    return _filter_loss(f, θ, st, traj, _dims(f, static)..., mse_weight, nll_weight)
end

function _filter_loss(f::DEKF, θ, st, traj, nd, md, cd, mse_weight, nll_weight)
    Q0, R0 = noise_covariances(f, θ)
    Q, R = _cm(nd, nd, Q0), _cm(md, md, R0)
    x, P = _cv(nd, traj.x0), _cm(nd, nd, traj.P0)
    total = zero(eltype(θ))
    for k in eachindex(traj.Z)
        out = ekf_step(x, P, _cv(cd, traj.U[k]), _cvz(md, traj.Z[k]), f, θ, st, Q, R)
        x, P = out.x, out.P
        if nll_weight != 0 && out.y !== nothing      # no likelihood term for a missing reading
            total += nll_weight * innovation_nll(out.y, out.S)
        end
        if mse_weight != 0
            total += mse_weight * sum(abs2, x - _cv(nd, traj.X[k]))
        end
    end
    return total / length(traj.Z)
end

"""
    run_filter(f::DEKF, θ, st, traj; static = true)

Non-differentiable convenience rollout that records the filtered estimates.
Returns `(; X̂, P̂, innovations, S)` as vectors (of `Vector`s / `Matrix`es) over time.
At steps with a missing measurement, `innovations[k]` and `S[k]` are filled with NaN.
"""
function run_filter(f::DEKF, θ, st, traj; static::Bool = true)
    validate_trajectory(f, traj)
    return _run_filter(f, θ, st, traj, _dims(f, static)...)
end

function _run_filter(f::DEKF, θ, st, traj, nd, md, cd)
    Q0, R0 = noise_covariances(f, θ)
    Q, R = _cm(nd, nd, Q0), _cm(md, md, R0)
    x, P = _cv(nd, traj.x0), _cm(nd, nd, traj.P0)
    X̂, P̂, Y, S = Vector{Float64}[], Matrix{Float64}[], Vector{Float64}[], Matrix{Float64}[]
    for k in eachindex(traj.Z)
        out = ekf_step(x, P, _cv(cd, traj.U[k]), _cvz(md, traj.Z[k]), f, θ, st, Q, R)
        x, P = out.x, out.P
        push!(X̂, Vector(x)); push!(P̂, Matrix(P))
        if out.y === nothing
            m = meas_dim(f)
            push!(Y, fill(NaN, m)); push!(S, fill(NaN, m, m))
        else
            push!(Y, Vector(out.y)); push!(S, Matrix(out.S))
        end
    end
    return (; X̂, P̂, innovations = Y, S)
end

"""
    state_rmse(X̂, X; idx = :)

Root-mean-square error between estimated and true state sequences, over components `idx`.
"""
function state_rmse(X̂, X; idx = Colon())
    return sqrt(sum(sum(abs2, (x̂ .- x)[idx]) for (x̂, x) in zip(X̂, X)) / length(X))
end
