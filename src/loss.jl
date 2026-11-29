# Training objectives.

"""
    FilterLoss(; nll_weight = 1.0, mse_weight = 0.0, state_weights = nothing, burn_in = 0)

Per-step objective accumulated over a rollout and averaged over the scored steps:

* **Innovation NLL** (self-supervised): `½(log det Sₖ + yₖᵀ Sₖ⁻¹ yₖ + m log 2π)`.
  Needs only the measurements and calibrates `Q` and `R`.
* **State MSE** (supervised): `‖W (x̂ₖ|ₖ - xₖ)‖²`, using ground truth `traj.X`.
  `state_weights` (a vector, or `nothing` for all ones) picks or weights the
  supervised components.

`burn_in` skips the first steps of every rollout, while the filter is still converging
from its prior.
"""
struct FilterLoss{W}
    nll_weight::Float64
    mse_weight::Float64
    state_weights::W
    burn_in::Int
end

function FilterLoss(; nll_weight::Real = 1.0, mse_weight::Real = 0.0, state_weights = nothing,
                    burn_in::Integer = 0)
    nll_weight >= 0 && mse_weight >= 0 || throw(ArgumentError("loss weights must be non-negative"))
    nll_weight + mse_weight > 0 || throw(ArgumentError("at least one loss weight must be positive"))
    burn_in >= 0 || throw(ArgumentError("burn_in must be ≥ 0, got $burn_in"))
    sw = state_weights === nothing ? nothing : collect(float.(state_weights))
    return FilterLoss(Float64(nll_weight), Float64(mse_weight), sw, Int(burn_in))
end

_state_err(x, xt, ::Nothing) = sum(abs2, x - xt)
_state_err(x, xt, w) = sum(abs2, w .* (x - xt))

# Data of step k. Measurements need no gradient, and letting Zygote differentiate
# `traj.Z[k]` would build a cotangent the length of the whole trajectory at every
# step (quadratic time and memory in T).
_step_data(traj, k) = (traj.U[k], traj.Z[k], traj.X === nothing ? nothing : traj.X[k])
ChainRulesCore.@non_differentiable _step_data(::Any, ::Any)

# Rolls the filter over steps `ks` from (x, P); returns the new (x, P) and the summed loss.
function _rollout(ekf, fnet, hnet, traj, spec, Q, R, x, P, ks)
    supervised = spec.mse_weight != 0 && traj.X !== nothing
    total = zero(eltype(P))
    for k in ks
        u, z, xt = _step_data(traj, k)
        x, P, nll = _ekf_step(ekf, x, P, u, z, traj.dt, fnet, hnet, Q, R)
        k <= spec.burn_in && continue
        total += spec.nll_weight * nll
        if supervised
            total += spec.mse_weight * _state_err(x, xt, spec.state_weights)
        end
    end
    return x, P, total
end

"""
    trajectory_loss(ekf, θ, st, traj, spec::FilterLoss = FilterLoss(); checkpoint = 0)

Differentiable scalar loss of one rollout, averaged over the scored steps.

Reverse-mode AD normally stores every step of the rollout, so memory grows linearly
with the trajectory length. With `checkpoint = c > 0`, the rollout is split into
segments of `c` steps. Only the filter state at segment boundaries is kept, and each
segment is recomputed during the backward pass. Peak memory then scales with
`T/c + c` instead of `T`, at the cost of about one extra forward pass. A good choice
is `c ≈ √T`.
"""
function trajectory_loss(ekf::DiffEKF, θ, st, traj, spec::FilterLoss = FilterLoss();
                         checkpoint::Integer = 0)
    checkpoint >= 0 || throw(ArgumentError("checkpoint must be ≥ 0, got $checkpoint"))
    Q, R = noise_covariances(ekf, θ)
    fnet, hnet = bind_nets(ekf, θ, st)
    T = length(traj)
    if checkpoint == 0 || checkpoint >= T
        _, _, total = _rollout(ekf, fnet, hnet, traj, spec, Q, R, traj.x0, traj.P0, 1:T)
    else
        x, P, total = traj.x0, traj.P0, zero(eltype(θ))
        for k0 in 1:checkpoint:T
            ks = k0:min(k0 + checkpoint - 1, T)
            x, P, l = Zygote.checkpointed(_rollout, ekf, fnet, hnet, traj, spec, Q, R, x, P, ks)
            total += l
        end
    end
    return total / max(T - spec.burn_in, 1)
end

"""
    dataset_loss(ekf, θ, st, data, spec = FilterLoss(); checkpoint = 0)

Mean of [`trajectory_loss`](@ref) over a collection of trajectories.
"""
function dataset_loss(ekf::DiffEKF, θ, st, data, spec::FilterLoss = FilterLoss();
                      checkpoint::Integer = 0)
    isempty(data) && throw(ArgumentError("the dataset is empty"))
    return sum(t -> trajectory_loss(ekf, θ, st, t, spec; checkpoint), data) / length(data)
end
