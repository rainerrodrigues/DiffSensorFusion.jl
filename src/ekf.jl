# Differentiable EKF: predict–update written out-of-place (Zygote-compatible).

"""
    DiffEKF(transition::HybridTransition, observation::HybridObservation;
            Q = CholeskyCovariance(n), R = DiagonalCovariance(m))

Differentiable extended Kalman filter. All learnable quantities (network weights of
the process and sensor models, and the noise-covariance parameters) live in a single
`ComponentArray` created by [`setup`](@ref), with fields `f`, `h`, `q` and `r`.
"""
struct DiffEKF{T <: HybridTransition, O <: HybridObservation, QC <: CovarianceParam, RC <: CovarianceParam}
    transition::T
    observation::O
    Q::QC
    R::RC
    function DiffEKF(transition::T, observation::O, Q::QC, R::RC) where {T, O, QC, RC}
        n, m = transition.state_dim, observation.meas_dim
        dim(Q) == n || throw(DimensionMismatch("Q is $(dim(Q))×$(dim(Q)), but the state has dimension $n"))
        dim(R) == m || throw(DimensionMismatch("R is $(dim(R))×$(dim(R)), but the measurement has dimension $m"))
        return new{T, O, QC, RC}(transition, observation, Q, R)
    end
end

function DiffEKF(transition::HybridTransition, observation::HybridObservation;
                 Q = CholeskyCovariance(transition.state_dim),
                 R = DiagonalCovariance(observation.meas_dim))
    return DiffEKF(transition, observation, Q, R)
end

state_dim(ekf::DiffEKF) = ekf.transition.state_dim
meas_dim(ekf::DiffEKF) = ekf.observation.meas_dim

function Base.show(io::IO, ekf::DiffEKF)
    net(x) = x === nothing ? "physics" : "physics + $(nameof(typeof(x)))"
    print(io, "DiffEKF(n = ", state_dim(ekf), ", m = ", meas_dim(ekf),
          ", f: ", net(ekf.transition.net), ", h: ", net(ekf.observation.net),
          ", Q: ", nameof(typeof(ekf.Q)), ", R: ", nameof(typeof(ekf.R)), ")")
end

"""
    setup(rng, ekf::DiffEKF; q_std = 0.1, r_std = 0.1) -> (θ, st)

Initialise the learnable parameters `θ::ComponentArray` (fields `f`, `h`, `q`, `r`)
and the (non-learnable) Lux states `st = (f = ..., h = ...)`. `q_std`/`r_std` set the
initial noise standard deviations (scalars or per-channel vectors).
"""
function setup(rng::AbstractRNG, ekf::DiffEKF; q_std = 0.1, r_std = 0.1)
    ps_f, st_f = init_net(rng, ekf.transition.net)
    ps_h, st_h = init_net(rng, ekf.observation.net)
    θ = ComponentArray(
        f = ps_f,
        h = ps_h,
        q = init_covariance_params(ekf.Q, q_std),
        r = init_covariance_params(ekf.R, r_std),
    )
    return θ, (f = st_f, h = st_h)
end
setup(ekf::DiffEKF; kwargs...) = setup(Random.default_rng(), ekf; kwargs...)

"""
    noise_covariances(ekf, θ) -> (Q, R)
"""
noise_covariances(ekf::DiffEKF, θ) = (covariance(ekf.Q, θ.q), covariance(ekf.R, θ.r))

"""
    ekf_step(ekf, x, P, u, z, dt, θ, st[, Q, R]) -> (x_post, P_post, nll)

One differentiable predict–update cycle. `nll` is the innovation negative
log-likelihood of `z`. If `z === nothing`, the step only predicts and `nll = 0`.
Pass precomputed `Q, R` (from [`noise_covariances`](@ref)) when calling in a loop,
so they are built only once.
"""
function ekf_step(ekf::DiffEKF, x, P, u, z, dt, θ, st,
                  Q = covariance(ekf.Q, θ.q), R = covariance(ekf.R, θ.r))
    return _ekf_step(ekf, x, P, u, z, dt, bind_nets(ekf, θ, st)..., Q, R)
end

"""
    bind_nets(ekf, θ, st) -> (f_net, h_net)

Bind the process and sensor networks to their parameters (see `bind_net`). Rollouts
do this once, outside the time loop.
"""
bind_nets(ekf::DiffEKF, θ, st) =
    (bind_net(ekf.transition.net, θ.f, st.f), bind_net(ekf.observation.net, θ.h, st.h))

function _ekf_step(ekf::DiffEKF, x, P, u, z, dt, fnet, hnet, Q, R)
    x_pred, F = _transition_and_jacobian(ekf.transition, x, u, dt, fnet)
    P_pred = covariance_predict(F, P, Q)
    z === nothing && return x_pred, P_pred, zero(eltype(P_pred))
    z_pred, H = _observation_and_jacobian(ekf.observation, x_pred, hnet)
    y = ekf.observation.residual(z, z_pred)
    return kalman_update(x_pred, P_pred, y, H, R)
end

"""
    FilterResult

Output of [`run_filter`](@ref). Each field is a vector over time steps:

* `x`, `P`: filtered means and covariances (`P` is empty when
  `store_covariances = false`)
* `y`, `S`: innovations and innovation covariances (`nothing` where there was no
  measurement)
* `nll`: per-step innovation negative log-likelihood
"""
struct FilterResult{T}
    x::Vector{Vector{T}}
    P::Vector{Matrix{T}}
    y::Vector{Union{Nothing, Vector{T}}}
    S::Vector{Union{Nothing, Matrix{T}}}
    nll::Vector{T}
end

Base.length(r::FilterResult) = length(r.x)

"""
    run_filter(ekf, θ, st, traj::Trajectory; store_covariances = true) -> FilterResult

Run the filter over a trajectory and collect estimates and innovation diagnostics.
This is for evaluation, not for differentiation; use [`trajectory_loss`](@ref) to
train. Set `store_covariances = false` to save memory on long trajectories.
"""
function run_filter(ekf::DiffEKF, θ, st, traj; store_covariances::Bool = true)
    Q, R = noise_covariances(ekf, θ)
    T = promote_type(eltype(θ), eltype(traj.x0))
    N = length(traj)
    xs = Vector{Vector{T}}(undef, N)
    Ps = store_covariances ? Vector{Matrix{T}}(undef, N) : Matrix{T}[]
    ys = Vector{Union{Nothing, Vector{T}}}(nothing, N)
    Ss = Vector{Union{Nothing, Matrix{T}}}(nothing, N)
    nlls = zeros(T, N)
    x, P = Vector{T}(traj.x0), Matrix{T}(traj.P0)
    fnet, hnet = bind_nets(ekf, θ, st)
    for k in 1:N
        xp, F = _transition_and_jacobian(ekf.transition, x, traj.U[k], traj.dt, fnet)
        P = covariance_predict(F, P, Q)
        z = traj.Z[k]
        if z === nothing
            x = xp
        else
            zp, H = _observation_and_jacobian(ekf.observation, xp, hnet)
            y = ekf.observation.residual(z, zp)
            x, P, nlls[k], c = _kalman_update(xp, P, y, H, R)
            ys[k], Ss[k] = y, c.S
        end
        xs[k] = x
        store_covariances && (Ps[k] = P)
    end
    return FilterResult{T}(xs, Ps, ys, Ss, nlls)
end
