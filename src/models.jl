#=
Transition and observation models are Lux layers. This matters for nested AD:
when `ForwardDiff.jacobian` is called on a `StatefulLuxLayer` inside a Zygote
pass, Lux rewrites it to forward-over-reverse and propagates gradients to the
layer parameters. A plain closure that captures parameters would instead have
those gradients silently dropped by Zygote's ForwardDiff rule.
=#

"""
    residual_mlp(in_dim, out_dim; hidden = 32, depth = 2, act = tanh)

Small MLP whose final layer is zero-initialised, so the hybrid model starts out
as the pure physics model and the network learns only the residual.
"""
function residual_mlp(in_dim::Int, out_dim::Int; hidden::Int = 32, depth::Int = 2, act = tanh)
    layers = Any[Dense(in_dim => hidden, act)]
    for _ in 2:depth
        push!(layers, Dense(hidden => hidden, act))
    end
    push!(layers, Dense(hidden => out_dim; init_weight = zeros32, init_bias = zeros32))
    return Chain(layers...)
end

"""
    HybridTransition(physics, state_dim, ctrl_dim, dt; nn = residual_mlp(...), params = nothing, positive = ())

Discrete hybrid (UDE-style) transition `x⁺ = physics(x, u, dt) + nn([x; u])`.
Called on the stacked input `[x; u]`. Pass `nn = nothing` for physics only.

**Learnable physical parameters.** Pass `params` as a NamedTuple of initial values, e.g.
`params = (c = 0.05,)`. The physics function is then called as `physics(x, u, dt, p)` and
reads `p.c`. Names listed in `positive` are kept positive through a softplus. The values
live in `θ.f.phys` (unconstrained); read them in physical units with [`physical_params`](@ref).
"""
struct HybridTransition{F, N, P, S} <: Lux.AbstractLuxContainerLayer{(:nn,)}
    physics::F
    nn::N
    params::P
    positive::S
    state_dim::Int
    ctrl_dim::Int
    dt::Float64
end

function HybridTransition(physics, state_dim::Int, ctrl_dim::Int, dt::Real;
                          nn = residual_mlp(state_dim + ctrl_dim, state_dim),
                          params::Union{Nothing, NamedTuple} = nothing, positive = ())
    _check_params(params, positive)
    return HybridTransition(physics, isnothing(nn) ? NoOpLayer() : nn, params, Tuple(positive),
                            state_dim, ctrl_dim, Float64(dt))
end

function (m::HybridTransition)(xu::AbstractVector, ps, st)
    x = xu[1:m.state_dim]
    u = xu[(m.state_dim + 1):end]
    x_phys = m.params === nothing ? m.physics(x, u, m.dt) : m.physics(x, u, m.dt, _physical(m, ps.phys))
    m.nn isa NoOpLayer && return x_phys, st
    corr, st_nn = m.nn(xu, ps.nn, st.nn)
    return x_phys .+ corr, (; nn = st_nn)
end

# --- physical-parameter plumbing shared by both model types ---

function _check_params(params, positive)
    params === nothing && (isempty(positive) || throw(ArgumentError("`positive` given without `params`")))
    params === nothing && return
    for k in positive
        k in keys(params) || throw(ArgumentError("positive parameter :$k is not in params"))
        params[k] > 0 || throw(ArgumentError("positive parameter :$k needs a positive initial value"))
    end
end

# unconstrained storage ↔ physical values
_raw_params(::Nothing, _) = NamedTuple()
_raw_params(p::NamedTuple, positive) =
    NamedTuple{keys(p)}(map(k -> Float64(k in positive ? invsoftplus(p[k]) : p[k]), keys(p)))

function _physical(m, praw)
    names = keys(m.params)
    return NamedTuple{names}(map(k -> k in m.positive ? softplus(getproperty(praw, k)) : getproperty(praw, k), names))
end

"""
    HybridObservation(h, state_dim, meas_dim; nn = nothing, residual = -, params = nothing, positive = ())

Observation model `z = h(x) + nn(x)`. Pass `nn = nothing` for a fixed, known sensor model.

`residual(z, z_pred)` computes the innovation. Keep the default `-` for Euclidean
measurements; use [`AngleResidual`](@ref) for angular components (bearing, heading) so a
measurement crossing ±π isn't mistaken for a 2π error.

`params`/`positive` work as in [`HybridTransition`](@ref) (e.g. a sensor bias or beacon
position); `h` is then called as `h(x, p)`, and the values live in `θ.h.phys`.
"""
struct HybridObservation{F, N, R, P, S} <: Lux.AbstractLuxContainerLayer{(:nn,)}
    h::F
    nn::N
    residual::R
    params::P
    positive::S
    state_dim::Int
    meas_dim::Int
end

function HybridObservation(h, state_dim::Int, meas_dim::Int; nn = nothing, residual = -,
                           params::Union{Nothing, NamedTuple} = nothing, positive = ())
    _check_params(params, positive)
    return HybridObservation(h, isnothing(nn) ? NoOpLayer() : nn, residual, params, Tuple(positive),
                             state_dim, meas_dim)
end

function (m::HybridObservation)(x::AbstractVector, ps, st)
    z = m.params === nothing ? m.h(x) : m.h(x, _physical(m, ps.phys))
    m.nn isa NoOpLayer && return z, st
    corr, st_nn = m.nn(x, ps.nn, st.nn)
    return z .+ corr, (; nn = st_nn)
end

# Lux parameters: the network's, plus the unconstrained physical parameters
for M in (:HybridTransition, :HybridObservation)
    @eval begin
        Lux.initialparameters(rng::AbstractRNG, m::$M) =
            (; nn = Lux.initialparameters(rng, m.nn), phys = _raw_params(m.params, m.positive))
        Lux.parameterlength(m::$M) =
            Lux.parameterlength(m.nn) + (m.params === nothing ? 0 : length(m.params))
    end
end

"""
    AngleResidual(idx)

Innovation function `z - z_pred` with the components in `idx` (a tuple of indices) wrapped
to (-π, π]. Example: `HybridObservation(range_bearing, 4, 2; residual = AngleResidual((2,)))`.
"""
struct AngleResidual{I <: Tuple}
    idx::I
end
AngleResidual(i::Integer) = AngleResidual((i,))

function (r::AngleResidual)(z, z_pred)
    d = z - z_pred
    return d .- (2π .* round.(d ./ 2π)) .* _angle_mask(d, r.idx)
end

wrap_angle(a) = a - 2π * round(a / 2π)

_angle_mask(::StaticVector{M}, idx) where {M} = SVector{M, Float64}(ntuple(i -> Float64(i in idx), Val(M)))
_angle_mask(d::AbstractVector, idx) = [Float64(i in idx) for i in eachindex(d)]
ChainRulesCore.@non_differentiable _angle_mask(::Any, ::Any)

"""
    BoundControl(model, u)

Lux wrapper that fixes the control `u`, turning a network on `[x; u]` into a function of
`x` alone so its Jacobian is `n×n` (and Lux's nested-AD rule still applies).
"""
struct BoundControl{M, U} <: Lux.AbstractLuxWrapperLayer{:model}
    model::M
    u::U
end
(b::BoundControl)(x, ps, st) = b.model(vcat(x, b.u), ps, st)

_outval(::StaticVector{N}) where {N} = Val(N)
_outval(::AbstractVector) = nothing

_like(::StaticVector{N}, v) where {N} = static_vec(Val(N), v)
_like(::StaticMatrix{N, M}, A) where {N, M} = static_mat(Val(N), Val(M), A)
_like(_, v) = v

"""
    transition_and_jacobian(m::HybridTransition, x, u, ps, st) -> (x_pred, F)

Predicted state and `F = ∂x_pred/∂x`. The physics part goes through
[`value_and_jacobian`](@ref) (cheap, static-array friendly); the residual network goes
through [`nn_value_and_jacobian`](@ref) (hand-written rrule for Dense chains, Lux nested
AD otherwise). With `x::SVector{N}` the results are `SVector`/`SMatrix`.
"""
function transition_and_jacobian(m::HybridTransition, x, u, ps, st)
    xp, F = m.params === nothing ? value_and_jacobian(m.physics, _outval(x), x, u, m.dt) :
            value_and_jacobian_p(m.physics, _outval(x), x, _physical(m, ps.phys), u, m.dt)
    m.nn isa NoOpLayer && return xp, F
    y, J = nn_value_and_jacobian(m.nn, x, u, ps.nn, st.nn)
    return xp + _like(xp, y), F + _like(F, J)
end

"""
    observation_and_jacobian(m::HybridObservation, out, x, ps, st) -> (z_pred, H)

Predicted measurement and `H = ∂z_pred/∂x`. `out = Val(M)` returns static results.
"""
function observation_and_jacobian(m::HybridObservation, out, x, ps, st)
    zp, H = m.params === nothing ? value_and_jacobian(m.h, out, x) :
            value_and_jacobian_p(m.h, out, x, _physical(m, ps.phys))
    m.nn isa NoOpLayer && return zp, H
    y, J = nn_value_and_jacobian(m.nn, x, nothing, ps.nn, st.nn)
    return zp + _like(zp, y), H + _like(H, J)
end

"""
    DEKF(transition, observation; Q = CovarianceParam(n), R = CovarianceParam(m))

A differentiable EKF: a hybrid transition, an observation model, and the
parameterisation of the learnable process / measurement noise covariances. `Q` and `R` take
any [`AbstractCovParam`](@ref): [`CovarianceParam`](@ref) (full or diagonal),
[`ScalarCovariance`](@ref) (`σ²I`) or [`StructuredCovariance`](@ref) (`G Σw Gᵀ`, e.g.
[`white_acceleration_noise`](@ref)).
"""
struct DEKF{T <: HybridTransition, O <: HybridObservation, QP <: AbstractCovParam, RP <: AbstractCovParam}
    transition::T
    observation::O
    Q::QP
    R::RP
end

function DEKF(transition::HybridTransition, observation::HybridObservation;
              Q::AbstractCovParam = CovarianceParam(transition.state_dim),
              R::AbstractCovParam = CovarianceParam(observation.meas_dim))
    transition.state_dim == observation.state_dim || throw(DimensionMismatch("state dims differ"))
    cov_dim(Q) == transition.state_dim ||
        throw(DimensionMismatch("Q has dimension $(cov_dim(Q)), state has $(transition.state_dim)"))
    cov_dim(R) == observation.meas_dim ||
        throw(DimensionMismatch("R has dimension $(cov_dim(R)), measurement has $(observation.meas_dim)"))
    return DEKF(transition, observation, Q, R)
end

state_dim(f::DEKF) = f.transition.state_dim
meas_dim(f::DEKF) = f.observation.meas_dim

"""
    init_params(rng, f::DEKF; Q0 = 1e-2, R0 = 1e-1)

Return `(θ, st)`: all learnable parameters packed in a single `ComponentArray`
(`θ.f.nn`, `θ.h.nn` for the networks, `θ.f.phys`, `θ.h.phys` for physical parameters,
`θ.q`, `θ.r` for the covariance factors), and the Lux states.
`Q0`/`R0` (scalar variance or matrix) set the initial covariance guess.
"""
function init_params(rng::AbstractRNG, f::DEKF; Q0 = 1e-2, R0 = 1e-1)
    ps_f, st_f = Lux.setup(rng, f.transition)
    ps_h, st_h = Lux.setup(rng, f.observation)
    θ = ComponentArray(; f = f64(ps_f), h = f64(ps_h),
                       q = init_cov_vec(f.Q, Q0), r = init_cov_vec(f.R, R0))
    return θ, (; f = st_f, h = st_h)
end

"""
    noise_covariances(f::DEKF, θ) -> (Q, R)
"""
noise_covariances(f::DEKF, θ) = (build_cov(f.Q, θ.q), build_cov(f.R, θ.r))

"""
    physical_params(f::DEKF, θ) -> (; transition, observation)

Learned physical parameters in physical units (positivity transform applied), as
NamedTuples; `nothing` for a model without `params`.
"""
function physical_params(f::DEKF, θ)
    get(m, ps) = m.params === nothing ? nothing : map(Float64, _physical(m, ps.phys))
    return (; transition = get(f.transition, θ.f), observation = get(f.observation, θ.h))
end
