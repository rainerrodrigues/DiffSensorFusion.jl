#=
Transition and observation models are Lux layers. Their Jacobians are needed inside
the filter, and the outer reverse pass must differentiate *through* those Jacobians
with respect to the network parameters. The package does this with its own rrules
(`value_and_jacobian[_p]` for physics, `mlp_value_and_jacobian` and
`lux_nn_value_and_jacobian` for networks). Note that calling `ForwardDiff.jacobian`
on a plain closure that captures the parameters inside Zygote would silently drop
those gradients.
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
`x` alone so its Jacobian is `n×n`.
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
through [`nn_value_and_jacobian`](@ref) (hand-written rrule for Dense chains, a generic rrule for other Lux layers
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
    DEKF(transition, (name1 = obs1, name2 = obs2, ...); Q, R = (name1 = R1, name2 = R2, ...))

A differentiable EKF: a hybrid transition, one or more observation models, and the
parameterisation of the learnable process / measurement noise covariances. `Q` and `R` take
any [`AbstractCovParam`](@ref): [`CovarianceParam`](@ref) (full or diagonal),
[`ScalarCovariance`](@ref) (`σ²I`) or [`StructuredCovariance`](@ref) (`G Σw Gᵀ`, e.g.
[`white_acceleration_noise`](@ref)).

**Multiple sensors.** Pass a NamedTuple of [`HybridObservation`](@ref)s, one per sensor, and a
NamedTuple `R` with the same names (default: a full `CovarianceParam` per sensor). The data's
`Z` is then a NamedTuple of per-sensor measurement vectors, each with `nothing` at steps
where that sensor has no reading, so sensors can run at different rates. Each step predicts
once and then updates sequentially with every sensor that has a reading (exactly equivalent
to a joint update when the sensors' noises are independent and the models are linear).
Each sensor's parameters live in `θ.h.<name>` and `θ.r.<name>`.
"""
struct DEKF{T <: HybridTransition, O, QP <: AbstractCovParam, RP}
    transition::T
    observation::O
    Q::QP
    R::RP
end

const _SensorSet = NamedTuple{<:Any, <:Tuple{Vararg{HybridObservation}}}

function _check_Q(transition, Q)
    cov_dim(Q) == transition.state_dim ||
        throw(DimensionMismatch("Q has dimension $(cov_dim(Q)), state has $(transition.state_dim)"))
end

function _check_sensor(transition, obs, R, label)
    transition.state_dim == obs.state_dim ||
        throw(DimensionMismatch("$label: observation model has state dimension $(obs.state_dim), transition has $(transition.state_dim)"))
    R isa AbstractCovParam || throw(ArgumentError("$label: R must be an AbstractCovParam, got $(typeof(R))"))
    cov_dim(R) == obs.meas_dim ||
        throw(DimensionMismatch("$label: R has dimension $(cov_dim(R)), measurement has $(obs.meas_dim)"))
end

function DEKF(transition::HybridTransition, observation::HybridObservation;
              Q::AbstractCovParam = CovarianceParam(transition.state_dim),
              R::AbstractCovParam = CovarianceParam(observation.meas_dim))
    _check_Q(transition, Q)
    _check_sensor(transition, observation, R, "sensor")
    return DEKF(transition, observation, Q, R)
end

function DEKF(transition::HybridTransition, observations::NamedTuple;
              Q::AbstractCovParam = CovarianceParam(transition.state_dim),
              R::Union{Nothing, NamedTuple} = nothing)
    isempty(observations) && throw(ArgumentError("at least one sensor is required"))
    for (k, o) in pairs(observations)
        o isa HybridObservation || throw(ArgumentError("sensor :$k must be a HybridObservation, got $(typeof(o))"))
    end
    R === nothing && (R = map(o -> CovarianceParam(o.meas_dim), observations))
    sort(collect(keys(R))) == sort(collect(keys(observations))) ||
        throw(ArgumentError("R has sensors $(keys(R)), observations have $(keys(observations))"))
    R = NamedTuple{keys(observations)}(map(k -> R[k], keys(observations)))   # same order
    _check_Q(transition, Q)
    foreach(k -> _check_sensor(transition, observations[k], R[k], "sensor :$k"), keys(observations))
    return DEKF(transition, observations, Q, R)
end

"""`true` if the filter has several named sensors."""
is_multisensor(f::DEKF) = f.observation isa NamedTuple

"""Names of the sensors (a tuple of Symbols), or `nothing` for a single-sensor filter."""
sensor_names(f::DEKF) = is_multisensor(f) ? keys(f.observation) : nothing

state_dim(f::DEKF) = f.transition.state_dim

"""Measurement dimension: an `Int`, or a NamedTuple of them for a multi-sensor filter."""
meas_dim(f::DEKF) = is_multisensor(f) ? map(o -> o.meas_dim, f.observation) : f.observation.meas_dim

"""
    init_params(rng, f::DEKF; Q0 = 1e-2, R0 = 1e-1)

Return `(θ, st)`: all learnable parameters packed in a single `ComponentArray`
(`θ.f.nn`, `θ.h.nn` for the networks, `θ.f.phys`, `θ.h.phys` for physical parameters,
`θ.q`, `θ.r` for the covariance factors), and the Lux states.
`Q0`/`R0` (scalar variance or matrix) set the initial covariance guess.

With several sensors, `θ.h.<name>` and `θ.r.<name>` hold each sensor's parameters, and
`R0` may be a NamedTuple with one initial guess per sensor (a single value applies to all).
"""
function init_params(rng::AbstractRNG, f::DEKF; Q0 = 1e-2, R0 = 1e-1)
    ps_f, st_f = Lux.setup(rng, f.transition)
    if is_multisensor(f)
        setups = map(o -> Lux.setup(rng, o), f.observation)
        ps_h, st_h = map(s -> f64(first(s)), setups), map(last, setups)
        r = map(k -> init_cov_vec(f.R[k], R0 isa NamedTuple ? R0[k] : R0), sensor_names(f))
        r = NamedTuple{sensor_names(f)}(r)
    else
        ps_h, st_h = Lux.setup(rng, f.observation)
        ps_h, r = f64(ps_h), init_cov_vec(f.R, R0)
    end
    θ = ComponentArray(; f = f64(ps_f), h = ps_h, q = init_cov_vec(f.Q, Q0), r)
    return θ, (; f = st_f, h = st_h)
end

"""
    noise_covariances(f::DEKF, θ) -> (Q, R)

`R` is a matrix, or a NamedTuple of matrices for a multi-sensor filter.
"""
function noise_covariances(f::DEKF, θ)
    Q = build_cov(f.Q, θ.q)
    is_multisensor(f) || return Q, build_cov(f.R, θ.r)
    names = sensor_names(f)
    return Q, NamedTuple{names}(map(k -> build_cov(f.R[k], getproperty(θ.r, k)), names))
end

"""
    physical_params(f::DEKF, θ) -> (; transition, observation)

Learned physical parameters in physical units (positivity transform applied), as
NamedTuples; `nothing` for a model without `params`. For a multi-sensor filter,
`observation` is a NamedTuple with one entry per sensor.
"""
function physical_params(f::DEKF, θ)
    get(m, ps) = m.params === nothing ? nothing : map(Float64, _physical(m, ps.phys))
    obs = is_multisensor(f) ? map(k -> get(f.observation[k], getproperty(θ.h, k)), sensor_names(f)) :
          get(f.observation, θ.h)
    obs = is_multisensor(f) ? NamedTuple{sensor_names(f)}(obs) : obs
    return (; transition = get(f.transition, θ.f), observation = obs)
end
