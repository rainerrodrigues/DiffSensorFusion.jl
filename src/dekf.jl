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
