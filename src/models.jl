# Hybrid physics + neural process and observation models.

"""
    HybridTransition(physics, state_dim; net = nothing, input_scale = nothing)

Discrete hybrid process model (a discrete universal differential equation):

    x⁺ = physics(x, u, dt) + net([x; u] .* input_scale)

* `physics(x, u, dt)`: nominal kinematics with no learnable parameters. It must
  accept ForwardDiff dual numbers.
* `net`: optional Lux model mapping `state_dim + ctrl_dim → state_dim`. It is wrapped
  with [`residual_net`](@ref).
* `input_scale`: optional per-feature scaling of the network input (normalisation).
"""
struct HybridTransition{P, N, S}
    physics::P
    net::N
    state_dim::Int
    input_scale::S
end

function HybridTransition(physics, state_dim::Integer; net = nothing, input_scale = nothing)
    state_dim >= 1 || throw(ArgumentError("state_dim must be ≥ 1, got $state_dim"))
    return HybridTransition(physics, residual_net(net), Int(state_dim), _scale_vector(input_scale))
end

"""
    HybridObservation(physics, meas_dim; net = nothing, residual = -, input_scale = nothing)

Hybrid sensor model `z = physics(x) + net(x .* input_scale)`. `residual(z, ẑ)` gives
the innovation; replace the default `-` with [`AngleResidual`](@ref) for bearing
channels.
"""
struct HybridObservation{P, N, R, S}
    physics::P
    net::N
    meas_dim::Int
    residual::R
    input_scale::S
end

function HybridObservation(physics, meas_dim::Integer; net = nothing, residual = -,
                           input_scale = nothing)
    meas_dim >= 1 || throw(ArgumentError("meas_dim must be ≥ 1, got $meas_dim"))
    return HybridObservation(physics, residual_net(net), Int(meas_dim), residual,
                             _scale_vector(input_scale))
end

_scale_vector(::Nothing) = nothing
_scale_vector(s::AbstractVector{<:Real}) = collect(float.(s))
_scale_vector(s) = throw(ArgumentError("input_scale must be a vector or nothing"))

_scaled(x, ::Nothing) = x
_scaled(x, s) = x .* s

"""
    transition_and_jacobian(model::HybridTransition, x, u, dt, ps, st) -> (x⁺, F)
"""
transition_and_jacobian(m::HybridTransition, x, u, dt, ps, st) =
    _transition_and_jacobian(m, x, u, dt, bind_net(m.net, ps, st))

function _transition_and_jacobian(m::HybridTransition, x, u, dt, net)
    xp, F = physics_value_and_jacobian(ξ -> m.physics(ξ, u, dt), x)
    net === nothing && return xp, F

    n = m.state_dim
    r, Jin = net_value_and_jacobian(net, _scaled(vcat(x, u), m.input_scale))
    Jx = m.input_scale === nothing ? Jin[:, 1:n] : Jin[:, 1:n] .* m.input_scale[1:n]'
    return xp + r, F + Jx
end

"""
    observation_and_jacobian(model::HybridObservation, x, ps, st) -> (ẑ, H)
"""
observation_and_jacobian(m::HybridObservation, x, ps, st) =
    _observation_and_jacobian(m, x, bind_net(m.net, ps, st))

function _observation_and_jacobian(m::HybridObservation, x, net)
    zp, H = physics_value_and_jacobian(m.physics, x)
    net === nothing && return zp, H

    r, J = net_value_and_jacobian(net, _scaled(x, m.input_scale))
    Jx = m.input_scale === nothing ? J : J .* m.input_scale'
    return zp + r, H + Jx
end

"""
    AngleResidual(angle_idx)

Innovation `z - ẑ` with the channels in `angle_idx` wrapped to (-π, π]. Use it as the
`residual` of a [`HybridObservation`](@ref) for bearing or heading measurements.
"""
struct AngleResidual
    angle_idx::Vector{Int}
    AngleResidual(idx::Integer) = new([Int(idx)])
    AngleResidual(idx) = new(collect(Int, idx))
end

function (r::AngleResidual)(z, ẑ)
    d = z - ẑ
    return [i in r.angle_idx ? atan(sin(d[i]), cos(d[i])) : d[i] for i in eachindex(d)]
end

# Wrapping by multiples of 2π doesn't change the derivative: ∂y/∂z = I, ∂y/∂ẑ = -I.
function ChainRulesCore.rrule(r::AngleResidual, z, ẑ)
    angle_residual_pullback(ȳ) = (NoTangent(), unthunk(ȳ), -unthunk(ȳ))
    return r(z, ẑ), angle_residual_pullback
end

"""Alias of [`AngleResidual`](@ref), kept for compatibility."""
angle_residual(idx) = AngleResidual(idx)
