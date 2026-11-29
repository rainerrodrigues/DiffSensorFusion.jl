# Neural residual networks and their input Jacobians.
#
# The EKF needs the network's Jacobian with respect to its input at every step, and
# the outer reverse pass needs gradients of that Jacobian with respect to the
# weights. Two implementations:
#
#   * `AnalyticMLP`: for `Chain`s of `Dense` layers with a supported activation. The
#     Jacobian is propagated layer by layer, J ← diag(σ'(Wa + b)) W J, alongside the
#     forward pass, using only matmuls and broadcasts. Zygote differentiates this
#     cheaply. It is about 10x faster and uses about 10x less memory than generic
#     nested AD.
#   * `NestedADNet`: any other Lux layer. It uses
#     `ForwardDiff.jacobian(::StatefulLuxLayer, x)`, which Lux makes correct under
#     an outer Zygote pass.

"""
    build_residual_net(in_dim, out_dim; hidden = 32, depth = 2, act = tanh, init_scale = 1e-2)

Small MLP for the unmodelled residual. The last layer's weights are scaled by
`init_scale` (biases start at zero), so the network starts near zero and the physics
dominates early in training.
"""
function build_residual_net(in_dim::Integer, out_dim::Integer; hidden::Integer = 32,
                            depth::Integer = 2, act = tanh, init_scale::Real = 1e-2)
    depth >= 1 || throw(ArgumentError("depth must be ≥ 1, got $depth"))
    layers = Any[Dense(in_dim => hidden, act)]
    for _ in 2:depth
        push!(layers, Dense(hidden => hidden, act))
    end
    scale = Float32(init_scale)
    small_init(rng, dims...) = scale .* Lux.glorot_uniform(rng, dims...)
    push!(layers, Dense(hidden => out_dim; init_weight = small_init, init_bias = Lux.zeros32))
    return Chain(layers...)
end

abstract type ResidualNet end

"""
    AnalyticMLP(chain)

Wraps a `Chain` of `Dense` layers so that its input Jacobian is computed analytically.
Supported activations: `identity`, `tanh`, `tanh_fast`, `sigmoid`, `sigmoid_fast`,
`relu`, `softplus`, `swish`.
"""
struct AnalyticMLP{N} <: ResidualNet
    model::N
    function AnalyticMLP(model::N) where {N}
        supports_analytic_jacobian(model) ||
            throw(ArgumentError("AnalyticMLP needs a Chain of Dense layers with supported activations"))
        return new{N}(model)
    end
end

"""
    NestedADNet(model)

Wraps any Lux layer. Its input Jacobian uses Lux's nested-AD-safe
`ForwardDiff.jacobian(::StatefulLuxLayer, x)`. This is general, but slower than
[`AnalyticMLP`](@ref).
"""
struct NestedADNet{N} <: ResidualNet
    model::N
end

"""
    residual_net(model)

Choose the Jacobian implementation for a Lux model: [`AnalyticMLP`](@ref) when
possible, otherwise [`NestedADNet`](@ref). `nothing` and already-wrapped nets pass
through unchanged.
"""
residual_net(::Nothing) = nothing
residual_net(net::ResidualNet) = net
residual_net(model) = supports_analytic_jacobian(model) ? AnalyticMLP(model) : NestedADNet(model)

# Activation derivatives σ'(z) as whole-vector expressions (fast under Zygote). `y = σ.(z)`.
_dact(::typeof(identity), z, y) = nothing
_dact(::Union{typeof(tanh), typeof(NNlib.tanh_fast)}, z, y) = 1 .- y .^ 2
_dact(::Union{typeof(NNlib.sigmoid), typeof(NNlib.sigmoid_fast)}, z, y) = y .* (1 .- y)
_dact(::typeof(NNlib.relu), z, y) = ChainRulesCore.ignore_derivatives(() -> float.(z .> 0))
_dact(::typeof(NNlib.softplus), z, y) = NNlib.sigmoid.(z)
function _dact(::typeof(NNlib.swish), z, y)
    s = NNlib.sigmoid.(z)
    return s .+ y .* (1 .- s)
end

_supported_activation(f) = hasmethod(_dact, Tuple{typeof(f), Vector{Float64}, Vector{Float64}})

supports_analytic_jacobian(model) = false
supports_analytic_jacobian(d::Dense) = _supported_activation(d.activation)
supports_analytic_jacobian(c::Chain) = all(supports_analytic_jacobian, values(c.layers))

init_net(rng::AbstractRNG, ::Nothing) = (Float64[], NamedTuple())
function init_net(rng::AbstractRNG, net::ResidualNet)
    ps, st = Lux.setup(rng, net.model)
    return ComponentArray{Float64}(ps), st
end

"""
    bind_net(net, ps, st)

Combine a residual net with its parameters and states into an object that
[`net_value_and_jacobian`](@ref) evaluates. Rollouts bind once per loss evaluation,
not once per step. Under Zygote, every field access on a `ComponentArray` allocates
a cotangent the size of the whole array, so this keeps those accesses out of the
loop.
"""
bind_net(::Nothing, ps, st) = nothing
bind_net(net::AnalyticMLP, ps, st) = BoundMLP(_dense_layers(net.model), _dense_params(net.model, ps))
bind_net(net::NestedADNet, ps, st) = StatefulLuxLayer{true}(net.model, ps, st)

"""MLP layers with their weights as plain arrays: `params[i] = (W, b)` (`b` may be `nothing`)."""
struct BoundMLP{L, P}
    layers::L
    params::P
end

_dense_layers(d::Dense) = (d,)
_dense_layers(c::Chain) = _dense_layers_seq(values(c.layers))
_dense_layers_seq(::Tuple{}) = ()
_dense_layers_seq(ls::Tuple) = (_dense_layers(first(ls))..., _dense_layers_seq(Base.tail(ls))...)

_dense_params(::Dense, ps) = ((ps.weight, hasproperty(ps, :bias) ? ps.bias : nothing),)
_dense_params(c::Chain, ps) = _dense_params_seq(c.layers, ps, Val(keys(c.layers)))
_dense_params_seq(layers, ps, ::Val{()}) = ()
function _dense_params_seq(layers, ps, ::Val{ks}) where {ks}
    k = first(ks)
    return (_dense_params(layers[k], getproperty(ps, k))...,
            _dense_params_seq(layers, ps, Val(Base.tail(ks)))...)
end

"""
    net_value_and_jacobian(net, x, ps, st) -> (r, ∂r/∂x)
    net_value_and_jacobian(bound, x)

Network output and its Jacobian with respect to the input `x`.
"""
net_value_and_jacobian(net::ResidualNet, x, ps, st) = net_value_and_jacobian(bind_net(net, ps, st), x)

net_value_and_jacobian(b::BoundMLP, x) = _mlp_value_and_jacobian(b.layers, b.params, x, nothing)
net_value_and_jacobian(sm::StatefulLuxLayer, x) = (sm(x), ForwardDiff.jacobian(sm, x))

# `J === nothing` stands for the identity (the Jacobian of the input w.r.t. itself)
_mlp_value_and_jacobian(::Tuple{}, ::Tuple{}, a, J) = (a, J)
function _mlp_value_and_jacobian(layers::Tuple, params::Tuple, a, J)
    d = first(layers)
    W, b = first(params)
    z = b === nothing ? W * a : W * a .+ b
    y = d.activation.(z)
    WJ = J === nothing ? W : W * J
    D = _dact(d.activation, z, y)
    return _mlp_value_and_jacobian(Base.tail(layers), Base.tail(params), y,
                                   D === nothing ? WJ : D .* WJ)
end
