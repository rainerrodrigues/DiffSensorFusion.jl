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
