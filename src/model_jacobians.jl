#=
Prediction + Jacobian for the hybrid models: the physics part through value_and_jacobian[_p],
the network part through nn_value_and_jacobian, combined in static or dense form.
=#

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
