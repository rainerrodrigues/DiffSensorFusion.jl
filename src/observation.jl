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
