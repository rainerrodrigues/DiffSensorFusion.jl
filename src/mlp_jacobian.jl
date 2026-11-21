#=
Fast value + input-Jacobian of a Lux `Chain` of `Dense` layers, with a hand-written rrule.

Forward (tangent-augmented), for layers l = 1..L with T₀ = E (the first `ncols` input
columns, i.e. ∂h₀/∂x):

    aₗ  = Wₗ hₗ₋₁ + bₗ          Tₗᵃ = Wₗ Tₗ₋₁        (T₁ᵃ = Wₗ[:, 1:ncols])
    hₗ  = σ(aₗ)                 Tₗ  = σ'(aₗ) ⊙ Tₗᵃ    (row scaling)

    y = h_L,  J = T_L = ∂y/∂x

Reverse, given ȳ and J̄ (h̄_L = ȳ, T̄_L = J̄), for l = L..1:

    T̄ₗᵃ = σ'(aₗ) ⊙ T̄ₗ
    āₗ  = σ'(aₗ) ⊙ h̄ₗ + σ''(aₗ) ⊙ rowsum(T̄ₗ ⊙ Tₗᵃ)
    W̄ₗ  = āₗ hₗ₋₁ᵀ + T̄ₗᵃ Tₗ₋₁ᵀ     b̄ₗ = āₗ
    h̄ₗ₋₁ = Wₗᵀ āₗ                  T̄ₗ₋₁ = Wₗᵀ T̄ₗᵃ

This is one forward and one reverse sweep of small matrix products: no nested AD, no
Zygote tracing, and no per-output-row passes as in Lux's generic nested rule.
=#

const _FAST_ACTS = Union{typeof(identity), typeof(tanh), typeof(NNlib.tanh_fast),
                         typeof(NNlib.sigmoid), typeof(NNlib.sigmoid_fast),
                         typeof(NNlib.relu), typeof(NNlib.softplus)}

"""
    fast_jacobian_supported(nn)

`true` if `nn` is a Lux `Chain` of biased `Dense` layers with activations among
`identity, tanh, tanh_fast, sigmoid, sigmoid_fast, relu, softplus`. Such networks use
the hand-written [`mlp_value_and_jacobian`](@ref) rrule; others fall back to Lux nested AD.
"""
fast_jacobian_supported(::Any) = false
function fast_jacobian_supported(c::Chain)
    return all(l -> l isa Dense && l.activation isa _FAST_ACTS && Lux.has_bias(l), values(c.layers))
end
ChainRulesCore.@non_differentiable fast_jacobian_supported(::Any)

# h = σ(a); returns (σ'(a), σ''(a)) elementwise, reusing h where possible
_act_derivs(::typeof(identity), a, h) = (one.(a), zero.(a))
_act_derivs(::Union{typeof(tanh), typeof(NNlib.tanh_fast)}, a, h) = (d1 = 1 .- h .^ 2; (d1, -2 .* h .* d1))
_act_derivs(::Union{typeof(NNlib.sigmoid), typeof(NNlib.sigmoid_fast)}, a, h) = (d1 = h .* (1 .- h); (d1, d1 .* (1 .- 2 .* h)))
_act_derivs(::typeof(NNlib.relu), a, h) = (float.(a .> 0) .* one.(a), zero.(a))
_act_derivs(::typeof(NNlib.softplus), a, h) = (s = NNlib.sigmoid.(a); (s, s .* (1 .- s)))

function _mlp_forward(acts::Tuple, Ws::Tuple, bs::Tuple, h0::AbstractVector, ncols::Int)
    h, T = h0, nothing
    caches = map(acts, Ws, bs) do σ, W, b
        a = W * h .+ b
        Ta = T === nothing ? W[:, 1:ncols] : W * T
        hnew = σ.(a)
        d1, d2 = _act_derivs(σ, a, hnew)
        c = (; h_in = h, T_in = T, Ta, d1, d2)
        h, T = hnew, d1 .* Ta
        c
    end
    return h, T, caches
end

"""
    mlp_value_and_jacobian(acts, Ws, bs, h0, ncols) -> (y, J)

Output `y` of the MLP with weights `Ws`, biases `bs` and activations `acts` at input `h0`,
and `J = ∂y/∂h0[1:ncols]`. Has a hand-written rrule giving gradients w.r.t. `Ws`, `bs`, `h0`.
"""
function mlp_value_and_jacobian(acts::Tuple, Ws::Tuple, bs::Tuple, h0::AbstractVector, ncols::Int)
    y, J, _ = _mlp_forward(acts, Ws, bs, h0, ncols)
    return y, J
end

function ChainRulesCore.rrule(::typeof(mlp_value_and_jacobian), acts::Tuple, Ws::Tuple, bs::Tuple,
                              h0::AbstractVector, ncols::Int)
    y, J, caches = _mlp_forward(acts, Ws, bs, h0, ncols)
    function mlp_value_and_jacobian_pullback(Δ)
        ȳ, J̄ = unthunk(Δ)
        h̄ = ȳ isa AbstractZero ? zero(y) : unthunk(ȳ)
        T̄ = J̄ isa AbstractZero ? zero(J) : unthunk(J̄)
        L = length(Ws)
        W̄s = Vector{Any}(undef, L)
        b̄s = Vector{Any}(undef, L)
        for l in L:-1:1
            c, W = caches[l], Ws[l]
            T̄a = c.d1 .* T̄
            ā = c.d1 .* h̄ .+ c.d2 .* vec(sum(T̄ .* c.Ta; dims = 2))
            W̄ = ā * c.h_in'
            if c.T_in === nothing
                W̄ = W̄ + hcat(T̄a, zeros(eltype(T̄a), size(W, 1), size(W, 2) - ncols))
            else
                W̄ = W̄ + T̄a * c.T_in'
                T̄ = W' * T̄a
            end
            W̄s[l], b̄s[l] = W̄, ā
            h̄ = W' * ā
        end
        return (NoTangent(), NoTangent(), Tangent{typeof(Ws)}(W̄s...), Tangent{typeof(bs)}(b̄s...),
                h̄, NoTangent())
    end
    return (y, J), mlp_value_and_jacobian_pullback
end

"""
    nn_value_and_jacobian(nn, x, u, ps, st) -> (y, J)

Value of the network on `[x; u]` (or on `x` when `u === nothing`) and its Jacobian w.r.t.
`x`, both as heap arrays. Uses the fast hand-written rrule when
[`fast_jacobian_supported`](@ref)`(nn)`, otherwise Lux's nested AD.
"""
function nn_value_and_jacobian(nn, x, u, ps, st)
    fast_jacobian_supported(nn) || return lux_nn_value_and_jacobian(nn, x, u, ps, st)
    names = keys(nn.layers)
    acts = map(l -> l.activation, values(nn.layers))
    Ws = map(k -> getproperty(ps, k).weight, names)
    bs = map(k -> getproperty(ps, k).bias, names)
    h0 = u === nothing ? dense(x) : vcat(dense(x), dense(u))
    return mlp_value_and_jacobian(acts, Ws, bs, h0, length(x))
end

"""Generic fallback: Lux's nested AD on a `StatefulLuxLayer` (any Lux layer)."""
function lux_nn_value_and_jacobian(nn, x, u, ps, st)
    xv = dense(x)
    layer = u === nothing ? nn : BoundControl(nn, dense(u))
    sm = StatefulLuxLayer{true}(layer, ps, st)
    return sm(xv), ForwardDiff.jacobian(sm, xv)
end
