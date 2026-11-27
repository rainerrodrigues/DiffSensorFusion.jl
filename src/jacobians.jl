#=
Static-array helpers and a Jacobian primitive for parameter-free functions.

Why a custom rrule: for the known physics f_phys(x, u, dt) and sensor h(x) nothing is
learnable, so the outer reverse pass only needs ∂/∂x of the value and of the Jacobian.
ForwardDiff-over-ForwardDiff on a 4–20 dimensional state is far cheaper than Lux's
generic nested rule (one Zygote-over-Dual pass per output row), works directly on
StaticArrays, and keeps Zygote out of user physics code entirely.
=#

# --- conversions with explicit pullbacks (Zygote can't differentiate SMatrix{N,M}(::Matrix)) ---

"""`static_vec(Val(N), v)`: convert to `SVector{N}` (Zygote-safe)."""
static_vec(::Val{N}, v::AbstractVector) where {N} = SVector{N}(v)
static_vec(::Val{N}, v::SVector{N}) where {N} = v

"""`static_mat(Val(N), Val(M), A)`: convert to `SMatrix{N,M}` (Zygote-safe)."""
static_mat(::Val{N}, ::Val{M}, A::AbstractMatrix) where {N, M} = SMatrix{N, M}(A)
static_mat(::Val{N}, ::Val{M}, A::SMatrix{N, M}) where {N, M} = A

"""`dense(v)`: convert a static vector to a heap `Vector` (identity for other arrays)."""
dense(v::StaticVector) = Vector(v)
dense(v::AbstractVector) = v

function ChainRulesCore.rrule(::typeof(static_vec), n::Val{N}, v::AbstractVector) where {N}
    proj = ProjectTo(v)
    return static_vec(n, v), Δ -> (NoTangent(), NoTangent(), proj(collect(unthunk(Δ))))
end
function ChainRulesCore.rrule(::typeof(static_mat), n::Val{N}, m::Val{M}, A::AbstractMatrix) where {N, M}
    proj = ProjectTo(A)
    return static_mat(n, m, A), Δ -> (NoTangent(), NoTangent(), NoTangent(), proj(collect(unthunk(Δ))))
end
function ChainRulesCore.rrule(::typeof(dense), v::StaticVector{N}) where {N}
    return dense(v), Δ -> (NoTangent(), SVector{N}(unthunk(Δ)))
end

# --- value + Jacobian of a parameter-free function ---

_outconv(::Nothing, y) = y isa StaticArray ? Vector(y) : y
_outconv(::Val{M}, y) where {M} = SVector{M}(y)

"""
    value_and_jacobian(g, out, x, args...) -> (y, J)

`y = g(x, args...)` and `J = ∂y/∂x` via ForwardDiff. `out = Val(M)` makes `y` an
`SVector{M}` (use with static `x`); `out = nothing` leaves it as returned.

`g` must have **no learnable parameters**, and `args` are treated as constants
(controls, time step): the custom rrule returns gradients only for `x`.
"""
function value_and_jacobian(g::G, out, x::AbstractVector, args...) where {G}
    gx = ξ -> _outconv(out, g(ξ, args...))
    return gx(x), ForwardDiff.jacobian(gx, x)
end

function ChainRulesCore.rrule(::typeof(value_and_jacobian), g::G, out, x::AbstractVector, args...) where {G}
    y, J = value_and_jacobian(g, out, x, args...)
    function value_and_jacobian_pullback(Δ)
        ȳ, J̄ = unthunk(Δ)
        x̄ = zero(x)
        if !(ȳ isa AbstractZero)
            x̄ = x̄ + J' * unthunk(ȳ)
        end
        if !(J̄ isa AbstractZero)
            J̄ = unthunk(J̄)
            # ∂⟨J̄, J(x)⟩/∂x by forward-over-forward
            x̄ = x̄ + ForwardDiff.gradient(ξ -> dot(J̄, value_and_jacobian(g, out, ξ, args...)[2]), x)
        end
        return (NoTangent(), NoTangent(), NoTangent(), x̄, map(_ -> NoTangent(), args)...)
    end
    return (y, J), value_and_jacobian_pullback
end

"""
    value_and_jacobian_p(g, out, x, p::NamedTuple, args...) -> (y, J)

Like [`value_and_jacobian`](@ref) for `y = g(x, args..., p)` with learnable physical
parameters `p` (a NamedTuple of scalars). The custom rrule returns gradients for both `x`
and `p`, computed with forward-mode AD (`p` is low-dimensional), so Zygote never traces `g`.
`args` are still treated as constants.
"""
function value_and_jacobian_p(g::G, out, x::AbstractVector, p::NamedTuple, args...) where {G}
    gx = ξ -> _outconv(out, g(ξ, args..., p))
    return gx(x), ForwardDiff.jacobian(gx, x)
end

function ChainRulesCore.rrule(::typeof(value_and_jacobian_p), g::G, out, x::AbstractVector,
                              p::NamedTuple{names}, args...) where {G, names}
    y, J = value_and_jacobian_p(g, out, x, p, args...)
    function value_and_jacobian_p_pullback(Δ)
        ȳ, J̄ = unthunk(Δ)
        ȳ = ȳ isa AbstractZero ? zero(y) : unthunk(ȳ)
        J̄ = J̄ isa AbstractZero ? zero(J) : unthunk(J̄)
        # ∂/∂x: J'ȳ + ∂⟨J̄, J⟩/∂x   (forward-over-forward)
        x̄ = J' * ȳ + ForwardDiff.gradient(ξ -> dot(J̄, value_and_jacobian_p(g, out, ξ, p, args...)[2]), x)
        # ∂/∂p of ⟨ȳ, y⟩ + ⟨J̄, J⟩
        φ = q -> begin
            pq = NamedTuple{names}(Tuple(q))
            yq, Jq = value_and_jacobian_p(g, out, x, pq, args...)
            dot(ȳ, yq) + dot(J̄, Jq)
        end
        p̄v = ForwardDiff.gradient(φ, collect(float.(values(p))))
        p̄ = Tangent{typeof(p)}(; NamedTuple{names}(Tuple(p̄v))...)
        return (NoTangent(), NoTangent(), NoTangent(), x̄, p̄, map(_ -> NoTangent(), args)...)
    end
    return (y, J), value_and_jacobian_p_pullback
end
