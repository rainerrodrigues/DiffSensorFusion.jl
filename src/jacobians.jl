# Inner-loop Jacobians for nested automatic differentiation.
#
# The EKF needs F = ∂f/∂x and H = ∂h/∂x at every step (inner AD), and training needs
# gradients of the whole rollout with respect to all learnable parameters (outer AD).
#
# Pitfall: Zygote's built-in adjoint for `ForwardDiff.jacobian(f, x)` returns
# `nothing` for `f`. If `f` closes over network weights (`x -> f(x, θ)`), the
# dependence of F on θ is dropped silently, and the gradient is wrong. This package
# never does that:
#
#   * Physics models carry no learnable parameters. They go through
#     `physics_value_and_jacobian`, whose rrule gives the exact cotangent with
#     respect to `x`, including the curvature term from F (forward-over-forward,
#     cheap for small n). Zygote never traces the physics code itself.
#   * Neural residuals use an analytic Jacobian for Dense chains, or Lux's
#     nested-AD-safe `ForwardDiff.jacobian(::StatefulLuxLayer, x)` otherwise (see
#     `networks.jl`).

"""
    physics_value_and_jacobian(f, x) -> (f(x), ∂f/∂x)

Value and ForwardDiff Jacobian of a **parameter-free** function `f`. Any constants
`f` closes over (controls, `dt`, beacon positions) are treated as data. Under
Zygote/ChainRules it is differentiable with respect to `x`, including the
second-order term coming from the Jacobian.
"""
function physics_value_and_jacobian(f, x::AbstractVector)
    return f(x), ForwardDiff.jacobian(f, x)
end

"""
    physics_jacobian(f, x)

`ForwardDiff.jacobian(f, x)` for a parameter-free `f`, differentiable with respect
to `x` (see [`physics_value_and_jacobian`](@ref)).
"""
physics_jacobian(f, x::AbstractVector) = ForwardDiff.jacobian(f, x)

# ∇ₓ ⟨J̄, J(x)⟩ by forward-over-forward
_jacobian_curvature(f, x, J̄) = ForwardDiff.gradient(ξ -> sum(J̄ .* ForwardDiff.jacobian(f, ξ)), x)

function ChainRulesCore.rrule(::typeof(physics_value_and_jacobian), f, x::AbstractVector)
    y, J = physics_value_and_jacobian(f, x)
    function physics_value_and_jacobian_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return NoTangent(), NoTangent(), ZeroTangent()
        ȳ, J̄ = unthunk(Δ[1]), unthunk(Δ[2])
        x̄ = ȳ isa AbstractZero ? zeros(eltype(J), length(x)) : J' * ȳ
        J̄ isa AbstractZero || (x̄ = x̄ + _jacobian_curvature(f, x, J̄))
        return NoTangent(), NoTangent(), x̄
    end
    return (y, J), physics_value_and_jacobian_pullback
end

function ChainRulesCore.rrule(::typeof(physics_jacobian), f, x::AbstractVector)
    J = ForwardDiff.jacobian(f, x)
    function physics_jacobian_pullback(J̄)
        J̄ = unthunk(J̄)
        J̄ isa AbstractZero && return NoTangent(), NoTangent(), ZeroTangent()
        return NoTangent(), NoTangent(), _jacobian_curvature(f, x, J̄)
    end
    return J, physics_jacobian_pullback
end
