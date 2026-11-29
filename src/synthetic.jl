#=
Synthetic benchmark: a 2D point mass, state x = [px, py, vx, vy], control u = [ax, ay].
The nominal model is a frictionless double integrator; the true system also has
quadratic aerodynamic drag, which the residual network has to discover.
Measurements are range and bearing from a beacon at the origin (nonlinear h). Bearings are
wrapped to (-π, π], so filters need `residual = AngleResidual(2)` on the observation model.
=#

"""
Nominal double-integrator physics (known model). Indexing with `SA[...]` keeps the
result an `SVector` (no heap allocation) for both static and plain inputs.
"""
function double_integrator(x, u, dt)
    p = x[SA[1, 2]]; v = x[SA[3, 4]]
    return vcat(p .+ dt .* v .+ (dt^2 / 2) .* u, v .+ dt .* u)
end

"""True dynamics: double integrator plus quadratic drag `-c‖v‖v` (unknown to the filter)."""
function drag_dynamics(x, u, dt; c = 0.3)
    v = x[SA[3, 4]]
    a = u .- c * norm(v) .* v
    return double_integrator(x, a, dt)
end

"""Range–bearing sensor relative to a beacon at `beacon` (default origin)."""
range_bearing(x; beacon = (0.0, 0.0)) = begin
    dx = x[1] - beacon[1]; dy = x[2] - beacon[2]
    SVector(sqrt(dx^2 + dy^2), atan(dy, dx))
end

"""
    simulate(rng; T = 200, dt = 0.05, σ_acc = 0.3, σ_range = 0.1, σ_bearing = 0.02, c = 0.3)

Simulate a trajectory under smooth random controls. With `dropout > 0`, each measurement is
missing (`nothing`) with that probability. Returns a NamedTuple
`(; x0, P0, U, Z, X)` ready for [`filter_loss`](@ref). `x0` is a perturbed initial
guess; `P0` reflects that uncertainty.
"""
function simulate(rng::AbstractRNG; T::Int = 200, dt = 0.05, σ_acc = 0.3,
                  σ_range = 0.1, σ_bearing = 0.02, c = 0.3, dropout = 0.0)
    x = [4.0 + randn(rng), 4.0 + randn(rng), randn(rng), randn(rng)]
    ϕ = 2π .* rand(rng, 2); ω = 0.5 .+ rand(rng, 2)
    X = Vector{Vector{Float64}}(undef, T)
    U = Vector{Vector{Float64}}(undef, T)
    Z = dropout > 0 ? Vector{Union{Nothing, Vector{Float64}}}(undef, T) : Vector{Vector{Float64}}(undef, T)
    xtrue0 = copy(x)
    for k in 1:T
        t = k * dt
        u = 2.0 .* sin.(ω .* t .+ ϕ)
        w = σ_acc .* randn(rng, 2)  # random acceleration disturbance
        x = drag_dynamics(x, u, dt; c) .+ vcat((dt^2 / 2) .* w, dt .* w)
        zn = range_bearing(x) .+ [σ_range, σ_bearing] .* randn(rng, 2)
        z = [zn[1], wrap_angle(zn[2])]   # a real sensor reports bearings in (-π, π]
        X[k], U[k], Z[k] = x, u, z
        # sensor dropout: no reading this step (random draw only when enabled, so the
        # data are unchanged for dropout = 0)
        dropout > 0 && rand(rng) < dropout && (Z[k] = nothing)
    end
    P0 = Matrix(Diagonal([0.1, 0.1, 0.1, 0.1]))
    x0 = xtrue0 .+ sqrt.(diag(P0)) .* randn(rng, 4)
    return (; x0, P0, U, Z, X)
end
