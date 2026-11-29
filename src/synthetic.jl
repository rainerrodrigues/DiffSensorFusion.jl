"""
    Synthetic

A synthetic benchmark for model mismatch: a planar point mass with state
`x = [px, py, vx, vy]` and commanded acceleration `u = [ax, ay]`.

* The *nominal* model (what the filter knows) is constant-acceleration kinematics.
* The *true* system also has linear + quadratic aerodynamic drag, which the nominal
  model ignores. The residual network has to learn it.
* The sensor measures range and bearing to a fixed beacon (a nonlinear `h`).
"""
module Synthetic

using LinearAlgebra
using Random
using ..DiffSensorFusion: Trajectory

"""Nominal constant-acceleration kinematics (known physics)."""
function nominal_step(x, u, dt)
    p = x[1:2]
    v = x[3:4]
    return vcat(p + dt * v + (dt^2 / 2) * u, v + dt * u)
end

"""True dynamics: the same kinematics plus drag `-k₁ v - k₂ v‖v‖`."""
function true_step(x, u, dt; k1 = 0.3, k2 = 0.15)
    v = x[3:4]
    a = u - k1 * v - k2 * v * norm(v)
    return nominal_step(x, a, dt)
end

"""Range–bearing sensor to a beacon at `b`."""
range_bearing(b) = x -> begin
    d = x[1:2] - b
    [sqrt(sum(abs2, d)), atan(d[2], d[1])]
end

const BEACON = [-15.0, -15.0]

"""Smooth random acceleration profile: a sum of a few random sinusoids per axis."""
function random_controls(rng::AbstractRNG, T::Int, dt; amp = 1.5, ncomp = 3)
    t = (1:T) .* dt
    U = [zeros(2) for _ in 1:T]
    for ax in 1:2, _ in 1:ncomp
        A = amp * rand(rng) / ncomp * 2
        ω = 0.2 + 1.3 * rand(rng)
        φ = 2π * rand(rng)
        for k in 1:T
            U[k][ax] += A * sin(ω * t[k] + φ)
        end
    end
    return U
end

"""
    simulate(rng; T = 200, dt = 0.1, q_std = [0.002, 0.002, 0.02, 0.02],
             r_std = [0.2, 0.02], beacon = BEACON, meas_every = 1)

Simulate the true system and return a `Trajectory` with ground truth. `meas_every = k`
keeps only every k-th measurement (the others are `nothing`).
"""
function simulate(rng::AbstractRNG; T::Int = 200, dt = 0.1,
                  q_std = [0.002, 0.002, 0.02, 0.02], r_std = [0.2, 0.02],
                  beacon = BEACON, meas_every::Int = 1, x0 = nothing)
    h = range_bearing(beacon)
    xtrue0 = x0 === nothing ? vcat(2 .* randn(rng, 2), randn(rng, 2)) : x0
    U = random_controls(rng, T, dt)
    X = Vector{Vector{Float64}}(undef, T)
    Z = Vector{Union{Nothing, Vector{Float64}}}(undef, T)
    x = xtrue0
    for k in 1:T
        x = true_step(x, U[k], dt) + q_std .* randn(rng, 4)
        X[k] = x
        Z[k] = k % meas_every == 0 ? h(x) + r_std .* randn(rng, 2) : nothing
    end
    P0 = Matrix(Diagonal([0.5, 0.5, 0.5, 0.5] .^ 2))
    x0_est = xtrue0 + sqrt.(diag(P0)) .* randn(rng, 4)
    return Trajectory(x0_est, P0, U, Z, X, dt)
end

"""Position RMSE of filtered estimates against ground truth."""
position_rmse(xs, X) = sqrt(sum(sum(abs2, x[1:2] - xt[1:2]) for (x, xt) in zip(xs, X)) / length(X))

"""Velocity RMSE of filtered estimates against ground truth."""
velocity_rmse(xs, X) = sqrt(sum(sum(abs2, x[3:4] - xt[3:4]) for (x, xt) in zip(xs, X)) / length(X))

end # module
