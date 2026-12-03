#=
Multi-sensor fusion with sensors at different rates, trained from sensor data alone.

    julia --project=. -t auto examples/fuse_sensors.jl

The same target as the other examples (point mass with quadratic drag) is observed by
- a range–bearing beacon at the origin, every 5th step (accurate bearing, noisy range), and
- a GPS-like position sensor every 2nd step, with an unknown constant bias of (0.5, -0.3).

The filter learns the drag coefficient, the GPS bias, the acceleration noise and both sensors'
noise covariances, without ground truth. It is then compared with filters that use only one
of the sensors.
=#
using DiffSensorFusion, Random, LinearAlgebra, Printf, StaticArrays

rng = Xoshiro(42)
dt = 0.05
data(n, T) = [simulate_multisensor(rng; T, dt, beacon_every = 5, gps_every = 2) for _ in 1:n]
train_set, test_set = data(16, 200), data(8, 400)
sensor_only(set; sensors) = [(; t.x0, t.P0, t.U, Z = NamedTuple{sensors}(map(s -> t.Z[s], sensors))) for t in set]

drag_model(x, u, dt, p) = drag_dynamics(x, u, dt; c = p.c)
biased_gps(x, p) = x[SA[1, 2]] .+ SVector(p.bx, p.by)
transition() = HybridTransition(drag_model, 4, 2, dt; nn = nothing, params = (c = 0.05,), positive = (:c,))
sensor_models = (beacon = HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)),
                 gps = HybridObservation(biased_gps, 4, 2; params = (bx = 0.0, by = 0.0)))
noise_models = (beacon = CovarianceParam(2; diagonal = true), gps = ScalarCovariance(2))
initial_R = (beacon = Diagonal([0.05, 0.005]), gps = 1.0)

function fit(sensors)
    f = DEKF(transition(), NamedTuple{sensors}(map(s -> sensor_models[s], sensors));
             Q = white_acceleration_noise(dt; isotropic = true),
             R = NamedTuple{sensors}(map(s -> noise_models[s], sensors)))
    θ0, st = init_params(Xoshiro(0), f; Q0 = 0.5, R0 = NamedTuple{sensors}(map(s -> initial_R[s], sensors)))
    θ, _ = train(f, θ0, st, sensor_only(train_set; sensors); maxiters = 500, lr = 3e-3, window = 50,
                 batchsize = 8, rng = Xoshiro(1), verbose = false)
    test = sensor_only(test_set; sensors) .|> t -> merge(t, (; X = test_set[findfirst(==(t.U), [s.U for s in test_set])].X))
    rmse = sum(state_rmse(run_filter(f, θ, st, t).X̂, t.X) for t in test) / length(test)
    return f, θ, st, rmse, test
end

results = Dict(s => fit(s) for s in ((:beacon,), (:gps,), (:beacon, :gps)))

println("Test RMSE (position and velocity):")
for s in ((:beacon,), (:gps,), (:beacon, :gps))
    @printf "  %-16s %.4f\n" join(s, " + ") results[s][4]
end
# With GPS alone, a constant bias is indistinguishable from the target being elsewhere, so the
# bias is unidentifiable and wanders during training; the beacon is what pins it down.
fg, θg, _ = results[(:gps,)]
pg = physical_params(fg, θg).observation.gps
@printf "  (GPS-only filter learned bias (%.2f, %.2f): unidentifiable without the beacon)\n" pg.bx pg.by

f, θ, st, _, test = results[(:beacon, :gps)]
p = physical_params(f, θ)
Q, R = noise_covariances(f, θ)
println("\nFused filter, learned from sensor data only:")
@printf "  drag c        = %.3f   (true 0.3)\n" p.transition.c
@printf "  GPS bias      = (%.3f, %.3f)   (true (0.5, -0.3))\n" p.observation.gps.bx p.observation.gps.by
@printf "  accel var σa² = %.3f   (true 0.09)\n" driving_noise(f.Q, θ.q)[1, 1]
@printf "  GPS var       = %.3f   (true 0.09)\n" R.gps[1, 1]
println("  beacon R diag = ", round.(diag(R.beacon); sigdigits = 3), "   (true [0.01, 0.0004])")
println()
print_consistency(consistency_report(f, θ, st, test; burnin = 20); label = "  ")
