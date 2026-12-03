#=
Grey-box system identification: learn the drag coefficient inside the physics model,
together with Q and R, from sensor data alone (no ground truth).

    julia --project=. -t auto examples/identify_drag.jl

Same data as examples/train_drag.jl. There, a residual network has to learn the missing
drag force; here the model already has the right structure, `-c‖v‖v`, and only the
coefficient `c` is unknown. Process noise is modelled as white acceleration noise
(`Q = σa² G Gᵀ`, one parameter) instead of a free 4×4 matrix, which makes it identifiable.
=#
using DiffSensorFusion, Random, LinearAlgebra, Printf

rng = Xoshiro(42)
dt = 0.05
train_set = [simulate(rng; T = 200, dt) for _ in 1:16]
test_set = [simulate(rng; T = 400, dt) for _ in 1:8]
sensor_only = [(; tr.x0, tr.P0, tr.U, tr.Z) for tr in train_set]   # no ground truth used

# Physics with a learnable, positive drag coefficient, starting 6× too small
drag_model(x, u, dt, p) = drag_dynamics(x, u, dt; c = p.c)
f = DEKF(HybridTransition(drag_model, 4, 2, dt; nn = nothing, params = (c = 0.05,), positive = (:c,)),
         HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2));
         Q = white_acceleration_noise(dt; isotropic = true), R = CovarianceParam(2; diagonal = true))
# Q0 is the initial acceleration variance σa² (true 0.09), here ~5× too large
θ0, st = init_params(rng, f; Q0 = 0.5, R0 = Diagonal([0.05, 0.005]))

evaluate(θ) = sum(state_rmse(run_filter(f, θ, st, tr).X̂, tr.X) for tr in test_set) / length(test_set)
@printf "Before: c = %.4f, test RMSE = %.4f\n" physical_params(f, θ0).transition.c evaluate(θ0)

# The likelihood is flat in σa², so average 8 windows per step to cut gradient noise
θ, losses = train(f, θ0, st, sensor_only; maxiters = 600, lr = 3e-3, window = 50, batchsize = 8,
                  rng, callback_every = 150)

Q, R = noise_covariances(f, θ)
@printf "After:  c = %.4f (true 0.3), test RMSE = %.4f\n" physical_params(f, θ).transition.c evaluate(θ)
println("Learned R diag: ", round.(diag(R); sigdigits = 3), "   (true: [0.01, 0.0004])")
@printf "Learned acceleration variance σa² = %.3f (true 0.09)\n" driving_noise(f.Q, θ.q)[1, 1]
println()
print_consistency(consistency_report(f, θ, st, test_set; burnin = 20); label = "grey-box  ")
