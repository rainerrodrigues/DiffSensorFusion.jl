# End-to-end example: learn unmodelled drag + noise covariances inside an EKF.
#
#   julia --project=. examples/drag_tracking.jl
#
# DSF_EXAMPLE_ITERS=20 runs a short version (as in CI).
#
# The filter knows only constant-acceleration kinematics and a range–bearing sensor
# model. The true system has aerodynamic drag. We compare on held-out trajectories:
#   1. Nominal EKF       – physics only, hand-picked Q and R
#   2. Learned-noise EKF – physics only, Q and R trained
#   3. Hybrid dEKF       – physics + neural residual, Q and R trained

using DiffSensorFusion
using DiffSensorFusion.Synthetic
using Random, Printf, Optimisers, LinearAlgebra

rng = Xoshiro(42)
const T_TRAIN, T_TEST = 200, 300
const ITERS = parse(Int, get(ENV, "DSF_EXAMPLE_ITERS", "600"))

train_data = [Synthetic.simulate(rng; T = T_TRAIN) for _ in 1:8]
test_data  = [Synthetic.simulate(rng; T = T_TEST) for _ in 1:5]

sensor = HybridObservation(Synthetic.range_bearing(Synthetic.BEACON), 2;
                           residual = AngleResidual(2))

physics_only = DiffEKF(HybridTransition(Synthetic.nominal_step, 4), sensor)
hybrid = DiffEKF(HybridTransition(Synthetic.nominal_step, 4;
                                  net = build_residual_net(6, 4; hidden = 32),
                                  input_scale = [0.2, 0.2, 1.0, 1.0, 1.0, 1.0]),
                 sensor)

# Supervised state MSE + innovation NLL (set mse_weight = 0 for self-supervised).
spec = FilterLoss(nll_weight = 1.0, mse_weight = 10.0, burn_in = 5)
opt  = OptimiserChain(ClipNorm(10.0), Adam(3e-3))

function evaluate(ekf, θ, st, data)
    pos = vel = 0.0
    for t in data
        r = run_filter(ekf, θ, st, t)
        pos += Synthetic.position_rmse(r.x, t.X)
        vel += Synthetic.velocity_rmse(r.x, t.X)
    end
    return pos / length(data), vel / length(data)
end

θ_nom, st_nom = setup(rng, physics_only; q_std = 0.05, r_std = [0.5, 0.05])

println("Training physics-only filter (Q, R only)…")
θ_qr, _ = train(physics_only, θ_nom, st_nom, train_data;
                loss = spec, optimizer = opt, iters = cld(ITERS, 2), window = 50, batchsize = 8,
                rng, log_every = 100)

θ_hyb0, st_hyb = setup(rng, hybrid; q_std = 0.05, r_std = [0.5, 0.05])
println("Training hybrid dEKF (residual net + Q, R)…")
θ_hyb, hist = train(hybrid, θ_hyb0, st_hyb, train_data;
                    loss = spec, optimizer = opt, iters = ITERS, window = 50, batchsize = 8,
                    rng, log_every = 100)

println("\nHeld-out test set ($(length(test_data)) trajectories × $T_TEST steps)")
println(rpad("Model", 22), lpad("pos RMSE [m]", 14), lpad("vel RMSE [m/s]", 16))
for (name, ekf, θ, st) in [("Nominal EKF", physics_only, θ_nom, st_nom),
                           ("Learned-noise EKF", physics_only, θ_qr, st_nom),
                           ("Hybrid dEKF", hybrid, θ_hyb, st_hyb)]
    p, v = evaluate(ekf, θ, st, test_data)
    println(rpad(name, 22), lpad(@sprintf("%.4f", p), 14), lpad(@sprintf("%.4f", v), 16))
end

Q, R = noise_covariances(hybrid, θ_hyb)
println("\nLearned measurement noise std (range, bearing): ", round.(sqrt.(diag(R)); sigdigits = 3))
println("True measurement noise std:                     [0.2, 0.02]")
