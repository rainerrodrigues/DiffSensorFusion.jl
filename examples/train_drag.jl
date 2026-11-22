#=
End-to-end dEKF training on the synthetic drag problem.

    julia --project=. examples/train_drag.jl

The nominal model is a frictionless double integrator; the true system has quadratic
drag. The filter learns (1) a residual network for the missing drag and (2) Q and R.
=#
using DiffSensorFusion, Random, LinearAlgebra, Printf

rng = Xoshiro(42)
dt = 0.05

train_set = [simulate(rng; T = 200, dt) for _ in 1:16]
test_set = [simulate(rng; T = 400, dt) for _ in 1:8]

# Physics-only baseline (no residual network), with the same hand-picked noise guesses
baseline = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing),
                HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)); R = CovarianceParam(2; diagonal = true))
θb, stb = init_params(rng, baseline; Q0 = 1e-3, R0 = Diagonal([0.05, 0.005]))

# Hybrid dEKF: physics + residual MLP, learnable full Q and diagonal R
model = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = residual_mlp(6, 4; hidden = 32)),
             HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)); R = CovarianceParam(2; diagonal = true))
θ0, st = init_params(rng, model; Q0 = 1e-3, R0 = Diagonal([0.05, 0.005]))

evaluate(f, θ, st) = mean(state_rmse(run_filter(f, θ, st, tr).X̂, tr.X) for tr in test_set)
mean(x) = sum(x) / length(x)

@printf "Baseline (physics only, untuned Q/R): test RMSE = %.4f\n" evaluate(baseline, θb, stb)
@printf "Hybrid before training:               test RMSE = %.4f\n" evaluate(model, θ0, st)

# Stage 1: short random windows (cheap, stable). Stage 2: full trajectories.
θ1, l1 = train(model, θ0, st, train_set; maxiters = 400, lr = 3e-3, window = 50,
               mse_weight = 1.0, nll_weight = 1.0, rng, callback_every = 100)
θ, l2 = train(model, θ1, st, train_set; maxiters = 100, lr = 1e-3,
              mse_weight = 1.0, nll_weight = 1.0, rng, callback_every = 50)

@printf "Hybrid after training:                test RMSE = %.4f\n" evaluate(model, θ, st)

# Self-supervised variant on the baseline: learn only Q and R from sensor data (no ground truth)
θbs, _ = train(baseline, θb, stb, [(; tr.x0, tr.P0, tr.U, tr.Z) for tr in train_set];
               maxiters = 300, lr = 1e-2, window = 50, mse_weight = 0.0, rng, verbose = false)
@printf "Baseline with self-supervised Q/R:    test RMSE = %.4f\n" evaluate(baseline, θbs, stb)

Q, R = noise_covariances(model, θ)
println("\nLearned R diag:  ", round.(diag(R); sigdigits = 3), "   (true: [0.01, 0.0004])")
println("Learned Q diag:  ", round.(diag(Q); sigdigits = 3))

# Consistency: do the filters' covariances match their actual errors? (8 test runs, skip transient)
println("\nConsistency on the test set (NEES needs ground truth, NIS needs only sensor data):")
print_consistency(consistency_report(baseline, θb, stb, test_set; burnin = 20); label = "physics, untuned Q/R  ")
print_consistency(consistency_report(baseline, θbs, stb, test_set; burnin = 20); label = "physics, learned Q/R  ")
print_consistency(consistency_report(model, θ, st, test_set; burnin = 20); label = "hybrid, trained       ")
