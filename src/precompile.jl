#=
Precompile workload: run the paths users hit first (loss, its gradient, run_filter, a training
step) on a tiny problem while the package precompiles, so that compiled code is cached instead
of recompiled in every new session. It covers a hybrid model with a residual network, a
grey-box model with a learnable physical parameter, and a two-sensor fusion model, all with
structured process noise.
Code specialised on a user's own physics or sensor functions still compiles on first use.
=#
using PrecompileTools: @setup_workload, @compile_workload

_pc_drag(x, u, dt, p) = drag_dynamics(x, u, dt; c = p.c)
_pc_gps(x, p) = x[SA[1, 2]] .+ SVector(p.bx, p.by)

@setup_workload begin
    dt = 0.05
    traj = simulate(Random.Xoshiro(1); T = 12, dt)
    mtraj = simulate_multisensor(Random.Xoshiro(1); T = 12, dt)
    sensor = HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2))
    @compile_workload begin
        models = (DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = residual_mlp(6, 4; hidden = 8)), sensor;
                       Q = white_acceleration_noise(dt), R = CovarianceParam(2; diagonal = true)),
                  DEKF(HybridTransition(_pc_drag, 4, 2, dt; nn = nothing, params = (c = 0.1,), positive = (:c,)), sensor;
                       Q = white_acceleration_noise(dt; isotropic = true), R = CovarianceParam(2; diagonal = true)))
        fused = DEKF(HybridTransition(_pc_drag, 4, 2, dt; nn = nothing, params = (c = 0.1,), positive = (:c,)),
                     (beacon = sensor, gps = HybridObservation(_pc_gps, 4, 2; params = (bx = 0.0, by = 0.0)));
                     Q = white_acceleration_noise(dt; isotropic = true),
                     R = (beacon = CovarianceParam(2; diagonal = true), gps = ScalarCovariance(2)))
        for (f, tr) in ((models[1], traj), (models[2], traj), (fused, mtraj))
            θ, st = init_params(Random.Xoshiro(0), f; Q0 = 0.1)
            filter_loss(f, θ, st, tr; mse_weight = 1.0)
            Zygote.gradient(t -> filter_loss(f, t, st, tr; mse_weight = 1.0), θ)
            run_filter(f, θ, st, tr)
            train(f, θ, st, [tr]; maxiters = 1, window = 8, verbose = false, threaded = false,
                  rng = Random.Xoshiro(2))
        end
    end
end
