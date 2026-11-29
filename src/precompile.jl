# Compile the common paths at precompile time: building a filter, running it, and
# taking a gradient of the loss, for physics-only and analytic-MLP models.
@setup_workload begin
    rng = Random.Xoshiro(0)
    sensor = HybridObservation(Synthetic.range_bearing(Synthetic.BEACON), 2;
                               residual = AngleResidual(2))
    traj = Synthetic.simulate(rng; T = 4)
    @compile_workload begin
        for net in (nothing, build_residual_net(6, 4; hidden = 4))
            ekf = DiffEKF(HybridTransition(Synthetic.nominal_step, 4; net), sensor)
            θ, st = setup(rng, ekf)
            run_filter(ekf, θ, st, traj)
            Zygote.gradient(p -> trajectory_loss(ekf, p, st, traj, FilterLoss(mse_weight = 1.0)), θ)
        end
    end
end
