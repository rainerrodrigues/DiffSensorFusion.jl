# DiffSensorFusion.jl release notes

## v0.2.0

### Breaking
- **Smaller public API.** Only user-facing names are exported (39, down from 64).
  Internals stay reachable as `DiffSensorFusion.name`:
  - covariance helpers: `vec_to_spd`, `spd_to_vec`, `build_cov`, `init_cov_vec`, `cov_dim`, `AbstractCovParam`
  - static-array helpers: `static_vec`, `static_mat`, `dense`
  - Jacobian rules: `value_and_jacobian`, `value_and_jacobian_p`, `mlp_value_and_jacobian`,
    `nn_value_and_jacobian`, `lux_nn_value_and_jacobian`, `transition_and_jacobian`,
    `observation_and_jacobian`, `BoundControl`
  - training internals: `random_window`, `filter_state_at`, `nsteps`, `sensor_data`,
    `innovation_nll`, `invsoftplus`, `n_tril`
- `ekf_step` takes the model and parameters, `ekf_step(x, P, u, z, f, θ, st, Q, R)`.
- `train` returns the parameters after the last iteration. Before, Optimization.jl's
  `save_best` default returned the iterate with the lowest loss on its own random batch.
- Single-sensor validation messages count steps from `U` (e.g. `Z has 20 steps but U has 10`).

### New
- **Multi-sensor fusion:** a NamedTuple of observation models, with per-sensor `R`, parameters
  and readings at different rates (`simulate_multisensor`, `examples/fuse_sensors.jl`).
- **Missing measurements:** a `nothing` or NaN reading gives a predict-only step
  (`predict_step`, `update_step`, `simulate(...; dropout)`).
- **Learnable physical parameters** in physics and sensor models (`params`, `positive`,
  `physical_params`, `examples/identify_drag.jl`).
- **Structured noise:** `ScalarCovariance`, `StructuredCovariance`,
  `white_acceleration_noise`, `driving_noise`.
- **Consistency checks:** `consistency_report`, `print_consistency`, `nees`, `nis`,
  `consistency_test`, `chi2_quantile`.
- **Training:** `batchsize`, parallel batch gradients (`threaded`), `cov_lr_scale`,
  `phys_lr_scale`, a non-finite-step guard (`max_nonfinite`), and window warm starts.
- **Input validation:** `validate_trajectory`.
- **Performance:** StaticArrays filter path; hand-written Jacobian rules for physics, Dense
  networks and any other Lux layer; type-stable, allocation-free loop on Julia 1.10 and newer.
- **Startup latency:** a precompile workload cuts the time until training is running in a fresh
  session by about two thirds (e.g. 34 s to 11 s for a grey-box model with your own physics
  function). Package precompilation takes about 68 s instead of 3 s.

### Infrastructure
- CI on Julia LTS and latest (Linux, macOS, Windows), a weekly scheduled run, a
  minimum-dependency-versions job, Aqua.jl checks, CompatHelper and Dependabot.
- MIT license, TagBot release workflow, and a newly generated package UUID
  (`1124617b-a116-4d7c-b92c-90300adeda24`) ahead of registration.
