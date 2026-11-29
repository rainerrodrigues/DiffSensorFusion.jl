# Changelog

## v0.2.0

Performance and memory:

- Hand-written reverse-mode rules for the covariance prediction
  (`covariance_predict`) and the measurement update (`kalman_update`). The update
  factorises `S` once with Cholesky and reuses the factor for the gain, the solve and
  the log-determinant.
- Analytic input Jacobian for `Chain`s of `Dense` layers (`AnalyticMLP`), chosen
  automatically by `residual_net`. Other Lux models use Lux's nested AD
  (`NestedADNet`).
- The physics value and Jacobian come from one rrule (`physics_value_and_jacobian`),
  so Zygote no longer traces the physics code.
- Network weights are bound once per loss evaluation, and measurement data is
  non-differentiable. This removes per-step cotangents that made gradient cost
  quadratic in the trajectory length.
- Gradient checkpointing: `trajectory_loss(...; checkpoint = c)` and
  `train(...; checkpoint = c)`.
- Training windows are views; `random_windows` builds only the sampled windows.
- `run_filter` returns typed vectors and can skip storing covariances
  (`store_covariances = false`).
- A PrecompileTools workload shortens the time to the first gradient.

On the 200-step benchmark (`benchmark/filter.jl`), the hybrid gradient went from
325 ms / 262 MiB to about 30 ms / 30 MiB.

Robustness:

- Constructors validate dimensions and arguments: `Trajectory`, `DiffEKF` (Q/R sizes),
  covariance types, `FilterLoss`, `window`.
- `train` skips iterations with a non-finite loss or gradient, or a
  non-positive-definite innovation covariance, and stops after `max_failures`
  consecutive failures. It doesn't mutate the initial parameters.

API changes (**breaking**):

- `ekf_step` returns `(x, P, nll)` instead of `(x, P, y, S)`. Innovations and their
  covariances are in `run_filter(...).y` and `.S`, and `run_filter(...).nll` holds the
  per-step likelihood.
- `ekf_step_core` is replaced by `covariance_predict` and `kalman_update`.
- `angle_residual(idx)` now returns an `AngleResidual` (the name is kept as an alias).
- `optimization_problem` moved to a package extension: load `Optimization` to use it.
- New: `window`, `AngleResidual`, `residual_net`, `AnalyticMLP`, `NestedADNet`,
  `net_value_and_jacobian`, `physics_value_and_jacobian`, `setup(ekf)` without an RNG.

Tooling: CI on Julia 1.10, 1.11 and the latest release (Linux, macOS) with coverage;
example smoke test; benchmark summary; pre-commit lint; JET; Aqua; CodeQL for the
workflows; Dependabot with auto-merge for minor updates; CompatHelper; TagBot;
Documenter docs.

## v0.1.0

- Initial differentiable EKF with hybrid physics + Lux residual models, learned
  `Q`/`R`, innovation-NLL and state-MSE losses, and training with Optimisers.jl or
  Optimization.jl.
