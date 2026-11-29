# DiffSensorFusion.jl

[![CI](https://github.com/rainerrodrigues/DiffSensorFusion.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/rainerrodrigues/DiffSensorFusion.jl/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://rainerrodrigues.github.io/DiffSensorFusion.jl/dev/)
[![codecov](https://codecov.io/gh/rainerrodrigues/DiffSensorFusion.jl/graph/badge.svg)](https://codecov.io/gh/rainerrodrigues/DiffSensorFusion.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

A differentiable Extended Kalman Filter (dEKF) for hybrid physics + neural sensor fusion
in Julia. Known kinematics and sensor models are augmented with `Lux.jl` residual
networks. The noise covariances `Q` and `R` are learned through positive-definite
parameterisations, and the whole predict–update recursion is trained end to end with
Zygote.

```
x⁺ = f_physics(x, u, dt) + NN_θ([x; u])        F = ∂f/∂x  (ForwardDiff / analytic MLP)
z  = h_physics(x)        + NN_φ(x)              H = ∂h/∂x
Q  = L_q L_qᵀ + ϵI,   R = Diagonal(softplus(r)² + ϵ)        loss → Zygote (outer)
```

## Quick start

```julia
using DiffSensorFusion, DiffSensorFusion.Synthetic, Random

rng = Xoshiro(0)
ekf = DiffEKF(
    HybridTransition(Synthetic.nominal_step, 4; net = build_residual_net(6, 4)),
    HybridObservation(Synthetic.range_bearing(Synthetic.BEACON), 2; residual = AngleResidual(2)),
)
θ0, st = setup(rng, ekf; q_std = 0.05, r_std = [0.5, 0.05])   # θ0.f, θ0.h, θ0.q, θ0.r

data = [Synthetic.simulate(rng; T = 200) for _ in 1:8]          # Vector{Trajectory}
spec = FilterLoss(nll_weight = 1.0, mse_weight = 10.0)           # mse_weight = 0 → self-supervised

θ, history = train(ekf, θ0, st, data; loss = spec, iters = 600, window = 50,
                   optimizer = OptimiserChain(ClipNorm(10.0), Adam(3e-3)))

result = run_filter(ekf, θ, st, data[1])   # result.x, .P, .y, .S, .nll
```

Optimization.jl solvers work through a package extension:

```julia
using Optimization, OptimizationOptimisers
prob = optimization_problem(ekf, θ0, st, data; loss = spec)
sol  = solve(prob, OptimiserChain(ClipNorm(10.0), Adam(1e-3)); maxiters = 300)
```

## Features

- **Correct nested AD.** The common `ForwardDiff.jacobian(x -> f(x, θ), x)` pattern
  silently drops the Jacobian's dependence on the network weights under Zygote. Here,
  physics Jacobians have their own second-order rrule, and networks use an analytic
  layer-by-layer Jacobian (`AnalyticMLP`) or Lux's nested-AD-safe path (`NestedADNet`).
  End-to-end gradients are tested against finite differences.
- **Fast, lean gradients.** The covariance prediction and Joseph-form measurement
  update have hand-written adjoints, with one Cholesky factorisation per step. Network
  weights are bound once per rollout, and measurement data is non-differentiable.
- **Gradient checkpointing** (`checkpoint = c`) for long trajectories: peak memory
  scales with `T/c + c` instead of `T`.
- **Robust training.** Inputs are validated. Non-finite or non-positive-definite steps
  are skipped. Gradient norms are clipped by default.
- Missing measurements (`nothing`) for multi-rate sensors, angle-wrapped innovations
  (`AngleResidual`), truncated-BPTT windows that are views, and innovation-NLL
  (self-supervised) or state-MSE (supervised) losses.

## Performance

`julia --project benchmark/filter.jl`: a 200-step rollout, state n = 4, measurement
m = 2, MLP 6→32→32→4, on CPU.

| Model | Loss [ms] | Gradient [ms] | Gradient allocations [MiB] |
| --- | --- | --- | --- |
| physics only | 0.8 | 10 | 7 |
| physics + `AnalyticMLP` | 1.4 | 30 | 30 |
| physics + `NestedADNet` | 2.3 | 268 | 247 |

v0.1 needed 325 ms and 262 MiB for the same hybrid gradient.

## Example

`julia --project examples/drag_tracking.jl` learns unmodelled aerodynamic drag for a
point mass tracked by a range–bearing sensor. Held-out results (5 trajectories × 300
steps; the example runs in about 75 s on CPU, down from about 7 minutes in v0.1):

| Model | pos RMSE [m] | vel RMSE [m/s] |
| --- | --- | --- |
| Nominal EKF (physics, hand-picked Q/R) | 0.468 | 0.682 |
| Learned-noise EKF (physics, trained Q/R) | 0.226 | 0.399 |
| **Hybrid dEKF** (physics + residual net, trained Q/R) | **0.207** | **0.256** |

## Development

```bash
julia --project -e 'using Pkg; Pkg.test()'      # tests, including Aqua
julia --project benchmark/filter.jl             # benchmark
julia --project=docs docs/make.jl               # docs (needs a git checkout)
pip install pre-commit && pre-commit install    # the lint checks CI runs
```

CI (`.github/workflows`) runs the tests on Julia 1.10, 1.11 and the latest release
(Linux, and macOS for the latest) with Codecov coverage, an example smoke test, the
benchmark (reported in the job summary), pre-commit lint, JET static analysis, CodeQL
for the workflows, Documenter docs, CompatHelper, TagBot, and Dependabot with
auto-merge for minor updates.

## Not yet implemented

A differentiable UKF, a continuous–discrete EKF with `OrdinaryDiffEq` +
`SciMLSensitivity`, `StaticArrays` for allocation-free small filters, an Enzyme
backend, and a benchmark against `DifferenceEquations.jl`.

## License

MIT
