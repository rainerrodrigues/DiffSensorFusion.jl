# DiffSensorFusion.jl

[![CI](https://github.com/rainerrodrigues/DiffSensorFusion.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/rainerrodrigues/DiffSensorFusion.jl/actions/workflows/CI.yml)

A differentiable Extended Kalman Filter (dEKF) for hybrid physics + neural sensor fusion
in Julia. Known kinematics are augmented with learnable Lux residual networks. The noise
covariances `Q` and `R` are learned through a Cholesky parameterisation, and the whole
filter is trained end to end with Zygote.

## Installation

Requires Julia 1.10 or newer. Until the package is registered, install it from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/rainerrodrigues/DiffSensorFusion.jl")
```

Once it's registered in Julia's General registry, `] add DiffSensorFusion` works too. The first
install precompiles for about a minute; that's what makes new sessions start quickly.

## Quick start

```julia
using DiffSensorFusion, Random, LinearAlgebra
rng, dt = Xoshiro(0), 0.05

model = DEKF(
    HybridTransition(double_integrator, 4, 2, dt; nn = residual_mlp(6, 4)),  # x⁺ = f_phys + NN
    HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2));    # known sensor, bearing wrapped
    R = CovarianceParam(2; diagonal = true))                                # independent channels

θ, st = init_params(rng, model; Q0 = 1e-3, R0 = Diagonal([0.05, 0.005]))
data  = [simulate(rng; T = 200, dt) for _ in 1:16]       # (; x0, P0, U, Z, X)

θ, losses = train(model, θ, st, data; window = 50, maxiters = 400, lr = 3e-3, mse_weight = 1.0)
est = run_filter(model, θ, st, data[1])                   # est.X̂, est.P̂, est.innovations
Q, R = noise_covariances(model, θ)
```

## Design notes

- **Jacobians and nested AD.** Each model is split into a parameter-free physics part and an
  optional network. The physics Jacobian comes from `value_and_jacobian`, which has its own
  forward-over-forward `rrule`, so Zygote never traces the physics code. For a network that is a
  `Chain` of biased `Dense` layers (activations `identity`, `tanh`, `sigmoid`, `relu`, `softplus`,
  or their `_fast` variants), `mlp_value_and_jacobian` carries the input-Jacobian forward
  alongside the activations. Its hand-written `rrule` backpropagates through both in a single
  reverse sweep. Any other Lux layer (other activations, no-bias layers, skip connections,
  ...) uses `lux_nn_value_and_jacobian`, whose own `rrule` differentiates through the
  Jacobian with one forward-over-reverse pass per state dimension.
  `fast_jacobian_supported(nn)` tells you which path a network takes. Neither path depends on
  Lux's or Zygote's rules for `ForwardDiff.jacobian`, which conflict as of Zygote 0.7.22. Taking `ForwardDiff.jacobian` of a plain closure that captures the
  network weights would **silently drop** the gradient that reaches them through `F`. The tests
  check that gradient against ForwardDiff.
- **StaticArrays.** `filter_loss(...; static = true)` (the default) and `run_filter` run the
  loop on `SVector`/`SMatrix`. Sizes come from the types of `x` and `z`, so `ekf_step` is
  type-stable, and the physics-only filter allocates almost nothing. Write physics functions
  with `x[SA[1, 2]]`-style indexing so they return `SVector`s (see `double_integrator`).
- **Noise covariances.** `Q` and `R` take any `AbstractCovParam`. All of them stay positive
  definite under unconstrained gradient steps.
  - `CovarianceParam(n)`: full `LLᵀ + ϵI`, where `L` has a softplus diagonal.
  - `CovarianceParam(n; diagonal = true)`: independent channels.
  - `ScalarCovariance(n)`: one shared variance, `σ²I`.
  - `StructuredCovariance(G; noise)`: `G Σw Gᵀ` with a fixed `G` and a learned driving-noise
    covariance `Σw`. `white_acceleration_noise(dt)` builds it for `[position; velocity]` states,
    and `driving_noise(f.Q, θ.q)` reads the learned `Σw`.
- **Numerics.** Joseph-form covariance update, explicit symmetrisation, and a Kalman gain from
  a linear solve (no `inv`).
- **Losses.** `filter_loss` mixes the innovation NLL `½(log det S + yᵀS⁻¹y)` (self-supervised)
  with a state MSE (supervised), using `nll_weight` and `mse_weight`.
- **Training.** Optimization.jl with `ClipNorm` + `Adam`. The covariance parameters get a
  larger learning rate (`cov_lr_scale = 10` by default). They are in log-like units and
  usually start an order of magnitude or more from the truth, while Adam moves each parameter
  by at most about `lr` per step. With a single learning rate, Q and R are still drifting
  when training stops. Each iteration averages the loss over `batchsize` trajectories
  (default 1), each optionally cut to a random window for truncated backprop. Raising
  `batchsize` reduces gradient noise, which helps parameters that only weakly affect the
  likelihood, such as noise variances. `train` returns the parameters after the last iteration;
  Optimization.jl's default `save_best` is turned off, because it compares losses on different
  random batches and would return whichever iterate drew the easiest batch. Each window starts from the
  filter's own estimate (`x`, `P`) just before it, computed with the current parameters
  (`warmstart = :filter`), so windows work without ground truth. The batch's gradients are
  computed in parallel on Julia's threads (`threaded = true`), with results identical to the
  serial computation. Steps with a NaN/Inf loss or gradient are skipped and counted; training
  warns about them at the end and stops with an explanation after `max_nonfinite` (10) in a row.
- **Missing measurements.** A reading that is `nothing` or contains NaN counts as missing: the
  filter only predicts at that step, and the loss has no likelihood term for it. `run_filter`
  reports NaN innovations there, and the consistency checks skip them. A measurement with some
  NaN components is treated as missing entirely. `simulate(...; dropout = p)` generates data with
  missing readings. With 30% dropout, grey-box training still recovers the drag coefficient
  (0.301, true 0.3).
- **Input validation.** `filter_loss`, `run_filter` and `train` check every trajectory first
  (`validate_trajectory`). Mismatched lengths, wrong dimensions, missing fields, and NaN/Inf in
  `x0`, `P0`, `U` or `X` produce one-line errors that name the field and step, e.g.
  `U has 10 steps but Z has 40`.
- **Angular measurements.** The innovation is `residual(z, z_pred)` on the observation model.
  `AngleResidual(idx)` wraps the chosen components to (-π, π]. Without it, a bearing that crosses
  ±π looks like a 2π error and the filter diverges.

## Example and tests

```bash
julia --project=. -t auto examples/train_drag.jl
julia --project=. -t auto examples/identify_drag.jl
julia --project=. -t auto examples/fuse_sensors.jl
julia --project=. -t auto examples/benchmark.jl
julia --project=. -e 'using Pkg; Pkg.test()'
```

Requires Julia 1.10 or newer. Internal helpers (covariance parameterisation, static-array
conversions, the Jacobian rules) aren't exported; reach them as `DiffSensorFusion.name`.
See [NEWS.md](NEWS.md) for changes between versions.

The test suite includes gradient checks against ForwardDiff and
[Aqua.jl](https://github.com/JuliaTesting/Aqua.jl) package-quality checks (method ambiguities,
type piracy, stale dependencies, compat bounds). It passes on Julia 1.10 (LTS) and 1.13, each
from a clean checkout with freshly resolved dependencies.

### Continuous integration

`.github/workflows/` contains:

- **CI.yml**: runs the tests on Julia LTS and the latest release (Linux), plus the latest
  release on macOS and Windows, with 2 threads. It also runs `examples/identify_drag.jl` as a
  smoke test, and tests the oldest dependency versions allowed by `[compat]` on Julia LTS. It
  runs on every push and pull request, and weekly (Mondays), so a breaking upstream release is
  caught even when nothing here changes.
- **CompatHelper.yml**: weekly pull requests that widen `[compat]` when dependencies release new
  major versions.
- **Dependabot** (`.github/dependabot.yml`): keeps the workflow actions up to date.

On the synthetic quadratic-drag benchmark (double-integrator prior, range–bearing sensor),
test RMSE was 0.98 for the physics-only filter, 0.41 after learning only Q/R
(self-supervised), and 0.31 for the trained hybrid dEKF. The learned R is
[0.0095, 0.00041], against a true value of [0.01, 0.0004]. RMSE varies with the random seed
(the hybrid ranged from 0.25 to 0.31 over 4 seeds), so single-run differences under a few
hundredths are noise.

Over those 4 seeds, the covariance learning-rate boost (`cov_lr_scale = 10`) recovered R on
every seed, while `cov_lr_scale = 1` left it inflated 3.4–3.6×. It also lowered the hybrid's
mean RMSE from 0.318 to 0.286 (better on all 4 seeds). The physics-only filter learning only
Q/R did slightly worse with calibrated R (mean 0.422 vs 0.404, worse on 3 of 4 seeds). When
the dynamics model is wrong (no drag term), the Q and R that best explain the innovations aren't
the ones that minimise state error.

## Learnable physical parameters (grey-box identification)

When you know the model's form but not its constants, make the constants learnable instead
of asking a network to rediscover the physics:

```julia
drag_model(x, u, dt, p) = drag_dynamics(x, u, dt; c = p.c)
f = DEKF(HybridTransition(drag_model, 4, 2, dt; nn = nothing, params = (c = 0.05,), positive = (:c,)),
         HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)))
θ, st = init_params(rng, f)
θ, _ = train(f, θ, st, sensor_only_data; window = 50, maxiters = 300, lr = 3e-3)
physical_params(f, θ).transition.c
```

- With `params`, the physics function takes a final argument, `physics(x, u, dt, p)`. The
  observation model works the same way, `h(x, p)`, for sensor biases or beacon positions.
- `positive` keeps the named parameters positive through a softplus.
- Values are stored unconstrained in `θ.f.phys` / `θ.h.phys`; `physical_params` returns them in
  physical units.
- `value_and_jacobian_p` has its own `rrule` that differentiates both the prediction and its
  Jacobian with respect to `p` in forward mode, so Zygote never traces the physics code.
- Physical parameters get a larger learning rate (`phys_lr_scale = 10`). In 300 iterations, `c`
  went from 0.05 to 0.13 without it and to 0.31 with it (true 0.3).

From sensor data only (`examples/identify_drag.jl`: white-acceleration Q, batches of 8,
600 iterations), everything is recovered:

- drag coefficient 0.05 → 0.296 (true 0.3)
- R = [0.0098, 0.00040] (true [0.01, 0.0004])
- acceleration variance σa² = 0.11 (true 0.09)

Test RMSE is 0.098, about 3× better than the black-box residual network (0.31), and both NEES
(0.88) and NIS (1.03) are consistent.

**Why structured Q matters.** A free 4×4 Q (10 parameters) is only weakly identifiable from
range and bearing measurements. With the same budget it ended with position entries 24–150×
too large and failed the NEES test:

| Same data, 900 iterations, batch 8 | Full Q (10 params) | White-acceleration Q (1 param) | True |
|---|---|---|---|
| Drag `c` | 0.301 | 0.302 | 0.3 |
| Test RMSE | 0.099 | 0.098 | |
| NEES ratio | 1.26, overconfident | 0.87, consistent | 1 |
| Q diagonal | 3.4e-6, 2.1e-5, 1.6e-4, 1.8e-4 | 1.8e-7, 1.8e-7, 2.8e-4, 2.8e-4 | 1.4e-7, 1.4e-7, 2.2e-4, 2.2e-4 |

The likelihood is nearly flat in σa² (going from 0.09 to 0.4 changes the per-step loss by
0.014), so mini-batches help. With one window per step, σa² was 0.14 after 300 iterations and
0.095 after 600; with batches of 8 it was 0.12 after 300, already passing the NEES test.

## Multi-sensor fusion

Pass a NamedTuple of observation models, one per sensor, and give the data one measurement
vector per sensor. Each vector has `nothing` at steps where that sensor has no reading, so
sensors can run at different rates:

```julia
biased_gps(x, p) = x[SA[1, 2]] .+ SVector(p.bx, p.by)
f = DEKF(transition,
         (beacon = HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)),
          gps    = HybridObservation(biased_gps, 4, 2; params = (bx = 0.0, by = 0.0)));
         Q = white_acceleration_noise(dt; isotropic = true),
         R = (beacon = CovarianceParam(2; diagonal = true), gps = ScalarCovariance(2)))
θ, st = init_params(rng, f; R0 = (beacon = Diagonal([0.05, 0.005]), gps = 1.0))
traj = (; x0, P0, U, Z = (beacon = [...], gps = [...]))   # any sensor order
```

- Each step predicts once, then updates with every sensor that has a reading, one after
  another. With independent sensor noise and linear models this matches a single joint update
  exactly; the tests check this, including the likelihood.
- Each sensor has its own `R`, innovation function and learnable parameters, in `θ.h.<name>`
  and `θ.r.<name>`. `physical_params`, `run_filter` and `consistency_report` report per sensor,
  e.g. `NIS[gps]`.
- A single-sensor model behaves exactly as before.

**Example** (`examples/fuse_sensors.jl`): a range–bearing beacon every 5th step plus a GPS-like
position sensor every 2nd step with an unknown bias of (0.5, −0.3). From sensor data only, the
fused filter recovers:

| Quantity | Learned | True |
|---|---|---|
| Drag `c` | 0.295 | 0.3 |
| GPS bias | (0.516, −0.295) | (0.5, −0.3) |
| Acceleration variance σa² | 0.084 | 0.09 |
| GPS variance | 0.088 | 0.09 |
| Beacon R diagonal | [0.0101, 0.00043] | [0.01, 0.0004] |

NEES (0.94), NIS for the beacon (0.96) and NIS for the GPS (1.03) are all consistent.

| Test RMSE | Beacon only | GPS only | Fused |
|---|---|---|---|
| | 0.131 | 5.65 | **0.120** |

GPS alone can't identify its bias: a constant offset looks the same as the target being
somewhere else. During training the bias wandered to (5.95, 1.24), which is why its RMSE is so
large. The beacon is what makes the bias observable.

## Consistency checks

`consistency_report(f, θ, st, trajs)` runs the filter on many trajectories and tests whether
its covariances match its actual errors (Bar-Shalom §5.4):

- **NIS** `yᵀS⁻¹y ~ χ²(m)` needs only sensor data.
- **NEES** `eᵀP⁻¹e ~ χ²(n)` needs ground truth.

At each step it averages over runs, checks the two-sided χ² acceptance region, and reports
`:consistent`, `:overconfident` (covariance too small) or `:underconfident` (too large).
`nis`, `nees`, `consistency_test` and `chi2_quantile` are exported for custom analyses.

On a linear-Gaussian system with the true Q and R, both tests read consistent (NEES 3.90 vs 4,
NIS 2.01 vs 2); scaling R by 0.1 or 10 is flagged in the right direction. On the drag example
(8 test runs, first 20 steps skipped):

| Filter | NEES (expect 4) | NIS (expect 2) |
|---|---|---|
| Physics only, untuned Q/R | 39.0, overconfident | 1.56, underconfident |
| Physics only, learned Q/R | 3.00, underconfident | 1.95, consistent |
| Hybrid, trained | 4.53, consistent | 2.11, consistent |

Two lessons:
- **NIS alone can mislead.** The untuned filter's innovations look roughly fine while its state
  covariance is about 10× too small. Unmodeled dynamics can stay hidden from the innovations.
- **Training on the innovation likelihood calibrates the innovations, not necessarily the state
  errors.** Both trained filters pass NIS. The physics-only filter, which can't represent the
  drag, ends up cautious (NEES 0.75) because Q is inflated to cover it. The hybrid, whose network
  learns the drag, passes both tests.

Check NEES whenever ground truth is available, even for a few runs.

## Performance

From `julia --project=. examples/benchmark.jl` (state dim 4, T = 200 steps, 1 thread):

| Model | Forward | Zygote gradient |
|---|---|---|
| Physics only, original heap arrays | 1.64 ms | 335 ms |
| Physics only, static + physics `rrule` | 0.04 ms | 47 ms |
| Hybrid, original (Lux nested AD on `[x; u]`) | 2.98 ms | 601 ms |
| Hybrid, static + Lux nested AD for the network | 1.6 ms | 356 ms |
| Hybrid, static + hand-written MLP `rrule` | 2.1 ms | 92 ms |

The training example went from 3 min 41 s to 1 min 9 s with identical results.

**Startup latency.** A precompile workload (`src/precompile.jl`, PrecompileTools.jl) runs a tiny
hybrid, grey-box and two-sensor problem through the loss, its gradient, `run_filter` and a
training step while the package precompiles, so most of that compiled code is cached. Time from
`using DiffSensorFusion` until training is running, in a fresh session:

| Model | Before | After |
|---|---|---|
| Hybrid residual network (package functions) | 36.4 s | 10.8 s |
| Grey-box with your own physics function | 34.0 s | 11.3 s |
| Two-sensor fusion with your own functions | 46.7 s | 15.0 s |

The first gradient alone dropped from 23–33 s to 4–8 s. Code specialised on your own physics
and sensor functions still compiles on first use, which is the remaining few seconds. The cost
moves to package precompilation (about 68 s instead of 3 s), which runs once per install or update.

**Training with threads.** Batch gradients run in parallel. For the grey-box model with
batches of 8 windows, 60 iterations took 7.66 s on 1 thread and 1.80 s on 8 threads (4.3×),
with identical parameters and losses. Start Julia with `-t auto` for training.

Where the remaining time goes: the grey-box forward pass takes 0.07 ms per 200 steps, while
its Zygote gradient takes 53 ms and allocates about 161 KiB per step. That overhead comes from
Zygote recording each operation, not from the 4×4 arithmetic. A hand-written adjoint for the
filter step is the next big speed and memory win (see Roadmap).

## Releasing

1. Bump `version` in `Project.toml` and add an entry to `NEWS.md`. The version follows semantic
   versioning: while it's 0.x, increase the minor version for a breaking change.
2. Merge to `main` with CI green.
3. Comment `@JuliaRegistrator register` on that commit on GitHub. The registry's checks run
   automatically. A new package waits three days before merging; later versions merge sooner.
4. Once the registry merges it, the TagBot workflow (`.github/workflows/TagBot.yml`) creates the
   matching git tag and GitHub release.

The repository has to be public for the General registry to fetch it.

## Roadmap

- Hand-written adjoint for the EKF step (cut Zygote overhead and per-step memory)
- Single-sweep Jacobian rules for more layer types (others use the generic per-dimension rule)
- Differentiable UKF (sigma points + `cholesky` pullback, no nested AD)
- Continuous–discrete EKF with `OrdinaryDiffEq` + `SciMLSensitivity` for asynchronous sensors
- Benchmark the linear case against `DifferenceEquations.jl`; Enzyme backend

## License

MIT; see [LICENSE](LICENSE).
