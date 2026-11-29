# Guide

## Process and sensor models

[`HybridTransition`](@ref) and [`HybridObservation`](@ref) take a nominal physics
function and an optional Lux network that learns the residual.

* `physics(x, u, dt)` (process) and `physics(x)` (sensor) must be parameter-free and
  accept ForwardDiff dual numbers. Constants they close over, such as a beacon
  position, are treated as data.
* `net` is any Lux model. A `Chain` of `Dense` layers with `identity`, `tanh`,
  `sigmoid`, `relu`, `softplus` or `swish` activations gets the fast
  [`AnalyticMLP`](@ref) Jacobian. Any other model uses [`NestedADNet`](@ref).
* `input_scale` normalises the network input, for example to bring positions and
  velocities to similar ranges.
* For bearing or heading channels, use `residual = AngleResidual(idx)` so innovations
  are wrapped to ``(-\pi, \pi]``.

[`build_residual_net`](@ref) creates an MLP whose output starts near zero, so the
physics dominates early in training.

## Noise covariances

| Type | Parameters | Use |
| --- | --- | --- |
| [`CholeskyCovariance`](@ref) | ``n(n+1)/2`` | Correlated noise (typically ``Q``) |
| [`DiagonalCovariance`](@ref) | ``n`` | Independent channels (typically ``R``) |
| [`FixedCovariance`](@ref) | 0 | Known, not learned |

`setup(rng, ekf; q_std, r_std)` initialises them to diagonal matrices with the given
standard deviations.

## Data

A [`Trajectory`](@ref) holds the prior `x0, P0`, the controls `U`, the measurements `Z`
and optionally the ground truth `X`. A measurement can be `nothing`; the filter then
only predicts. This handles sensors that are slower than the process model.

[`window`](@ref), [`subsequences`](@ref) and [`random_windows`](@ref) cut trajectories
into shorter pieces for truncated backpropagation. Windows are views, so they don't
copy the data. A window that starts mid-trajectory is initialised from ground truth,
or from a previous [`run_filter`](@ref) result passed as `warmstart`.

## Losses

[`FilterLoss`](@ref) combines:

* the **innovation negative log-likelihood**, which needs only measurements and
  calibrates ``Q`` and ``R`` (self-supervised); and
* the **state MSE** against ground truth (supervised), optionally weighted per state
  component.

Use `burn_in` to skip the first steps, while the filter converges from its prior.

## Training

[`train`](@ref) runs Optimisers.jl with Zygote. By default it uses
`OptimiserChain(ClipNorm(10.0), Adam(1e-3))`: an unrolled filter behaves like a deep
RNN, so clipping the global gradient norm prevents exploding updates.

* `window = L, batchsize = B` trains on `B` random `L`-step windows per iteration.
  Start with this on long trajectories, then fine-tune on full trajectories.
* `checkpoint = c` enables gradient checkpointing (see
  [Performance and memory](@ref)).
* An iteration with a non-finite loss or gradient, or an innovation covariance that is
  not positive definite, is skipped with a warning. After `max_failures` consecutive
  failures, training stops with an error.

To use an Optimization.jl solver instead, load Optimization to enable
[`optimization_problem`](@ref):

```julia
using Optimization, OptimizationOptimisers
prob = optimization_problem(ekf, θ0, st, data; loss = spec)
sol  = solve(prob, OptimiserChain(ClipNorm(10.0), Adam(1e-3)); maxiters = 300)
```
