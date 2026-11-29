# Performance and memory

## Nested AD done correctly

Training differentiates through Jacobians: the outer reverse pass needs the gradient
of ``F(x; \theta)`` with respect to ``\theta``. Zygote's built-in adjoint for
`ForwardDiff.jacobian(f, x)` returns no gradient for `f`. So the common pattern
`ForwardDiff.jacobian(x -> f(x, θ), x)` **silently drops** the dependence of ``F``
on the network weights. In a test, that pattern gave a gradient error of 2.8.

DiffSensorFusion avoids this in two ways:

* Physics goes through [`physics_value_and_jacobian`](@ref). Its rrule returns
  ``J^\top \bar y + \nabla_x \langle \bar J, J(x) \rangle``, with the curvature term
  computed by forward-over-forward AD. Zygote never traces the physics code.
* Networks use an analytic Jacobian ([`AnalyticMLP`](@ref)), or Lux's nested-AD-safe
  `ForwardDiff.jacobian(::StatefulLuxLayer, x)` ([`NestedADNet`](@ref)).

The test suite checks end-to-end gradients for all parameter groups against finite
differences.

## Where the speed comes from

| Technique | Effect |
| --- | --- |
| Hand-written adjoints for [`covariance_predict`](@ref) and [`kalman_update`](@ref) | Zygote records one pullback per step, not about 25 small matrix operations |
| One Cholesky factorisation of ``S`` per step | Shared by the gain, the solve and ``\log\det S`` |
| Analytic MLP Jacobian ``J \leftarrow \operatorname{diag}(\sigma'(Wa+b))\,W J`` | About 9x faster and 8x less memory than generic nested AD |
| Network weights bound once per loss evaluation | Avoids a full-size `ComponentArray` cotangent at every step |
| Measurement data marked non-differentiable | Avoids a length-``T`` cotangent per step, which made cost quadratic in ``T`` |
| `PrecompileTools` workload | Shorter time to the first gradient |

`benchmark/filter.jl` measures a 200-step rollout (state ``n = 4``, measurement
``m = 2``, MLP 6→32→32→4) on CPU:

| Model | Loss [ms] | Gradient [ms] | Gradient allocations [MiB] |
| --- | --- | --- | --- |
| physics only | 0.8 | 10 | 7 |
| physics + `AnalyticMLP` | 1.4 | 30 | 30 |
| physics + `NestedADNet` | 2.3 | 268 | 247 |

Version 0.1 needed 325 ms and 262 MiB for the same hybrid gradient.

## Gradient checkpointing

Reverse-mode AD keeps every step of the rollout until the backward pass. So peak memory
grows linearly with the trajectory length ``T``. With
`trajectory_loss(...; checkpoint = c)` (or `train(...; checkpoint = c)`), only the filter
state at every ``c``-th step is stored, and each segment is recomputed during the
backward pass. Peak memory scales with ``T/c + c`` instead of ``T``, at the cost of
roughly one extra forward pass. ``c \approx \sqrt{T}`` is a good default. Gradients are
identical to the uncheckpointed ones (to round-off).

## Other memory savings

* [`run_filter`](@ref) stores typed vectors. Pass `store_covariances = false` to skip
  the ``n \times n`` covariance history.
* Windows from [`random_windows`](@ref) are views. Only the sampled windows are built.
* Optimization.jl is an optional extension and is loaded only when you use it.
