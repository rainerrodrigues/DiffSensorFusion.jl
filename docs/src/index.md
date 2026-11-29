# DiffSensorFusion.jl

A differentiable Extended Kalman Filter (dEKF) for hybrid physics + neural sensor
fusion. Known kinematics and sensor models are augmented with `Lux.jl` residual
networks. The noise covariances ``Q`` and ``R`` are learned through positive-definite
parameterisations, and the whole predict–update recursion is trained end to end with
Zygote.

```math
\begin{aligned}
x_k &= f_\text{physics}(x_{k-1}, u_k) + \mathrm{NN}_\theta(x_{k-1}, u_k) \\
z_k &= h_\text{physics}(x_k) + \mathrm{NN}_\phi(x_k) \\
Q &= L_q L_q^\top + \epsilon I, \qquad R = \operatorname{diag}(\operatorname{softplus}(r)^2 + \epsilon)
\end{aligned}
```

The per-step Jacobians ``F = \partial f/\partial x`` and ``H = \partial h/\partial x``
come from ForwardDiff for the physics, and from an analytic layer-by-layer Jacobian for
MLPs. Both give correct gradients with respect to the network weights in the outer
reverse pass.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/rainerrodrigues/DiffSensorFusion.jl")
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

result = run_filter(ekf, θ, st, data[1])   # result.x, result.P, result.y, result.S, result.nll
```

See the [Guide](@ref) for the model, data and training options, and
[Performance and memory](@ref) for how the gradients are computed.
