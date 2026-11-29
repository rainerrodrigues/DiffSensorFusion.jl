"""
    DiffSensorFusion

Differentiable Extended Kalman Filter (dEKF) for hybrid physics + neural sensor fusion.

Known kinematics/sensor models are augmented with learnable `Lux.jl` residual
networks, and the noise covariances `Q`, `R` are learned through positive-definite
parameterisations. The whole predict–update recursion is differentiable with
`Zygote.jl` (outer reverse mode). The per-step Jacobians `F`, `H` come from
`ForwardDiff.jl` for the physics and an analytic layer-by-layer Jacobian for MLPs,
both with correct gradients with respect to the network weights (see
`jacobians.jl` and `networks.jl`). The Kalman algebra has hand-written adjoints
(`kalman.jl`).
"""
module DiffSensorFusion

using LinearAlgebra
using Random
using ChainRulesCore
using ComponentArrays
using ForwardDiff
using Lux
using NNlib: NNlib, softplus
using Optimisers
using Optimisers: OptimiserChain, ClipNorm, ClipGrad, Adam
using PrecompileTools: @compile_workload, @setup_workload
using Zygote

include("covariance.jl")
include("jacobians.jl")
include("networks.jl")
include("models.jl")
include("kalman.jl")
include("ekf.jl")
include("data.jl")
include("loss.jl")
include("training.jl")
include("synthetic.jl")
include("precompile.jl")

# Covariance parameterisations
export CovarianceParam, CholeskyCovariance, DiagonalCovariance, FixedCovariance
export covariance, nparams, init_covariance_params, vec_to_spd, inv_softplus

# Jacobians and networks
export physics_jacobian, physics_value_and_jacobian
export build_residual_net, residual_net, AnalyticMLP, NestedADNet, net_value_and_jacobian

# Models
export HybridTransition, HybridObservation, AngleResidual, angle_residual
export transition_and_jacobian, observation_and_jacobian

# Filter
export DiffEKF, setup, noise_covariances, ekf_step, covariance_predict, kalman_update
export run_filter, FilterResult

# Data
export Trajectory, window, subsequences, random_windows

# Losses & training
export FilterLoss, trajectory_loss, dataset_loss, train, optimization_problem
export OptimiserChain, ClipNorm, ClipGrad, Adam

# Synthetic benchmark
export Synthetic

end # module
