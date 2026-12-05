"""
    DiffSensorFusion

Differentiable Extended Kalman Filter (dEKF) for hybrid physics + neural sensor fusion.
Known kinematics are augmented with learnable Lux residual networks, and the noise
covariances Q and R are learned through a Cholesky parameterisation. Training is
end-to-end through the whole filter with Zygote (outer, reverse mode) and ForwardDiff
(inner Jacobians), with hand-written rules for differentiating through the Jacobians.
"""
module DiffSensorFusion

using LinearAlgebra
using Random
using Statistics
using Lux
using ComponentArrays
using ForwardDiff
using Zygote
using NNlib
using NNlib: softplus
using StaticArrays
using Printf
using SpecialFunctions: gamma_inc_inv
using ChainRulesCore
using ChainRulesCore: NoTangent, AbstractZero, ProjectTo, unthunk
using Optimization
using OptimizationOptimisers
using Optimisers: OptimiserChain, ClipNorm, Adam

include("covariance.jl")
include("jacobians.jl")
include("transition.jl")
include("observation.jl")
include("physical_params.jl")
include("model_jacobians.jl")
include("dekf.jl")
include("mlp_jacobian.jl")
include("trajectory.jl")
include("ekf.jl")
include("train.jl")
include("consistency.jl")
include("synthetic.jl")
include("precompile.jl")

# Public API. Internals (covariance parameterisation helpers, static-array conversions, the
# Jacobian rrules, training internals) are not exported but stay reachable as
# `DiffSensorFusion.name`, e.g. `DiffSensorFusion.value_and_jacobian_p`.

# models and noise
export DEKF, HybridTransition, HybridObservation, residual_mlp, AngleResidual, wrap_angle
export CovarianceParam, ScalarCovariance, StructuredCovariance, white_acceleration_noise, driving_noise
export init_params, noise_covariances, physical_params
export state_dim, meas_dim, is_multisensor, sensor_names, fast_jacobian_supported
# filtering and training
export ekf_step, predict_step, update_step, filter_loss, run_filter, state_rmse
export validate_trajectory, is_missing_measurement, train
# consistency checks
export consistency_report, print_consistency, consistency_test, nees, nis, chi2_quantile
# synthetic benchmark
export simulate, simulate_multisensor, double_integrator, drag_dynamics, range_bearing

end
