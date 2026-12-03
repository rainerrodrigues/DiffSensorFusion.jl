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
include("models.jl")
include("mlp_jacobian.jl")
include("trajectory.jl")
include("ekf.jl")
include("train.jl")
include("consistency.jl")
include("synthetic.jl")

export invsoftplus, n_tril, vec_to_spd, vec_to_diag_spd, spd_to_vec
export AbstractCovParam, CovarianceParam, ScalarCovariance, StructuredCovariance
export white_acceleration_noise, driving_noise, build_cov, cov_dim, init_cov_vec
export residual_mlp, HybridTransition, HybridObservation, AngleResidual, wrap_angle, DEKF, init_params, noise_covariances, physical_params
export state_dim, meas_dim, is_multisensor, sensor_names
export static_vec, static_mat, dense, value_and_jacobian, value_and_jacobian_p, BoundControl
export transition_and_jacobian, observation_and_jacobian
export fast_jacobian_supported, mlp_value_and_jacobian, nn_value_and_jacobian, lux_nn_value_and_jacobian
export is_missing_measurement, validate_trajectory, predict_step, update_step, nsteps, sensor_data
export ekf_step, innovation_nll, filter_loss, run_filter, state_rmse
export filter_state_at, random_window, train
export chi2_quantile, nees, nis, consistency_test, consistency_report, print_consistency
export double_integrator, drag_dynamics, range_bearing, simulate, simulate_multisensor

end
