# API

```@docs
DiffSensorFusion
```

## Filter

```@docs
DiffEKF
setup
noise_covariances
ekf_step
run_filter
FilterResult
```

## Models

```@docs
HybridTransition
HybridObservation
AngleResidual
angle_residual
transition_and_jacobian
observation_and_jacobian
```

## Residual networks

```@docs
build_residual_net
residual_net
AnalyticMLP
NestedADNet
net_value_and_jacobian
DiffSensorFusion.bind_net
DiffSensorFusion.bind_nets
DiffSensorFusion.BoundMLP
```

## Noise covariances

```@docs
CovarianceParam
CholeskyCovariance
DiagonalCovariance
FixedCovariance
covariance
nparams
DiffSensorFusion.dim
init_covariance_params
vec_to_spd
inv_softplus
```

## Kalman algebra and Jacobians

```@docs
covariance_predict
kalman_update
physics_value_and_jacobian
physics_jacobian
```

## Data

```@docs
Trajectory
window
subsequences
random_windows
```

## Losses and training

```@docs
FilterLoss
trajectory_loss
dataset_loss
train
optimization_problem
```

## Synthetic benchmark

```@docs
Synthetic
Synthetic.nominal_step
Synthetic.true_step
Synthetic.range_bearing
Synthetic.random_controls
Synthetic.simulate
Synthetic.position_rmse
Synthetic.velocity_rmse
```
