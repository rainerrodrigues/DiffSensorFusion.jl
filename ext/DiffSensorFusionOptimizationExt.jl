module DiffSensorFusionOptimizationExt

using DiffSensorFusion: DiffSensorFusion, DiffEKF, FilterLoss, dataset_loss
using Optimization: OptimizationFunction, OptimizationProblem, AutoZygote

function DiffSensorFusion.optimization_problem(ekf::DiffEKF, θ0, st, data;
                                               loss::FilterLoss = FilterLoss(),
                                               checkpoint::Integer = 0,
                                               adtype = AutoZygote())
    isempty(data) && throw(ArgumentError("the dataset is empty"))
    f = (θ, p) -> dataset_loss(ekf, θ, st, p, loss; checkpoint)
    return OptimizationProblem(OptimizationFunction(f, adtype), θ0, data)
end

end
