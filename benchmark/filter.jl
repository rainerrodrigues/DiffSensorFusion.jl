# Cost of one loss evaluation and one gradient over a 200-step rollout, for the
# physics-only filter and both residual-network Jacobian implementations.
#   julia --project benchmark/filter.jl
# DSF_BENCH_STEPS and DSF_BENCH_SAMPLES change the rollout length and repetitions.
using DiffSensorFusion, DiffSensorFusion.Synthetic
using Random, Printf, Zygote

const T = parse(Int, get(ENV, "DSF_BENCH_STEPS", "200"))
const SAMPLES = parse(Int, get(ENV, "DSF_BENCH_SAMPLES", "10"))

# Minimum time and the allocations of that run, after a warm-up call
function measure(f)
    f()
    best_t, best_b = Inf, 0
    for _ in 1:SAMPLES
        GC.gc(false)
        stats = @timed f()
        if stats.time < best_t
            best_t, best_b = stats.time, stats.bytes
        end
    end
    return best_t, best_b
end

sensor = HybridObservation(Synthetic.range_bearing(Synthetic.BEACON), 2; residual = AngleResidual(2))
traj = Synthetic.simulate(Xoshiro(1); T)
spec = FilterLoss(mse_weight = 10.0)
net() = build_residual_net(6, 4; hidden = 32)

println("Rollout of $T steps, state n = 4, measurement m = 2, MLP 6→32→32→4 (minimum of $SAMPLES runs)")
println(rpad("model", 34), lpad("loss [ms]", 11), lpad("grad [ms]", 11), lpad("grad alloc [MiB]", 18))
for (name, f, ckpt) in [("physics only", nothing, 0),
                        ("physics + AnalyticMLP", net(), 0),
                        ("physics + AnalyticMLP, checkpoint", net(), round(Int, sqrt(T))),
                        ("physics + NestedADNet", NestedADNet(net()), 0)]
    ekf = DiffEKF(HybridTransition(Synthetic.nominal_step, 4; net = f), sensor)
    θ, st = setup(Xoshiro(2), ekf)
    L = p -> trajectory_loss(ekf, p, st, traj, spec; checkpoint = ckpt)
    tl, _ = measure(() -> L(θ))
    tg, bg = measure(() -> Zygote.gradient(L, θ))
    println(rpad(name, 34), lpad(@sprintf("%.2f", 1e3tl), 11), lpad(@sprintf("%.2f", 1e3tg), 11),
            lpad(@sprintf("%.1f", bg / 2^20), 18))
end
