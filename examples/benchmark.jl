#=
Forward / gradient timings of the dEKF loss, static vs heap arrays.

    julia --project=. -t auto examples/benchmark.jl

Lux's nested-AD rule for network Jacobians spawns one task per output row,
so the hybrid gradient benefits from running Julia with several threads.
=#
using DiffSensorFusion, Random, LinearAlgebra, Zygote, Lux, ForwardDiff
rng = Xoshiro(1); dt = 0.05
println("threads = ", Threads.nthreads(), ", T = 200 steps, state dim 4")
for nnspec in (nothing, :mlp)
  f = DEKF(HybridTransition(double_integrator,4,2,dt; nn = nnspec===nothing ? nothing : residual_mlp(6,4)), HybridObservation(range_bearing,4,2; residual=AngleResidual(2)); R=CovarianceParam(2; diagonal=true))
  θ, st = init_params(rng, f; Q0=1e-3, R0=Diagonal([0.01,4e-4])); θ = θ .+ 0.02 .* randn(rng, length(θ))
  tr = simulate(rng; T=200)
  gf = ForwardDiff.gradient(t->filter_loss(f,t,st,tr; mse_weight=1.0, static=false), θ)
  for static in (false, true)
    L(t) = filter_loss(f,t,st,tr; mse_weight=1.0, static)
    g = Zygote.gradient(L, θ)[1]
    tf = minimum(@elapsed(L(θ)) for _ in 1:5); a = @allocated L(θ)
    tg = minimum(@elapsed(Zygote.gradient(L, θ)) for _ in 1:3)
    println(nnspec===nothing ? "physics" : "hybrid ", " static=$(rpad(static,5)): Δgrad=$(round(maximum(abs, g-gf),sigdigits=2)) forward $(round(tf*1e3,digits=2)) ms ($(a÷1024) KiB), gradient $(round(tg*1e3,digits=1)) ms")
  end
end
