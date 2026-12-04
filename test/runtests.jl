using DiffSensorFusion
# internals used by the tests (not exported)
using DiffSensorFusion: invsoftplus, n_tril, vec_to_spd, vec_to_diag_spd, spd_to_vec, build_cov, cov_dim, init_cov_vec, static_vec, static_mat, dense, value_and_jacobian, value_and_jacobian_p, transition_and_jacobian, nn_value_and_jacobian, lux_nn_value_and_jacobian, filter_state_at, random_window
using Aqua
using Test, Random, LinearAlgebra, Lux, StaticArrays, NNlib, ComponentArrays
using Zygote, ForwardDiff

@testset "DiffSensorFusion" begin
    @testset "Aqua (package quality)" begin
        # The CI minimum-versions job moves test-only deps (Aqua included) into [deps] to
        # resolve their minimums; Aqua then reports itself as stale. It can't be a real one.
        Aqua.test_all(DiffSensorFusion; stale_deps = (ignore = [:Aqua],))
    end

    @testset "covariance parameterisation" begin
        rng = Xoshiro(0)
        for n in 1:5
            v = randn(rng, n_tril(n))
            Σ = vec_to_spd(v, n)
            @test Σ ≈ Σ'
            @test isposdef(Σ)
            @test vec_to_spd(spd_to_vec(Σ), n) ≈ Σ
        end
        Σd = vec_to_diag_spd([-3.0, 0.0, 2.0])
        @test isdiag(Σd) && all(diag(Σd) .> 0)
        @test vec_to_diag_spd(spd_to_vec(Σd; diagonal = true)) ≈ Σd
        @test_throws DimensionMismatch vec_to_spd(zeros(4), 3)
        # Zygote through the covariance map
        v = randn(rng, 6)
        g = Zygote.gradient(v -> sum(abs2, vec_to_spd(v, 3)), v)[1]
        @test g ≈ ForwardDiff.gradient(v -> sum(abs2, vec_to_spd(v, 3)), v)
    end

    @testset "structured covariance parameterisations" begin
        # isotropic
        sc = ScalarCovariance(3)
        v = init_cov_vec(sc, 0.25)
        @test length(v) == DiffSensorFusion.nparams(sc) == 1
        @test build_cov(sc, v) ≈ 0.25I
        @test init_cov_vec(sc, Diagonal([0.1, 0.2, 0.3])) ≈ init_cov_vec(sc, 0.2)

        # white acceleration: Q = G Σa Gᵀ with G = [dt²/2 I; dt I]
        dtw = 0.1
        wa = white_acceleration_noise(dtw)
        @test cov_dim(wa) == 4 && DiffSensorFusion.nparams(wa) == 2
        @test wa.G ≈ [dtw^2/2 0; 0 dtw^2/2; dtw 0; 0 dtw]
        va = init_cov_vec(wa, Diagonal([0.09, 0.04]))
        @test driving_noise(wa, va) ≈ Diagonal([0.09, 0.04]) atol = 1e-12
        Qw = build_cov(wa, va)
        @test Qw ≈ wa.G * Diagonal([0.09, 0.04]) * wa.G' atol = 1e-8
        @test isposdef(Qw) && Qw ≈ Qw'
        @test DiffSensorFusion.nparams(white_acceleration_noise(dtw; isotropic = true)) == 1
        @test cov_dim(white_acceleration_noise(dtw; dims = 3)) == 6

        # custom G with a full noise model, gradients through build_cov
        G = [1.0 0; 0.5 1; 0 2]
        stc = StructuredCovariance(G; noise = CovarianceParam(2))
        vv = randn(Xoshiro(1), 3)
        @test Zygote.gradient(v -> sum(abs2, build_cov(stc, v)), vv)[1] ≈
              ForwardDiff.gradient(v -> sum(abs2, build_cov(stc, v)), vv)
        @test_throws DimensionMismatch StructuredCovariance(G; noise = ScalarCovariance(3))

        # DEKF checks dimensions
        tm = HybridTransition(double_integrator, 4, 2, dtw; nn = nothing)
        om = HybridObservation(range_bearing, 4, 2)
        @test_throws DimensionMismatch DEKF(tm, om; Q = CovarianceParam(3))
        @test_throws DimensionMismatch DEKF(tm, om; R = ScalarCovariance(3))
        @test DEKF(tm, om; Q = wa, R = ScalarCovariance(2)) isa DEKF
    end

    @testset "EKF reduces to the linear Kalman filter" begin
        dt = 0.1
        Fm = [1.0 dt; 0.0 1.0]
        Hm = [1.0 0.0]
        f = DEKF(HybridTransition((x, u, dt) -> Fm * x .+ [0.0, dt] .* u, 2, 1, dt; nn = nothing),
                 HybridObservation(x -> Hm * x, 2, 1))
        θ, st = init_params(Xoshiro(1), f; Q0 = 0.01, R0 = 0.25)
        Q, R = noise_covariances(f, θ)
        x, P, u, z = [0.5, -1.0], [1.0 0.2; 0.2 2.0], [0.3], [0.7]

        xp = Fm * x .+ [0.0, dt] .* u
        Pp = Fm * P * Fm' + Q
        S = Hm * Pp * Hm' + R
        K = Pp * Hm' / S
        @test Q ≈ 0.01I && R ≈ 0.25I

        static_args = (SVector{2}(x), SMatrix{2, 2}(P), SVector{1}(u), SVector{1}(z))
        for (args, QR) in (((x, P, u, z), (Q, R)), (static_args, (SMatrix{2, 2}(Q), SMatrix{1, 1}(R))))
            out = ekf_step(args..., f, θ, st, QR...)
            @test out.x ≈ xp + K * (z - Hm * xp)
            @test out.P ≈ (I - K * Hm) * Pp
            @test out.S ≈ S
            @test (out.x isa SVector) == (args[1] isa SVector)
            @test (out.P isa SMatrix) == (args[1] isa SVector)
        end
    end

    @testset "value_and_jacobian rrule" begin
        g(x, u, dt) = SVector(x[1] * x[2] + u[1], sin(x[2]) * dt, x[1]^3)
        for x in ([0.3, -1.2], SVector(0.3, -1.2))
            out = x isa SVector ? Val(3) : nothing
            y, J = value_and_jacobian(g, out, x, [0.5], 0.1)
            @test J ≈ [x[2] x[1]; 0 cos(x[2]) * 0.1; 3x[1]^2 0]
            @test (y isa SVector) == (x isa SVector)
            W, w = [1.0 2; 3 4; 5 6], [1.0, -1, 2]
            L(ξ) = (r = value_and_jacobian(g, out, ξ, [0.5], 0.1); sum(W .* r[2]) + dot(w, r[1]))
            @test Zygote.gradient(L, x)[1] ≈ ForwardDiff.gradient(L, Vector(x))
        end
        v = [1.0, 2.0]
        @test Zygote.gradient(v -> sum(abs2, static_vec(Val(2), v)), v)[1] ≈ 2v
        A = [1.0 2; 3 4]
        @test Zygote.gradient(A -> sum(abs2, static_mat(Val(2), Val(2), A)), A)[1] ≈ 2A
        @test Zygote.gradient(v -> sum(abs2, dense(v)), SVector(1.0, 2.0))[1] ≈ [2.0, 4.0]
    end

    # Shared small hybrid problem
    dt = 0.05
    rng = Xoshiro(7)
    model = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = residual_mlp(6, 4; hidden = 8)),
                 HybridObservation(range_bearing, 4, 2; nn = residual_mlp(4, 2; hidden = 4, depth = 1),
                                   residual = AngleResidual(2)),
                 R = CovarianceParam(2; diagonal = true))
    θ0, st = init_params(rng, model; Q0 = 1e-3, R0 = Diagonal([0.01, 4e-4]))
    tr = simulate(rng; T = 15, dt)

    @testset "nested AD gradient matches ForwardDiff" begin
        # Perturb so the zero-initialised output layers don't mask any gradient path
        θ = θ0 .+ 0.05 .* randn(Xoshiro(3), length(θ0))
        for (mse, nll) in ((0.0, 1.0), (1.0, 0.0), (1.0, 1.0)), static in (true, false)
            L(t) = filter_loss(model, t, st, tr; mse_weight = mse, nll_weight = nll, static)
            gz = Zygote.gradient(L, θ)[1]
            gf = ForwardDiff.gradient(L, θ)
            @test isapprox(gz, gf; rtol = 1e-7, atol = 1e-10)
            # The transition network must receive gradient (incl. via the Jacobian F)
            @test norm(gz.f) > 0
        end
    end

    @testset "gradient flows through the Jacobian F" begin
        # Loss that depends on the transition network *only* through F = ∂f/∂x.
        θ = θ0 .+ 0.05 .* randn(Xoshiro(4), length(θ0))
        x, u = tr.x0, tr.U[1]
        function L(t)
            _, F = transition_and_jacobian(model.transition, SVector{4}(x), SVector{2}(u), t.f, st.f)
            # subtract the (parameter-free) physics Jacobian so only the network part remains
            _, Fphys = value_and_jacobian(double_integrator, Val(4), SVector{4}(x), SVector{2}(u), dt)
            return sum(abs2, F - Fphys)
        end
        gz = Zygote.gradient(L, θ)[1]
        @test norm(gz.f) > 0
        @test isapprox(gz, ForwardDiff.gradient(L, θ); rtol = 1e-8, atol = 1e-12)
    end

    @testset "fast MLP Jacobian rrule matches the generic fallback" begin
        r = Xoshiro(11)
        for acts in ((tanh, tanh), (sigmoid, softplus), (relu, NNlib.tanh_fast), (NNlib.sigmoid_fast, identity))
            nn = Chain(Dense(6 => 7, acts[1]), Dense(7 => 5, acts[2]), Dense(5 => 4))
            @test fast_jacobian_supported(nn)
            ps, stn = Lux.setup(r, nn)
            ps = ComponentArray(f64(ps)) .+ 0.1 .* randn(r, Lux.parameterlength(nn))
            x, u, W, w = randn(r, 4), randn(r, 2), randn(r, 4, 4), randn(r, 4)
            loss(fn) = (p, x) -> (o = fn(nn, x, u, p, stn); dot(w, o[1]) + sum(W .* o[2]) + sum(abs2, o[2]))
            yf, Jf = nn_value_and_jacobian(nn, x, u, ps, stn)
            yl, Jl = lux_nn_value_and_jacobian(nn, x, u, ps, stn)
            @test yf ≈ yl && Jf ≈ Jl
            gf = Zygote.gradient(loss(nn_value_and_jacobian), ps, x)
            gl = Zygote.gradient(loss(lux_nn_value_and_jacobian), ps, x)
            @test gf[1] ≈ gl[1] && gf[2] ≈ gl[2]
            # also without a bound control (observation-model usage)
            lo(p) = (o = nn_value_and_jacobian(nn, randn(Xoshiro(1), 6), nothing, p, stn); sum(o[1]) + sum(o[2]))
            @test Zygote.gradient(lo, ps)[1] ≈ ForwardDiff.gradient(lo, ps)
        end
        @test !fast_jacobian_supported(Chain(Dense(2 => 3, gelu), Dense(3 => 2)))
        @test !fast_jacobian_supported(Chain(Dense(2 => 3, tanh; use_bias = false), Dense(3 => 2)))
        @test !fast_jacobian_supported(Dense(2 => 2))
    end

    @testset "generic fallback rrule for any Lux layer" begin
        r = Xoshiro(21)
        for nn in (Chain(Dense(6 => 5, gelu), Dense(5 => 4)),
                   Chain(Dense(6 => 5, swish; use_bias = false), Dense(5 => 4)),
                   Chain(SkipConnection(Dense(6 => 6, tanh), +), Dense(6 => 4)))
            @test !fast_jacobian_supported(nn)
            ps, stn = Lux.setup(r, nn)
            ps = ComponentArray(f64(ps)) .+ 0.1 .* randn(r, Lux.parameterlength(nn))
            x, u, W, w = randn(r, 4), randn(r, 2), randn(r, 4, 4), randn(r, 4)
            L(p, x) = (o = lux_nn_value_and_jacobian(nn, x, u, p, stn); dot(w, o[1]) + sum(W .* o[2]) + sum(abs2, o[2]))
            y, J = lux_nn_value_and_jacobian(nn, x, u, ps, stn)
            @test J ≈ ForwardDiff.jacobian(z -> first(nn(vcat(z, u), ps, stn)), x)
            gz = Zygote.gradient(L, ps, x)
            @test gz[1] ≈ ForwardDiff.gradient(p -> L(p, x), ps)
            @test gz[2] ≈ ForwardDiff.gradient(z -> L(ps, z), x)
            gs = Zygote.gradient(z -> L(ps, z), SVector{4}(x))[1]
            @test gs isa SVector{4} && gs ≈ gz[2]
            # only one of the two outputs used
            @test Zygote.gradient(p -> sum(lux_nn_value_and_jacobian(nn, x, u, p, stn)[2]), ps)[1] ≈
                  ForwardDiff.gradient(p -> sum(lux_nn_value_and_jacobian(nn, x, u, p, stn)[2]), ps)
            x6 = randn(r, 6)        # without a control, the network sees x alone
            Lh(p) = (o = lux_nn_value_and_jacobian(nn, x6, nothing, p, stn); sum(o[1]) + sum(abs2, o[2]))
            @test Zygote.gradient(Lh, ps)[1] ≈ ForwardDiff.gradient(Lh, ps)
        end
    end

    @testset "unsupported networks fall back to the generic rrule in the filter" begin
        fb = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = Chain(Dense(6 => 5, gelu), Dense(5 => 4))),
                  HybridObservation(range_bearing, 4, 2))
        θf, stf = init_params(Xoshiro(2), fb)
        θf = θf .+ 0.05 .* randn(Xoshiro(3), length(θf))
        L(t) = filter_loss(fb, t, stf, tr; mse_weight = 1.0)
        @test isapprox(Zygote.gradient(L, θf)[1], ForwardDiff.gradient(L, θf); rtol = 1e-7, atol = 1e-10)
    end

    @testset "static and dense paths agree" begin
        θ = θ0 .+ 0.05 .* randn(Xoshiro(5), length(θ0))
        @test filter_loss(model, θ, st, tr; mse_weight = 1.0, static = true) ≈
              filter_loss(model, θ, st, tr; mse_weight = 1.0, static = false)
        rs, rd = run_filter(model, θ, st, tr; static = true), run_filter(model, θ, st, tr; static = false)
        @test rs.X̂ ≈ rd.X̂ && rs.P̂ ≈ rd.P̂
        @test rs.X̂[1] isa Vector{Float64}
        # physics-only static filter is allocation-light
        phys = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing), HybridObservation(range_bearing, 4, 2))
        θp, stp = init_params(Xoshiro(0), phys)
        # the static loop allocates nothing per step: total allocations don't grow with T
        alloc(T) = (t = simulate(Xoshiro(1); T, dt); filter_loss(phys, θp, stp, t);
                    minimum(@allocated(filter_loss(phys, θp, stp, t)) for _ in 1:3))
        @test alloc(240) - alloc(15) < 100 * (240 - 15)      # < 100 bytes per extra step
    end

    @testset "angle-wrapped innovations" begin
        r = AngleResidual(2)
        z, zp = [5.0, π - 0.01], [5.2, -π + 0.01]       # true bearing error is -0.02, not 2π - 0.02
        @test r(z, zp) ≈ [-0.2, -0.02]
        @test r(SVector{2}(z), SVector{2}(zp)) ≈ [-0.2, -0.02]
        @test r(SVector{2}(z), SVector{2}(zp)) isa SVector{2}
        @test wrap_angle(3π / 2) ≈ -π / 2 && wrap_angle(-3π / 2) ≈ π / 2
        @test Zygote.gradient(zp -> sum(abs2, r(z, zp)), zp)[1] ≈ -2 .* r(z, zp)

        # A target crossing the ±π line: the wrapped filter stays sane, plain `-` blows up
        # Noisy bearings near the crossing land on the opposite side of ±π from the prediction.
        nrng = Xoshiro(1)
        # The filter starts slightly off in y, so its prediction crosses later than the truth.
        cross = (; x0 = [-3.0, 0.45, 0.0, -0.5], P0 = Matrix(0.01I, 4, 4),
                 U = fill(zeros(2), 40), Z = Vector{Float64}[], X = Vector{Float64}[])
        x = [-3.0, 0.3, 0.0, -0.5]
        for k in 1:40
            x = double_integrator(x, zeros(2), dt)
            z = Vector(range_bearing(x)) .+ [0.05, 0.02] .* randn(nrng, 2)
            push!(cross.X, Vector(x))
            push!(cross.Z, [z[1], wrap_angle(z[2])])     # sensors report bearings in (-π, π]
        end
        @test any(z[2] < 0 for z in cross.Z) && any(z[2] > 0 for z in cross.Z)
        mk(res) = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing),
                       HybridObservation(range_bearing, 4, 2; residual = res))
        wrapped, plain = mk(AngleResidual(2)), mk(-)
        θw, stw = init_params(Xoshiro(0), wrapped; Q0 = 1e-4, R0 = Diagonal([0.0025, 4e-4]))
        θn, stn = init_params(Xoshiro(0), plain; Q0 = 1e-4, R0 = Diagonal([0.0025, 4e-4]))
        @test state_rmse(run_filter(wrapped, θw, stw, cross).X̂, cross.X) < 0.1
        @test filter_loss(wrapped, θw, stw, cross) < 0
        @test filter_loss(plain, θn, stn, cross) > 100
        @test state_rmse(run_filter(plain, θn, stn, cross).X̂, cross.X) > 1
    end

    @testset "windows warm-start and missing truth" begin
        long = simulate(Xoshiro(9); T = 40, dt)
        θ = θ0 .+ 0.05 .* randn(Xoshiro(6), length(θ0))
        for ws in (:filter, :truth), seed in 1:5
            w = random_window(long, 10, Xoshiro(seed), model, θ, st; warmstart = ws)
            @test length(w.Z) == length(w.U) == length(w.X) == 10
            s = findfirst(k -> long.Z[k] == w.Z[1], eachindex(long.Z))
            if s == 1
                @test w.x0 == long.x0 && w.P0 == long.P0
            elseif ws === :filter
                x, P = filter_state_at(model, θ, st, long, s - 1)
                @test w.x0 ≈ x && w.P0 ≈ P
                # continuing from the warm start reproduces the full-trajectory filter
                @test run_filter(model, θ, st, w).X̂ ≈ run_filter(model, θ, st, long).X̂[s:(s + 9)]
            else
                @test w.x0 == long.X[s - 1]
            end
        end
        nolabel = (; long.x0, long.P0, long.U, long.Z)
        @test haskey(random_window(nolabel, 10, Xoshiro(1), model, θ, st), :x0)
        @test_throws ArgumentError begin
            # find a seed whose window doesn't start at 1, then ask for truth without labels
            for sd in 1:50
                random_window(nolabel, 10, Xoshiro(sd), model, θ, st; warmstart = :truth)
            end
        end
        @test filter_state_at(model, θ, st, long, 0) == (long.x0, long.P0)
        @test_throws ArgumentError filter_loss(model, θ0, st, nolabel; mse_weight = 1.0)
        @test isfinite(filter_loss(model, θ0, st, nolabel))
    end

    @testset "NEES/NIS consistency checks" begin
        # χ² quantiles against standard tables
        @test chi2_quantile(2, 0.975) ≈ 7.3778 atol = 1e-4
        @test chi2_quantile(2, 0.025) ≈ 0.05064 atol = 1e-5
        @test chi2_quantile(4, 0.975) ≈ 11.1433 atol = 1e-4
        @test chi2_quantile(100, 0.025) ≈ 74.2219 atol = 1e-4
        @test chi2_quantile(100, 0.975) ≈ 129.5612 atol = 1e-4
        @test nees([[1.0, 2.0]], [Matrix(4.0I, 2, 2)], [[0.0, 0.0]]) ≈ [1.25]
        @test nis([[3.0]], [fill(9.0, 1, 1)]) ≈ [1.0]

        # Linear-Gaussian system: the KF with the true Q, R is consistent by construction
        ldt, Qt, Rt, P0 = 0.1, Diagonal([1e-3, 1e-3, 1e-2, 1e-2]), Diagonal([0.05, 0.05]), Matrix(0.1I, 4, 4)
        pos(x) = x[SA[1, 2]]
        lrng = Xoshiro(3)
        trajs = map(1:50) do _
            xt = [1.0, 2.0, 0.5, -0.5]
            x̂0 = xt .+ sqrt(0.1) .* randn(lrng, 4)
            X, U, Z = Vector{Float64}[], Vector{Float64}[], Vector{Float64}[]
            for k in 1:100
                u = randn(lrng, 2)
                xt = Vector(double_integrator(xt, u, ldt)) .+ sqrt.(diag(Qt)) .* randn(lrng, 4)
                push!(X, xt); push!(U, u); push!(Z, xt[1:2] .+ sqrt.(diag(Rt)) .* randn(lrng, 2))
            end
            (; x0 = x̂0, P0, U, Z, X)
        end
        lin = DEKF(HybridTransition(double_integrator, 4, 2, ldt; nn = nothing), HybridObservation(pos, 4, 2);
                   Q = CovarianceParam(4; diagonal = true), R = CovarianceParam(2; diagonal = true))
        verdicts(rs) = begin
            θl, stl = init_params(Xoshiro(0), lin; Q0 = Matrix(Qt), R0 = Matrix(rs * Rt))
            rep = consistency_report(lin, θl, stl, trajs)
            (rep.nees.verdict, rep.nis.verdict, rep.nees.ratio, rep.nis.ratio)
        end
        ve, vi, re, ri = verdicts(1.0)
        @test ve == :consistent && vi == :consistent
        @test 0.9 < re < 1.1 && 0.9 < ri < 1.1
        @test verdicts(0.1)[1:2] == (:overconfident, :overconfident)
        @test verdicts(10.0)[1:2] == (:underconfident, :underconfident)

        # Without ground truth only NIS is reported; burnin drops steps
        θl, stl = init_params(Xoshiro(0), lin; Q0 = Matrix(Qt), R0 = Matrix(Rt))
        rep = consistency_report(lin, θl, stl, [(; tr.x0, tr.P0, tr.U, tr.Z) for tr in trajs[1:5]]; burnin = 10)
        @test rep.nees === nothing && rep.nis.steps == 90 && rep.nis.runs == 5
        @test_throws ArgumentError consistency_report(lin, θl, stl, trajs[1:2]; burnin = 100)
        io = IOBuffer(); print_consistency(io, consistency_report(lin, θl, stl, trajs[1:3]))
        @test occursin("NEES", String(take!(io)))
    end

    @testset "learnable physical parameters" begin
        drag_model(x, u, dt, p) = drag_dynamics(x, u, dt; c = p.c)
        biased_rb(x, p) = range_bearing(x) .+ SVector(p.b, 0.0)

        # rrule of value_and_jacobian_p against ForwardDiff
        g(x, u, dt, p) = SVector(p.a * x[1]^2 + u[1], sin(p.k * x[2]) * dt)
        x, p = SVector(0.4, -0.7), (a = 1.3, k = 0.8)
        W, w = [1.0 -2; 0.5 3], [0.7, -1.1]
        L(ξ, a, k) = (r = value_and_jacobian_p(g, Val(2), ξ, (a = a, k = k), [0.2], 0.1); sum(W .* r[2]) + dot(w, r[1]))
        gz = Zygote.gradient(L, x, p.a, p.k)
        gf = ForwardDiff.gradient(v -> L(SVector(v[1], v[2]), v[3], v[4]), [x..., p.a, p.k])
        @test [gz[1]..., gz[2], gz[3]] ≈ gf

        # full-filter gradient, physics params in both models, static and dense
        pm = DEKF(HybridTransition(drag_model, 4, 2, dt; nn = residual_mlp(6, 4; hidden = 8),
                                   params = (c = 0.1,), positive = (:c,)),
                  HybridObservation(biased_rb, 4, 2; params = (b = 0.0,), residual = AngleResidual(2));
                  R = CovarianceParam(2; diagonal = true))
        θp, stp = init_params(Xoshiro(0), pm; Q0 = 1e-3, R0 = Diagonal([0.01, 4e-4]))
        @test physical_params(pm, θp).transition.c ≈ 0.1
        @test physical_params(pm, θp).observation.b == 0.0
        @test θp.f.phys.c ≈ invsoftplus(0.1)
        @test Lux.parameterlength(pm.transition) == Lux.parameterlength(pm.transition.nn) + 1
        θp = θp .+ 0.05 .* randn(Xoshiro(2), length(θp))
        for static in (true, false)
            Lp(t) = filter_loss(pm, t, stp, tr; mse_weight = 1.0, static)
            gz = Zygote.gradient(Lp, θp)[1]
            @test isapprox(gz, ForwardDiff.gradient(Lp, θp); rtol = 1e-7, atol = 1e-10)
            @test gz.f.phys.c != 0 && gz.h.phys.b != 0
        end
        # plain Lux call path uses the parameters too
        @test pm.transition(vcat(tr.x0, tr.U[1]), θp.f, stp.f)[1] ≈
              drag_model(tr.x0, tr.U[1], dt, physical_params(pm, θp).transition) .+
              pm.transition.nn(vcat(tr.x0, tr.U[1]), θp.f.nn, stp.f.nn)[1]

        # self-supervised identification of the drag coefficient (true c = 0.3)
        idm = DEKF(HybridTransition(drag_model, 4, 2, dt; nn = nothing, params = (c = 0.05,), positive = (:c,)),
                   HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)); R = CovarianceParam(2; diagonal = true))
        θi, sti = init_params(Xoshiro(0), idm; Q0 = 1e-3, R0 = Diagonal([0.01, 4e-4]))
        data = [(; t.x0, t.P0, t.U, t.Z) for t in (simulate(Xoshiro(s); T = 120, dt) for s in 1:6)]
        θi, _ = train(idm, θi, sti, data; maxiters = 200, lr = 3e-3, window = 50, rng = Xoshiro(1), verbose = false)
        @test 0.2 < physical_params(idm, θi).transition.c < 0.4

        # argument validation
        @test_throws ArgumentError HybridTransition(drag_model, 4, 2, dt; nn = nothing, positive = (:c,))
        @test_throws ArgumentError HybridTransition(drag_model, 4, 2, dt; nn = nothing, params = (c = 0.0,), positive = (:c,))
        @test_throws ArgumentError HybridTransition(drag_model, 4, 2, dt; nn = nothing, params = (c = 0.1,), positive = (:d,))
        @test physical_params(model, θ0) == (transition = nothing, observation = nothing)
    end

    @testset "structured Q in the filter and mini-batch training" begin
        sm = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = residual_mlp(6, 4; hidden = 8)),
                  HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2));
                  Q = white_acceleration_noise(dt), R = ScalarCovariance(2))
        θs, sts = init_params(Xoshiro(0), sm; Q0 = Diagonal([0.09, 0.09]), R0 = 0.01)
        @test length(θs.q) == 2 && length(θs.r) == 1
        θs = θs .+ 0.05 .* randn(Xoshiro(2), length(θs))
        for static in (true, false)
            Ls(t) = filter_loss(sm, t, sts, tr; mse_weight = 1.0, static)
            @test isapprox(Zygote.gradient(Ls, θs)[1], ForwardDiff.gradient(Ls, θs); rtol = 1e-7, atol = 1e-10)
        end
        trajs = [simulate(Xoshiro(s); T = 40, dt) for s in 1:4]
        θb, lb = train(sm, θs, sts, trajs; maxiters = 15, lr = 1e-3, window = 20, batchsize = 3,
                       rng = Xoshiro(0), verbose = false)
        @test length(lb) >= 15 && all(isfinite, lb) && θb != θs
        @test_throws ArgumentError train(sm, θs, sts, trajs; maxiters = 1, batchsize = 0, verbose = false)
    end

    @testset "trajectory validation" begin
        good = simulate(Xoshiro(1); T = 20, dt)
        @test validate_trajectory(model, good) === nothing
        msg(t) = try
            filter_loss(model, θ0, st, t); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("Z has 20 steps but U has 10", msg((; good.x0, good.P0, U = good.U[1:10], good.Z)))
        @test occursin("X has 20 steps but U has 10", msg(merge(good, (; U = good.U[1:10]))))
        @test occursin("X has 5 steps but U has 20", msg(merge(good, (; X = good.X[1:5]))))
        @test occursin("x0 has length 3", msg(merge(good, (; x0 = good.x0[1:3]))))
        @test occursin("P0 is (3, 3)", msg(merge(good, (; P0 = Matrix(1.0I, 3, 3)))))
        @test occursin("Z[7] has length 3", msg(merge(good, (; Z = [k == 7 ? [1.0, 2, 3] : z for (k, z) in enumerate(good.Z)]))))
        @test occursin("U[4] has length 1", msg(merge(good, (; U = [k == 4 ? [1.0] : u for (k, u) in enumerate(good.U)]))))
        @test occursin("U[4] contains NaN", msg(merge(good, (; U = [k == 4 ? [NaN, 0] : u for (k, u) in enumerate(good.U)]))))
        @test occursin("X[2] contains NaN", msg(merge(good, (; X = [k == 2 ? fill(NaN, 4) : x for (k, x) in enumerate(good.X)]))))
        @test occursin("Z[3] contains Inf", msg(merge(good, (; Z = [k == 3 ? [Inf, 0] : z for (k, z) in enumerate(good.Z)]))))
        @test occursin("missing field `P0`", msg((; good.x0, good.U, good.Z)))
        @test occursin("no steps", msg(merge(good, (; U = Vector{Float64}[], Z = Vector{Float64}[], X = Vector{Float64}[]))))
        @test_throws DimensionMismatch run_filter(model, θ0, st, merge(good, (; U = good.U[1:10])))
        @test_throws ArgumentError train(model, θ0, st, [(; good.x0, good.P0, good.U, good.Z)]; mse_weight = 1.0, maxiters = 1, verbose = false)
        @test_throws ArgumentError train(model, θ0, st, []; maxiters = 1, verbose = false)
    end

    @testset "missing measurements" begin
        @test is_missing_measurement(nothing) && is_missing_measurement([1.0, NaN]) && !is_missing_measurement([1.0, 2.0])
        @test simulate(Xoshiro(1); T = 30, dt).Z == simulate(Xoshiro(1); T = 30, dt, dropout = 0.0).Z
        md = simulate(Xoshiro(4); T = 30, dt, dropout = 0.3)
        nmiss = count(isnothing, md.Z)
        @test 0 < nmiss < 30
        nanform = merge(md, (; Z = [z === nothing ? [NaN, NaN] : z for z in md.Z]))
        θm = θ0 .+ 0.05 .* randn(Xoshiro(8), length(θ0))
        @test filter_loss(model, θm, st, md; mse_weight = 1.0) ≈ filter_loss(model, θm, st, nanform; mse_weight = 1.0)
        for static in (true, false)
            Lm(t) = filter_loss(model, t, st, md; mse_weight = 1.0, static)
            @test isfinite(Lm(θm))
            @test isapprox(Zygote.gradient(Lm, θm)[1], ForwardDiff.gradient(Lm, θm); rtol = 1e-7, atol = 1e-10)
        end
        # a missing step is exactly a predict-only step
        Q, R = noise_covariances(model, θm)
        k = findfirst(isnothing, md.Z)
        out = ekf_step(md.x0, md.P0, md.U[k], nothing, model, θm, st, Q, R)
        xp, Pp = predict_step(md.x0, md.P0, md.U[k], model, θm, st, Q)
        @test out.x == xp && out.P == Pp && out.y === nothing && out.S === nothing
        r = run_filter(model, θm, st, md)
        @test count(y -> all(isnan, y), r.innovations) == nmiss
        @test all(x -> all(isfinite, x), r.X̂)
        # consistency checks skip missing NIS samples
        rep = consistency_report(model, θm, st, [simulate(Xoshiro(s); T = 30, dt, dropout = 0.3) for s in 1:6])
        @test rep.nis.missing > 0 && rep.nees.missing == 0 && isfinite(rep.nis.mean)
        @test length(rep.nis.bounds_per_step) == 30
        ct = consistency_test([1.0 NaN; 2.0 3.0; NaN NaN], 1)
        @test ct.steps == 2 && ct.missing == 3 && ct.per_step[1] == 1.0 && ct.per_step[2] == 2.5 && isnan(ct.per_step[3])
        @test ct.mean ≈ 2.0
        @test_throws ArgumentError consistency_test(fill(NaN, 2, 2), 1)
    end

    @testset "threaded batches and non-finite guard" begin
        trajs = [simulate(Xoshiro(s); T = 40, dt) for s in 1:4]
        θt = θ0 .+ 0.02 .* randn(Xoshiro(5), length(θ0))
        args = (; maxiters = 6, lr = 1e-3, window = 20, batchsize = 4, mse_weight = 1.0, verbose = false)
        θa, la = train(model, θt, st, trajs; args..., threaded = true, rng = Xoshiro(3))
        θb, lb = train(model, θt, st, trajs; args..., threaded = false, rng = Xoshiro(3))
        @test θa == θb && la == lb      # identical regardless of threading

        # physics that returns NaN for a sentinel control value: those steps are skipped
        sentinel(x, u, dt) = u[1] == 1234.0 ? fill(NaN, 4) : double_integrator(x, u, dt)
        nf = DEKF(HybridTransition(sentinel, 4, 2, dt; nn = nothing), HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2)))
        θn, stn = init_params(Xoshiro(0), nf)
        poisoned = merge(trajs[1], (; U = fill([1234.0, 0.0], 40)))
        θs, ls = @test_logs (:warn, r"Skipped \d+ of \d+ steps") match_mode = :any train(
            nf, θn, stn, [trajs[2], poisoned]; maxiters = 20, max_nonfinite = 100, rng = Xoshiro(1), verbose = false)
        @test all(isfinite, θs) && any(!isfinite, ls) && any(isfinite, ls)
        @test_throws ErrorException train(nf, θn, stn, [poisoned]; maxiters = 20, max_nonfinite = 3, verbose = false)
        err = try
            train(nf, θn, stn, [poisoned]; maxiters = 20, max_nonfinite = 3, verbose = false); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("3 consecutive steps", err)
    end

    @testset "multi-sensor fusion" begin
        pos(x) = x[SA[1, 2]]
        biased_pos(x, p) = x[SA[1, 2]] .+ SVector(p.bx, p.by)
        tm = HybridTransition(double_integrator, 4, 2, dt; nn = residual_mlp(6, 4; hidden = 8))
        beacon = HybridObservation(range_bearing, 4, 2; residual = AngleResidual(2))
        gps = HybridObservation(biased_pos, 4, 2; params = (bx = 0.0, by = 0.0))

        # construction and parameter layout
        mf = DEKF(tm, (beacon = beacon, gps = gps); Q = white_acceleration_noise(dt),
                  R = (gps = ScalarCovariance(2), beacon = CovarianceParam(2; diagonal = true)))  # any order
        @test is_multisensor(mf) && !is_multisensor(model)
        @test sensor_names(mf) == (:beacon, :gps) && keys(mf.R) == (:beacon, :gps)
        @test meas_dim(mf) == (beacon = 2, gps = 2) && sensor_names(model) === nothing
        θm, stm = init_params(Xoshiro(0), mf; Q0 = 0.1, R0 = (beacon = Diagonal([0.01, 4e-4]), gps = 0.09))
        @test keys(θm.h) == (:beacon, :gps) && keys(θm.r) == (:beacon, :gps)
        @test noise_covariances(mf, θm)[2].gps ≈ 0.09I && noise_covariances(mf, θm)[2].beacon ≈ Diagonal([0.01, 4e-4])
        @test physical_params(mf, θm).observation == (beacon = nothing, gps = (bx = 0.0, by = 0.0))
        @test init_params(Xoshiro(0), mf; R0 = 0.5)[1].r.gps ≈ init_cov_vec(ScalarCovariance(2), 0.5)
        @test_throws ArgumentError DEKF(tm, (beacon = beacon, gps = gps); R = (beacon = CovarianceParam(2),))
        @test_throws DimensionMismatch DEKF(tm, (beacon = beacon, gps = gps); R = (beacon = CovarianceParam(3), gps = CovarianceParam(2)))
        @test_throws ArgumentError DEKF(tm, NamedTuple())
        @test_throws ArgumentError DEKF(tm, (a = beacon, b = 1))

        # gradients through sequential updates with sensors at different rates
        mtr = simulate_multisensor(Xoshiro(1); T = 30, dt, beacon_every = 5, gps_every = 2)
        @test count(!isnothing, mtr.Z.beacon) == 6 && count(!isnothing, mtr.Z.gps) == 15
        θp = θm .+ 0.03 .* randn(Xoshiro(2), length(θm))
        for static in (true, false)
            Lm(t) = filter_loss(mf, t, stm, mtr; mse_weight = 1.0, static)
            gz = Zygote.gradient(Lm, θp)[1]
            @test isapprox(gz, ForwardDiff.gradient(Lm, θp); rtol = 1e-7, atol = 1e-10)
            @test gz.h.gps.phys.bx != 0 && all(!iszero, gz.r.beacon)
        end
        @test filter_loss(mf, θp, stm, merge(mtr, (; Z = (gps = mtr.Z.gps, beacon = mtr.Z.beacon)))) ==
              filter_loss(mf, θp, stm, mtr)          # sensor order in the data doesn't matter

        # run_filter / consistency / windows report per sensor
        r = run_filter(mf, θp, stm, mtr)
        @test keys(r.innovations) == (:beacon, :gps) && count(y -> all(isnan, y), r.innovations.beacon) == 24
        rep = consistency_report(mf, θp, stm, [simulate_multisensor(Xoshiro(s); T = 30, dt) for s in 1:4])
        @test keys(rep.nis) == (:beacon, :gps) && rep.nees !== nothing
        io = IOBuffer(); print_consistency(io, rep); out = String(take!(io))
        @test occursin("NIS[beacon]", out) && occursin("NIS[gps]", out)
        w = random_window(mtr, 10, Xoshiro(4), mf, θp, stm)
        @test map(length, w.Z) == (beacon = 10, gps = 10) && length(w.U) == 10

        # validation names the sensor
        msg(t) = try
            filter_loss(mf, θm, stm, t); ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("Z has sensors (:beacon,)", msg(merge(mtr, (; Z = (; beacon = mtr.Z.beacon)))))
        @test occursin("Z.gps has 5 steps", msg(merge(mtr, (; Z = (beacon = mtr.Z.beacon, gps = mtr.Z.gps[1:5])))))
        @test occursin("Z.gps[2] has length 3", msg(merge(mtr, (; Z = (beacon = mtr.Z.beacon,
                       gps = [k == 2 ? [1.0, 2, 3] : z for (k, z) in enumerate(mtr.Z.gps)])))))
        @test occursin("must be a NamedTuple", msg(merge(mtr, (; Z = mtr.Z.beacon))))
        @test occursin("single sensor", try filter_loss(model, θ0, st, mtr); "" catch e; sprint(showerror, e) end)

        # one sensor in a NamedTuple behaves exactly like the single-sensor API
        single = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing), beacon)
        wrapped = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing), (b = beacon,))
        θs1, sts1 = init_params(Xoshiro(0), single; Q0 = 1e-3, R0 = Diagonal([0.01, 4e-4]))
        θw = ComponentArray(; f = θs1.f, h = (b = θs1.h,), q = θs1.q, r = (b = θs1.r,))
        trs = simulate(Xoshiro(3); T = 25, dt)
        @test filter_loss(wrapped, θw, (; f = sts1.f, h = (b = sts1.h,)), merge(trs, (; Z = (b = trs.Z,)))) ≈
              filter_loss(single, θs1, sts1, trs)

        # linear sensors: sequential updates == one joint update with the stacked sensor
        lin2 = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing),
                    (a = HybridObservation(pos, 4, 2), b = HybridObservation(pos, 4, 2));
                    Q = white_acceleration_noise(dt), R = (a = CovarianceParam(2), b = CovarianceParam(2)))
        stacked = DEKF(HybridTransition(double_integrator, 4, 2, dt; nn = nothing),
                       HybridObservation(x -> vcat(pos(x), pos(x)), 4, 4);
                       Q = white_acceleration_noise(dt), R = CovarianceParam(4))
        Ra, Rb = [0.04 0.01; 0.01 0.09], [0.25 -0.05; -0.05 0.16]
        θ2, st2 = init_params(Xoshiro(0), lin2; Q0 = Diagonal([0.09, 0.09]), R0 = (a = Ra, b = Rb))
        θj, stj = init_params(Xoshiro(0), stacked; Q0 = Diagonal([0.09, 0.09]),
                              R0 = [Ra zeros(2, 2); zeros(2, 2) Rb])
        base = simulate(Xoshiro(6); T = 30, dt)
        za = [x[1:2] .+ 0.2 .* randn(Xoshiro(k), 2) for (k, x) in enumerate(base.X)]
        zb = [x[1:2] .+ 0.4 .* randn(Xoshiro(100 + k), 2) for (k, x) in enumerate(base.X)]
        t2 = (; base.x0, base.P0, base.U, Z = (a = za, b = zb), base.X)
        tj = (; base.x0, base.P0, base.U, Z = [vcat(a, b) for (a, b) in zip(za, zb)], base.X)
        r2, rj = run_filter(lin2, θ2, st2, t2), run_filter(stacked, θj, stj, tj)
        @test r2.X̂ ≈ rj.X̂ && r2.P̂ ≈ rj.P̂
        @test filter_loss(lin2, θ2, st2, t2) ≈ filter_loss(stacked, θj, stj, tj)   # NLL factorises
    end

    @testset "cov_lr_scale speeds up only the covariance parameters" begin
        trajs = [simulate(Xoshiro(s); T = 30, dt) for s in 1:2]
        moved(k) = begin
            θ, _ = train(model, θ0, st, trajs; maxiters = 20, lr = 1e-3, cov_lr_scale = k,
                         rng = Xoshiro(0), verbose = false)
            (maximum(abs, θ.r .- θ0.r), maximum(abs, θ.f .- θ0.f))
        end
        (r1, f1), (r10, f10) = moved(1.0), moved(10.0)
        @test r1 <= 20 * 1e-3 * 1.05          # Adam: at most ~lr per step
        @test r10 > 4 * r1                    # covariance block moves much faster
        @test f10 < 3 * f1 + 1e-12            # network step size is unchanged in scale
    end

    @testset "training decreases the loss" begin
        trajs = [simulate(Xoshiro(s); T = 30, dt) for s in 1:3]
        L(t) = sum(filter_loss(model, t, st, x; mse_weight = 1.0) for x in trajs)
        θ, losses = train(model, θ0, st, trajs; maxiters = 40, lr = 3e-3, mse_weight = 1.0,
                          rng = Xoshiro(0), verbose = false)
        @test length(losses) >= 40
        @test L(θ) < L(θ0)
    end
end
