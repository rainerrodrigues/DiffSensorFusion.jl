using DiffSensorFusion
using DiffSensorFusion.Synthetic
using Test, Random, LinearAlgebra
using Aqua
using Zygote, ForwardDiff, ComponentArrays, Lux
using Lux: NNlib
using Optimization, OptimizationOptimisers

"Central finite-difference gradient of `f` at `θ`, on the indices `idx`."
function fd_grad(f, θ, idx = eachindex(θ); h = 1e-6)
    return map(idx) do i
        e = zero(θ); e[i] = h
        (f(θ + e) - f(θ - e)) / 2h
    end
end

const SENSOR = HybridObservation(Synthetic.range_bearing(Synthetic.BEACON), 2; residual = AngleResidual(2))

@testset "DiffSensorFusion" begin

@testset "covariance parameterisations" begin
    rng = Xoshiro(0)
    for n in (1, 2, 4)
        c = CholeskyCovariance(n)
        v = randn(rng, nparams(c))
        Σ = covariance(c, v)
        @test size(Σ) == (n, n)
        @test Σ ≈ Σ'
        @test isposdef(Symmetric(Σ))
        @test vec_to_spd(v, n) ≈ Σ

        s = rand(rng, n) .+ 0.1
        @test diag(covariance(c, init_covariance_params(c, s))) ≈ s .^ 2 .+ c.ϵ

        W = randn(rng, n, n)
        f = p -> sum(W .* covariance(c, p))
        @test Zygote.gradient(f, v)[1] ≈ fd_grad(f, v) rtol = 1e-5
    end

    d = DiagonalCovariance(3)
    s = [0.1, 1.0, 3.0]
    @test diag(covariance(d, init_covariance_params(d, s))) ≈ s .^ 2 .+ d.ϵ
    @test inv_softplus(25.0) == 25.0

    F = FixedCovariance(Matrix(2.0I, 2, 2))
    @test nparams(F) == 0
    @test covariance(F, Float64[]) == Matrix(2.0I, 2, 2)

    # input validation
    @test_throws DimensionMismatch covariance(CholeskyCovariance(3), zeros(5))
    @test_throws DimensionMismatch init_covariance_params(d, [1.0, 2.0])
    @test_throws ArgumentError CholeskyCovariance(0)
    @test_throws ArgumentError FixedCovariance([1.0 0; 0 -1])
    @test_throws DomainError inv_softplus(-1.0)
end

@testset "physics Jacobian rules (second order)" begin
    rng = Xoshiro(1)
    f = x -> [sin(x[1]) * x[2], x[1]^2 + exp(x[2]) * x[3], x[3]^3]
    x = randn(rng, 3)
    W, w = randn(rng, 3, 3), randn(rng, 3)
    @test physics_jacobian(f, x) ≈ ForwardDiff.jacobian(f, x)
    L1 = ξ -> sum(W .* physics_jacobian(f, ξ))
    @test Zygote.gradient(L1, x)[1] ≈ fd_grad(L1, x) rtol = 1e-6
    L2 = ξ -> ((y, J) = physics_value_and_jacobian(f, ξ); dot(w, y) + sum(W .* J))
    @test Zygote.gradient(L2, x)[1] ≈ fd_grad(L2, x) rtol = 1e-6
    L3 = ξ -> dot(w, first(physics_value_and_jacobian(f, ξ)))   # Jacobian unused
    @test Zygote.gradient(L3, x)[1] ≈ fd_grad(L3, x) rtol = 1e-6
end

@testset "Kalman algebra rrules" begin
    rng = Xoshiro(2)
    n, m = 4, 2
    A0, F0, H0 = randn(rng, n, n), randn(rng, n, n), randn(rng, m, n)
    wx, WP, Wq = randn(rng, n), randn(rng, n, n), randn(rng, n, n)
    # All inputs packed in one vector; P and R stay symmetric positive definite.
    sizes = (n, n * n, m, m * n, m, n * n)
    function unpack(p)
        o = cumsum((0, sizes...))
        seg(i) = p[(o[i] + 1):o[i + 1]]
        xp = seg(1)
        B = reshape(seg(2), n, n)
        Pp = B * B' + I
        y, H = seg(3), reshape(seg(4), m, n)
        R = Diagonal(exp.(seg(5)))
        Q = (C = reshape(seg(6), n, n); C * C' + I)
        return xp, Pp, y, H, R, Q
    end
    p0 = vcat(randn(rng, n), vec(A0), randn(rng, m), vec(H0), randn(rng, m), randn(rng, n * n))

    function L(p)
        xp, Pp, y, H, R, Q = unpack(p)
        Ppred = covariance_predict(F0, Pp, Q)
        x, P, nll = kalman_update(xp, Ppred, y, H, R)
        return dot(wx, x) + sum(WP .* P) + 0.7 * nll
    end
    @test Zygote.gradient(L, p0)[1] ≈ fd_grad(L, p0) rtol = 1e-5

    # Only some outputs used (zero cotangents)
    Lx = p -> ((xp, Pp, y, H, R, _) = unpack(p); dot(wx, kalman_update(xp, Pp, y, H, R)[1]))
    @test Zygote.gradient(Lx, p0)[1] ≈ fd_grad(Lx, p0) rtol = 1e-5
    Ln = p -> ((xp, Pp, y, H, R, _) = unpack(p); kalman_update(xp, Pp, y, H, R)[3])
    @test Zygote.gradient(Ln, p0)[1] ≈ fd_grad(Ln, p0) rtol = 1e-5

    # Joseph form agrees with the textbook update
    xp, Pp, y, H, R, _ = unpack(p0)
    x, P, nll = kalman_update(xp, Pp, y, H, R)
    S = H * Pp * H' + R; K = Pp * H' / S
    @test x ≈ xp + K * y
    @test P ≈ (I - K * H) * Pp
    @test nll ≈ 0.5 * (logdet(S) + y' * (S \ y) + m * log(2π))
end

@testset "analytic MLP Jacobian" begin
    rng = Xoshiro(3)
    for act in (tanh, NNlib.sigmoid, NNlib.softplus, NNlib.swish, identity)
        net = Chain(Dense(5 => 7, act), Dense(7 => 6, act), Dense(6 => 3))
        @test residual_net(net) isa AnalyticMLP
        ps, st = Lux.setup(rng, net)
        ps = ComponentArray{Float64}(ps)
        x = randn(rng, 5)
        r, J = net_value_and_jacobian(residual_net(net), x, ps, st)
        sm = StatefulLuxLayer{true}(net, ps, st)
        @test r ≈ sm(x) rtol = 1e-5           # Lux may use fast approximations of σ
        @test J ≈ ForwardDiff.jacobian(sm, x) rtol = 1e-5

        # gradients w.r.t. weights and input match the nested-AD implementation
        W = randn(rng, 3, 5)
        Lf(net) = p -> ((r, J) = net_value_and_jacobian(net, x, p, st); sum(W .* J) + sum(abs2, r))
        ga = Zygote.gradient(Lf(AnalyticMLP(net)), ps)[1]
        gn = Zygote.gradient(Lf(NestedADNet(net)), ps)[1]
        @test ga ≈ gn rtol = 1e-4
    end
    # unsupported layers fall back to nested AD
    @test residual_net(Chain(Dense(2 => 3, NNlib.gelu), Dense(3 => 2))) isa NestedADNet
    @test residual_net(Chain(Dense(2 => 3), LayerNorm((3,)))) isa NestedADNet
    @test residual_net(nothing) === nothing
    @test_throws ArgumentError AnalyticMLP(Chain(Dense(2 => 3, NNlib.gelu)))
    @test_throws ArgumentError build_residual_net(2, 2; depth = 0)
end

@testset "linear-Gaussian case reduces to the classical Kalman filter" begin
    rng = Xoshiro(4)
    dt = 0.1
    A = [1 0 dt 0; 0 1 0 dt; 0 0 1 0; 0 0 0 1.0]
    B = [dt^2/2 0; 0 dt^2/2; dt 0; 0 dt]
    C = [1.0 0 0 0; 0 1 0 0]
    ekf = DiffEKF(HybridTransition((x, u, dt) -> A * x + B * u, 4), HybridObservation(x -> C * x, 2))
    θ, st = setup(rng, ekf; q_std = 0.05, r_std = 0.3)
    Q, R = noise_covariances(ekf, θ)

    T = 30
    U = [randn(rng, 2) for _ in 1:T]
    Z = Union{Nothing, Vector{Float64}}[k % 5 == 0 ? nothing : randn(rng, 2) for k in 1:T]
    traj = Trajectory(zeros(4), Matrix(1.0I, 4, 4), U, Z; dt)
    res = run_filter(ekf, θ, st, traj)
    @test length(res) == T

    x, P = zeros(4), Matrix(1.0I, 4, 4)
    nll = 0.0
    for k in 1:T
        x = A * x + B * U[k]; P = A * P * A' + Q
        if Z[k] !== nothing
            S = C * P * C' + R; K = P * C' / S; y = Z[k] - C * x
            x = x + K * y; P = (I - K * C) * P
            step_nll = 0.5 * (logdet(S) + y' * (S \ y) + 2log(2π))
            nll += step_nll
            @test res.nll[k] ≈ step_nll
            @test res.y[k] ≈ y
            @test res.S[k] ≈ S
        else
            @test res.y[k] === nothing && res.nll[k] == 0
        end
        @test res.x[k] ≈ x
        @test res.P[k] ≈ P
    end
    @test trajectory_loss(ekf, θ, st, traj) ≈ nll / T
    @test isempty(run_filter(ekf, θ, st, traj; store_covariances = false).P)
end

@testset "end-to-end gradients match finite differences" begin
    rng = Xoshiro(5)
    for fnet in (build_residual_net(6, 4; hidden = 8, init_scale = 0.3),
                 NestedADNet(build_residual_net(6, 4; hidden = 8, init_scale = 0.3)))
        tr = HybridTransition(Synthetic.nominal_step, 4; net = fnet,
                              input_scale = [0.5, 0.5, 1, 1, 1, 1])
        ob = HybridObservation(Synthetic.range_bearing(Synthetic.BEACON), 2;
                               net = build_residual_net(4, 2; hidden = 6, depth = 1, init_scale = 0.3),
                               residual = AngleResidual(2))
        ekf = DiffEKF(tr, ob; Q = CholeskyCovariance(4), R = CholeskyCovariance(2))
        θ, st = setup(rng, ekf)
        traj = Synthetic.simulate(rng; T = 25, meas_every = 2)   # includes missing measurements
        @test any(isnothing, traj.Z)
        spec = FilterLoss(mse_weight = 5.0, burn_in = 2, state_weights = [1, 1, 0.5, 0.5])

        L = p -> trajectory_loss(ekf, p, st, traj, spec)
        g = Zygote.gradient(L, θ)[1]
        @test all(isfinite, g)
        nf, nh = length(θ.f), length(θ.h)
        idx = vcat(rand(rng, 1:nf, 12), nf .+ rand(rng, 1:nh, 8), (nf + nh + 1):length(θ))
        @test g[idx] ≈ fd_grad(L, θ, idx) rtol = 1e-4
        @test norm(g.f) > 0 && norm(g.h) > 0 && norm(g.q) > 0 && norm(g.r) > 0

        # gradient checkpointing gives the same value and gradient
        Lc = p -> trajectory_loss(ekf, p, st, traj, spec; checkpoint = 4)
        @test Lc(θ) ≈ L(θ)
        @test Zygote.gradient(Lc, θ)[1] ≈ g rtol = 1e-10

        # the public single-step API agrees with the loss's internal path
        x1, P1, nll1 = ekf_step(ekf, traj.x0, traj.P0, traj.U[1], traj.Z[1], traj.dt, θ, st)
        r = run_filter(ekf, θ, st, traj)
        @test x1 ≈ r.x[1] && P1 ≈ r.P[1]
    end
end

@testset "trajectories and windows" begin
    rng = Xoshiro(6)
    traj = Synthetic.simulate(rng; T = 50)
    ws = subsequences(traj, 10)
    @test length(ws) == 5
    @test ws[1].x0 == traj.x0
    @test ws[2].x0 == traj.X[10]
    @test ws[3].Z == traj.Z[21:30]
    @test ws[3].U isa SubArray                       # windows don't copy
    @test length(subsequences(traj, 10; stride = 20)) == 3

    short = Synthetic.simulate(rng; T = 5)
    rw = random_windows(rng, [traj, short], 20, 50)
    @test length(rw) == 50 && all(w -> length(w) == 20, rw)
    @test_throws ArgumentError random_windows(rng, [short], 20, 1)

    no_truth = Trajectory(traj.x0, traj.P0, traj.U, traj.Z; dt = traj.dt)
    @test_throws ArgumentError subsequences(no_truth, 10)
    warm = run_filter(DiffEKF(HybridTransition(Synthetic.nominal_step, 4), SENSOR),
                      setup(rng, DiffEKF(HybridTransition(Synthetic.nominal_step, 4), SENSOR))..., no_truth)
    @test subsequences(no_truth, 10; warmstart = warm)[2].x0 == warm.x[10]

    # validation
    @test_throws DimensionMismatch Trajectory(zeros(4), zeros(3, 3), traj.U, traj.Z)
    @test_throws DimensionMismatch Trajectory(zeros(4), traj.P0, traj.U[1:3], traj.Z)
    @test_throws ArgumentError Trajectory(zeros(4), traj.P0, traj.U, traj.Z; dt = 0)
    @test_throws ArgumentError window(traj, 45, 10)
    @test occursin("50 steps", sprint(show, traj))
end

@testset "model validation" begin
    tr = HybridTransition(Synthetic.nominal_step, 4)
    @test_throws DimensionMismatch DiffEKF(tr, SENSOR; Q = CholeskyCovariance(3))
    @test_throws DimensionMismatch DiffEKF(tr, SENSOR; R = DiagonalCovariance(3))
    @test_throws ArgumentError HybridTransition(Synthetic.nominal_step, 0)
    @test_throws ArgumentError FilterLoss(nll_weight = 0, mse_weight = 0)
    @test_throws ArgumentError FilterLoss(burn_in = -1)
    @test AngleResidual(2)([0.0, π - 0.1], [0.0, -π + 0.1]) ≈ [0.0, -0.2]
    @test occursin("AnalyticMLP", sprint(show, DiffEKF(HybridTransition(Synthetic.nominal_step, 4;
                                                         net = build_residual_net(6, 4)), SENSOR)))
end

@testset "training" begin
    rng = Xoshiro(7)
    ekf = DiffEKF(HybridTransition(Synthetic.nominal_step, 4; net = build_residual_net(6, 4; hidden = 16)), SENSOR)
    θ0, st = setup(rng, ekf; q_std = 0.3, r_std = 0.5)
    data = [Synthetic.simulate(rng; T = 60) for _ in 1:3]
    spec = FilterLoss(mse_weight = 10.0)
    l0 = dataset_loss(ekf, θ0, st, data, spec)
    θ0_copy = copy(θ0)

    θ, hist = train(ekf, θ0, st, data; loss = spec, iters = 40, window = 20, batchsize = 4,
                    optimizer = OptimiserChain(ClipNorm(10.0), Adam(1e-2)), rng, log_every = 0)
    @test length(hist) == 40
    @test dataset_loss(ekf, θ, st, data, spec) < l0
    @test θ0 == θ0_copy                                  # train doesn't mutate its input
    θc, _ = train(ekf, θ0, st, data; loss = spec, iters = 3, checkpoint = 15, log_every = 0)
    @test all(isfinite, θc)

    # early stopping through the callback
    _, h = train(ekf, θ0, st, data; loss = spec, iters = 50, log_every = 0, callback = (i, θ, l) -> i == 3)
    @test length(h) == 3

    # a diverging step is skipped, not applied; repeated failures stop training
    bad = [Trajectory(t.x0, t.P0, t.U, [fill(NaN, 2) for _ in t.Z], t.X, t.dt) for t in data]
    θb, hb = @test_logs (:warn,) match_mode = :any train(ekf, θ0, st, bad; iters = 2, log_every = 0)
    @test θb == θ0 && all(isnan, hb)
    @test_throws ErrorException train(ekf, θ0, st, bad; iters = 20, log_every = 0, max_failures = 3)

    # Optimization.jl extension
    prob = optimization_problem(ekf, θ0, st, data; loss = spec)
    sol = solve(prob, OptimiserChain(ClipNorm(10.0), Adam(1e-2)); maxiters = 15)
    @test dataset_loss(ekf, sol.u, st, data, spec) < l0
end

@testset "Aqua quality checks" begin
    Aqua.test_all(DiffSensorFusion)
end

end
