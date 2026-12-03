#=
Filter consistency checks (Bar-Shalom, Li & Kirubarajan, "Estimation with Applications to
Tracking and Navigation", §5.4).

A consistent filter's errors match its own covariances:
  NEES_k = eₖᵀ Pₖ⁻¹ eₖ,  eₖ = x̂ₖ - xₖ       ~ χ²(n)   (needs ground truth)
  NIS_k  = yₖᵀ Sₖ⁻¹ yₖ                      ~ χ²(m)   (sensor data only)

With N independent runs, the run-average at each step satisfies N·ε̄ₖ ~ χ²(N·dim), giving a
two-sided acceptance region. If the filter is consistent, about (1-α) of the steps fall inside.
A mean above `dim` means the filter is overconfident (its covariance is too small); below means
underconfident (too large). This is what tells you whether learned Q and R are calibrated,
which RMSE alone can't.
=#

"""
    chi2_quantile(dof, p)

`p`-quantile of the χ² distribution with `dof` degrees of freedom (exact, via the inverse
regularised incomplete gamma function).
"""
chi2_quantile(dof::Real, p::Real) = 2 * gamma_inc_inv(dof / 2, p, 1 - p)

"""
    nees(X̂, P̂, X) -> Vector

Normalised estimation error squared per step: `(x̂ - x)ᵀ P⁻¹ (x̂ - x)`.
"""
nees(X̂, P̂, X) = [dot(x̂ - x, P \ (x̂ - x)) for (x̂, P, x) in zip(X̂, P̂, X)]

"""
    nis(innovations, S) -> Vector

Normalised innovation squared per step: `yᵀ S⁻¹ y` (NaN at steps with a missing measurement).
"""
nis(Y, S) = [any(isnan, y) ? NaN : dot(y, s \ y) for (y, s) in zip(Y, S)]

"""
    consistency_test(samples, dim; α = 0.05, tol = 0.05)

Monte-Carlo consistency test on a matrix of NEES or NIS values (`T` steps × `N` runs) for a
quantity of dimension `dim`. NaN entries (e.g. NIS at a missing measurement) are ignored:
each step averages only the runs that have a value there, with χ² bounds for that count.
Returns a NamedTuple:

- `mean`: average over all finite samples; `expected = dim`; `ratio = mean / dim`
- `per_step`: the run-average at each step (NaN where no run has a value)
- `bounds`: the two-sided `1-α` acceptance region for a step where all `N` runs have values;
  `bounds_per_step` gives each step's region for its own count
- `frac_in_bounds`: fraction of steps (with any value) whose average lies inside its region
- `verdict`: `:consistent` if `frac_in_bounds ≥ 1 - α - tol`, otherwise `:overconfident`
  (`ratio > 1`, covariance too small) or `:underconfident` (`ratio < 1`, too large)
- `runs`, `steps` (steps with at least one value), `missing` (number of NaN samples)
"""
function consistency_test(samples::AbstractMatrix, dim::Integer; α = 0.05, tol = 0.05)
    T, N = size(samples)
    ok = .!isnan.(samples)
    counts = vec(sum(ok; dims = 2))
    any(>(0), counts) || throw(ArgumentError("no finite samples to test"))
    region(n) = (chi2_quantile(n * dim, α / 2) / n, chi2_quantile(n * dim, 1 - α / 2) / n)
    per_step = [c == 0 ? NaN : sum(samples[k, ok[k, :]]) / c for (k, c) in enumerate(counts)]
    bounds_per_step = [c == 0 ? (NaN, NaN) : region(c) for c in counts]
    valid = findall(>(0), counts)
    frac = count(k -> bounds_per_step[k][1] <= per_step[k] <= bounds_per_step[k][2], valid) / length(valid)
    μ = sum(samples[ok]) / count(ok)
    verdict = frac >= 1 - α - tol ? :consistent : (μ > dim ? :overconfident : :underconfident)
    return (; mean = μ, expected = dim, ratio = μ / dim, per_step, bounds = region(N), bounds_per_step,
            frac_in_bounds = frac, verdict, α, runs = N, steps = length(valid), missing = count(!, ok))
end

"""
    consistency_report(f::DEKF, θ, st, trajs; burnin = 0, α = 0.05, tol = 0.05, static = true)

Run the filter on every trajectory and test NIS (always) and NEES (when every trajectory has
ground truth `X`) with [`consistency_test`](@ref). Trajectories are truncated to the shortest
length, and the first `burnin` steps are dropped to skip the initial transient.

Returns `(; nis, nees)`; `nees` is `nothing` without ground truth. For a multi-sensor filter,
`nis` is a NamedTuple with one test per sensor (each sensor's innovations have their own
dimension and their own missing steps). For a meaningful per-step test, use many independent
runs (tens or more).
"""
function consistency_report(f::DEKF, θ, st, trajs::AbstractVector; burnin::Int = 0,
                            α = 0.05, tol = 0.05, static::Bool = true)
    T = minimum(nsteps(tr) for tr in trajs)
    burnin < T || throw(ArgumentError("burnin ($burnin) must be shorter than the trajectories ($T)"))
    steps = (burnin + 1):T
    runs = [run_filter(f, θ, st, tr; static) for tr in trajs]
    nis_test(innov, S, m) = consistency_test(reduce(hcat, [nis(innov(r), S(r))[steps] for r in runs]), m; α, tol)
    nis_res = if is_multisensor(f)
        names = sensor_names(f)
        NamedTuple{names}(map(s -> nis_test(r -> getproperty(r.innovations, s), r -> getproperty(r.S, s),
                                            meas_dim(f)[s]), names))
    else
        nis_test(r -> r.innovations, r -> r.S, meas_dim(f))
    end
    nees_res = nothing
    if all(tr -> haskey(tr, :X), trajs)
        NEES = reduce(hcat, [nees(r.X̂, r.P̂, tr.X)[steps] for (r, tr) in zip(runs, trajs)])
        nees_res = consistency_test(NEES, state_dim(f); α, tol)
    end
    return (; nis = nis_res, nees = nees_res)
end

"""
    print_consistency(io = stdout, report; label = "")

One-line-per-metric summary of a [`consistency_report`](@ref).
"""
print_consistency(report; label = "") = print_consistency(stdout, report; label)
function print_consistency(io::IO, report; label = "")
    rows = Any[("NEES", report.nees)]
    if report.nis isa NamedTuple && !haskey(report.nis, :verdict)     # one NIS test per sensor
        append!(rows, [("NIS[$s]", report.nis[s]) for s in keys(report.nis)])
    else
        push!(rows, ("NIS", report.nis))
    end
    w = maximum(length(first(r)) for r in rows)
    for (name, r) in rows
        r === nothing && continue
        @printf(io, "%s%s mean %.2f (expect %d, ratio %.2f)  %3.0f%% of steps in %.0f%% region → %s\n",
                label, rpad(name, w), r.mean, r.expected, r.ratio, 100r.frac_in_bounds, 100(1 - r.α), r.verdict)
    end
end
