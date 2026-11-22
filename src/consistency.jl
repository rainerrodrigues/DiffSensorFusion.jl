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

Normalised innovation squared per step: `yᵀ S⁻¹ y`.
"""
nis(Y, S) = [dot(y, s \ y) for (y, s) in zip(Y, S)]

"""
    consistency_test(samples, dim; α = 0.05, tol = 0.05)

Monte-Carlo consistency test on a matrix of NEES or NIS values (`T` steps × `N` runs) for a
quantity of dimension `dim`. Returns a NamedTuple:

- `mean`: average over all steps and runs; `expected = dim`; `ratio = mean / dim`
- `per_step`: the run-average at each step; `bounds`: its two-sided `1-α` acceptance region
- `frac_in_bounds`: fraction of steps whose run-average lies inside `bounds`
- `verdict`: `:consistent` if `frac_in_bounds ≥ 1 - α - tol`, otherwise `:overconfident`
  (`ratio > 1`, covariance too small) or `:underconfident` (`ratio < 1`, too large)
"""
function consistency_test(samples::AbstractMatrix, dim::Integer; α = 0.05, tol = 0.05)
    T, N = size(samples)
    per_step = vec(sum(samples; dims = 2)) ./ N
    bounds = (chi2_quantile(N * dim, α / 2) / N, chi2_quantile(N * dim, 1 - α / 2) / N)
    frac = count(e -> bounds[1] <= e <= bounds[2], per_step) / T
    μ = sum(samples) / length(samples)
    verdict = frac >= 1 - α - tol ? :consistent : (μ > dim ? :overconfident : :underconfident)
    return (; mean = μ, expected = dim, ratio = μ / dim, per_step, bounds,
            frac_in_bounds = frac, verdict, α, runs = N, steps = T)
end

"""
    consistency_report(f::DEKF, θ, st, trajs; burnin = 0, α = 0.05, tol = 0.05, static = true)

Run the filter on every trajectory and test NIS (always) and NEES (when every trajectory has
ground truth `X`) with [`consistency_test`](@ref). Trajectories are truncated to the shortest
length, and the first `burnin` steps are dropped to skip the initial transient.

Returns `(; nis, nees)`; `nees` is `nothing` without ground truth.
For a meaningful per-step test, use many independent runs (tens or more).
"""
function consistency_report(f::DEKF, θ, st, trajs::AbstractVector; burnin::Int = 0,
                            α = 0.05, tol = 0.05, static::Bool = true)
    T = minimum(length(tr.Z) for tr in trajs)
    burnin < T || throw(ArgumentError("burnin ($burnin) must be shorter than the trajectories ($T)"))
    steps = (burnin + 1):T
    runs = [run_filter(f, θ, st, tr; static) for tr in trajs]
    NIS = reduce(hcat, [nis(r.innovations, r.S)[steps] for r in runs])
    nis_res = consistency_test(NIS, meas_dim(f); α, tol)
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
    for (name, r) in (("NEES", report.nees), ("NIS", report.nis))
        r === nothing && continue
        @printf(io, "%s%-4s mean %.2f (expect %d, ratio %.2f)  %3.0f%% of steps in %.0f%% region → %s\n",
                label, name, r.mean, r.expected, r.ratio, 100r.frac_in_bounds, 100(1 - r.α), r.verdict)
    end
end
