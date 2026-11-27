"""
    n_tril(n)

Number of free entries in the lower triangle of an `n×n` matrix, `n(n+1)/2`.
"""
n_tril(n::Integer) = div(n * (n + 1), 2)

"""
    vec_to_spd(v, n; ϵ = 1e-6)

Map an unconstrained vector `v` of length `n(n+1)/2` to a symmetric positive-definite
`n×n` matrix `L*L' + ϵI`, where `L` is lower triangular with a softplus-positive diagonal.
Built without mutation so it is Zygote-safe.

Row-major lower-triangle layout: entry `(i, j)` with `j ≤ i` is `v[i(i-1)/2 + j]`.
"""
function vec_to_spd(v::AbstractVector, n::Integer; ϵ = 1e-6)
    length(v) == n_tril(n) || throw(DimensionMismatch("expected length $(n_tril(n)), got $(length(v))"))
    T = eltype(v)
    L = [i == j ? softplus(v[div(i * (i - 1), 2) + j]) :
         i > j ? v[div(i * (i - 1), 2) + j] : zero(T)
         for i in 1:n, j in 1:n]
    return L * L' + T(ϵ) * I
end

"""
    vec_to_diag_spd(v; ϵ = 1e-6)

Diagonal SPD covariance `Diagonal(softplus.(v) .+ ϵ)` for independent noise channels.
Fewer parameters and better identifiability than [`vec_to_spd`](@ref).
"""
vec_to_diag_spd(v::AbstractVector; ϵ = 1e-6) = Matrix(Diagonal(softplus.(v) .+ eltype(v)(ϵ)))

"""
    invsoftplus(y)

Inverse of `softplus` for `y > 0`.
"""
invsoftplus(y) = y > 30 ? y : log(expm1(y))

"""
    spd_to_vec(Σ; diagonal = false)

Inverse of [`vec_to_spd`](@ref) / [`vec_to_diag_spd`](@ref) (up to `ϵ`): useful to
initialise the unconstrained parameters from a prior covariance guess.
"""
function spd_to_vec(Σ::AbstractMatrix; diagonal::Bool = false, ϵ = 1e-6)
    if diagonal
        return [invsoftplus(Σ[i, i] - ϵ) for i in axes(Σ, 1)]
    end
    n = size(Σ, 1)
    L = cholesky(Symmetric(Σ - ϵ * I)).L
    return [i == j ? invsoftplus(L[i, i]) : L[i, j] for i in 1:n for j in 1:i]
end

"""
Abstract supertype for learnable covariance parameterisations. Each subtype defines
`cov_dim`, `nparams`, `build_cov(c, v)` (unconstrained vector → SPD matrix) and
`init_cov_vec(c, Σ0)` (initial guess → unconstrained vector).
"""
abstract type AbstractCovParam end

"""
    CovarianceParam(dim; diagonal = false)

Learnable `dim×dim` covariance: full (Cholesky, `dim(dim+1)/2` parameters) or diagonal
(`dim` parameters).
"""
struct CovarianceParam <: AbstractCovParam
    dim::Int
    diagonal::Bool
end
CovarianceParam(dim::Integer; diagonal::Bool = false) = CovarianceParam(dim, diagonal)

cov_dim(c::CovarianceParam) = c.dim
nparams(c::CovarianceParam) = c.diagonal ? c.dim : n_tril(c.dim)
build_cov(c::CovarianceParam, v) = c.diagonal ? vec_to_diag_spd(v) : vec_to_spd(v, c.dim)
init_cov_vec(c::CovarianceParam, Σ0::AbstractMatrix) = spd_to_vec(Σ0; diagonal = c.diagonal)
init_cov_vec(c::CovarianceParam, σ²::Real) = init_cov_vec(c, Matrix(σ² * I, c.dim, c.dim))

"""
    ScalarCovariance(dim)

Isotropic covariance `σ²I` with a single learnable variance.
"""
struct ScalarCovariance <: AbstractCovParam
    dim::Int
end

cov_dim(c::ScalarCovariance) = c.dim
nparams(::ScalarCovariance) = 1
build_cov(c::ScalarCovariance, v; ϵ = 1e-6) = (softplus(v[1]) + ϵ) .* _eye(c.dim)
init_cov_vec(::ScalarCovariance, σ²::Real; ϵ = 1e-6) = [invsoftplus(σ² - ϵ)]
init_cov_vec(c::ScalarCovariance, Σ0::AbstractMatrix) = init_cov_vec(c, tr(Σ0) / size(Σ0, 1))

_eye(n) = Matrix{Float64}(I, n, n)
ChainRulesCore.@non_differentiable _eye(::Any)

"""
    StructuredCovariance(G; noise = CovarianceParam(size(G, 2); diagonal = true), ϵ = 1e-9)

Covariance with a known structure, `Q = G Σw Gᵀ + ϵI`. `G` (`n×k`) is fixed: it maps a
`k`-dimensional driving noise into the state. Only `Σw` (`k×k`, parameterised by `noise`) is
learned. Physically motivated structure makes Q identifiable from data where a full `n×n`
matrix is not; see [`white_acceleration_noise`](@ref). `ϵ` keeps the (rank-`k`) result
positive definite.

For `init_params`, `Q0` then refers to the initial driving-noise covariance `Σw`.
"""
struct StructuredCovariance{M <: AbstractMatrix, C <: AbstractCovParam} <: AbstractCovParam
    G::M
    noise::C
    ϵ::Float64
end

function StructuredCovariance(G::AbstractMatrix; noise::AbstractCovParam = CovarianceParam(size(G, 2); diagonal = true),
                              ϵ::Real = 1e-9)
    size(G, 2) == cov_dim(noise) ||
        throw(DimensionMismatch("G has $(size(G, 2)) columns but the noise model has dimension $(cov_dim(noise))"))
    return StructuredCovariance(Matrix{Float64}(G), noise, Float64(ϵ))
end

cov_dim(c::StructuredCovariance) = size(c.G, 1)
nparams(c::StructuredCovariance) = nparams(c.noise)
build_cov(c::StructuredCovariance, v) = c.G * build_cov(c.noise, v) * c.G' + c.ϵ * I
init_cov_vec(c::StructuredCovariance, Σ0) = init_cov_vec(c.noise, Σ0)

"""
    white_acceleration_noise(dt; dims = 2, isotropic = false)

Process noise for a state ordered `[position (dims); velocity (dims)]` driven by white
acceleration noise held constant over each step: `G = [dt²/2 · I; dt · I]`, so
`Q = G Σa Gᵀ`. Learns one acceleration variance per axis (`isotropic = false`) or one
shared variance (`isotropic = true`).
"""
function white_acceleration_noise(dt::Real; dims::Integer = 2, isotropic::Bool = false, ϵ::Real = 1e-9)
    G = vcat((dt^2 / 2) * _eye(dims), dt * _eye(dims))
    noise = isotropic ? ScalarCovariance(dims) : CovarianceParam(dims; diagonal = true)
    return StructuredCovariance(G; noise, ϵ)
end

"""
    driving_noise(c::StructuredCovariance, v)

The learned driving-noise covariance `Σw` (e.g. acceleration variances) from the
unconstrained vector `v` (typically `θ.q`).
"""
driving_noise(c::StructuredCovariance, v) = build_cov(c.noise, v)
