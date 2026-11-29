# Positive-definite covariance parameterisations.
#
# Optimising raw Q/R matrices with gradient descent eventually breaks symmetry or
# positive definiteness, which makes the Cholesky factorisation in the update fail.
# Instead every covariance is produced from an unconstrained vector `v`.

"""
    inv_softplus(y)

Inverse of `softplus(x) = log(1 + exp(x))`, for `y > 0`.
"""
function inv_softplus(y::Real)
    y > 0 || throw(DomainError(y, "inv_softplus needs a positive argument"))
    return y > 20 ? float(y) : log(expm1(y))
end

"""
    CovarianceParam

Supertype of covariance parameterisations: maps from an unconstrained parameter
vector to a symmetric positive definite matrix. To add one, implement
[`covariance`](@ref), [`nparams`](@ref), `DiffSensorFusion.dim` and
[`init_covariance_params`](@ref).
"""
abstract type CovarianceParam end

"""
    covariance(c::CovarianceParam, v) -> Σ

The covariance matrix given by the unconstrained parameters `v`. Differentiable with
respect to `v`.
"""
function covariance end

"""
    nparams(c::CovarianceParam)

Number of unconstrained parameters.
"""
function nparams end

"""
    dim(c::CovarianceParam)

Side length of the covariance matrix.
"""
function dim end

"""
    CholeskyCovariance(n; ϵ = 1e-6)

Full covariance `Σ = L Lᵀ + ϵI` from `n(n+1)/2` unconstrained parameters. `L` is lower
triangular; its diagonal goes through `softplus` so it is strictly positive. The
parameter vector stores the lower triangle row by row: `v[i(i-1)/2 + j]` is `L[i, j]`
for `i ≥ j`.

The matrix is built by gather + mask (no comprehensions, no mutation), so it is
Zygote-friendly and cheap.
"""
struct CholeskyCovariance <: CovarianceParam
    n::Int
    ϵ::Float64
    offdiag_idx::Matrix{Int}   # index into [v; 0]; strictly-lower entries point into v
    diag_idx::Vector{Int}
end

function CholeskyCovariance(n::Integer; ϵ::Real = 1e-6)
    n >= 1 || throw(ArgumentError("covariance dimension must be ≥ 1, got $n"))
    ϵ >= 0 || throw(ArgumentError("ϵ must be non-negative, got $ϵ"))
    np = n * (n + 1) ÷ 2
    off = fill(np + 1, n, n)              # np + 1 -> the appended zero
    for i in 1:n, j in 1:(i - 1)
        off[i, j] = i * (i - 1) ÷ 2 + j
    end
    diag_idx = [i * (i - 1) ÷ 2 + i for i in 1:n]
    return CholeskyCovariance(n, ϵ, off, diag_idx)
end

dim(c::CholeskyCovariance) = c.n
nparams(c::CholeskyCovariance) = c.n * (c.n + 1) ÷ 2

function covariance(c::CholeskyCovariance, v::AbstractVector)
    _check_length(c, v)
    T = eltype(v)
    vp = vcat(collect(v), zero(T))
    L = vp[c.offdiag_idx] + Diagonal(softplus.(v[c.diag_idx]))
    return L * L' + T(c.ϵ) * I
end

"""
    DiagonalCovariance(n; ϵ = 1e-6)

Diagonal covariance `Σ = Diagonal(softplus.(v).^2 .+ ϵ)` from `n` parameters. Use this
for sensors with independent noise channels: fewer parameters and better
identifiability than a full Cholesky factor. `softplus(vᵢ)` is the standard deviation
of channel `i`.
"""
struct DiagonalCovariance <: CovarianceParam
    n::Int
    ϵ::Float64
    function DiagonalCovariance(n::Integer, ϵ::Real)
        n >= 1 || throw(ArgumentError("covariance dimension must be ≥ 1, got $n"))
        ϵ >= 0 || throw(ArgumentError("ϵ must be non-negative, got $ϵ"))
        return new(n, ϵ)
    end
end
DiagonalCovariance(n::Integer; ϵ::Real = 1e-6) = DiagonalCovariance(n, ϵ)

dim(c::DiagonalCovariance) = c.n
nparams(c::DiagonalCovariance) = c.n

function covariance(c::DiagonalCovariance, v::AbstractVector)
    _check_length(c, v)
    return Diagonal(softplus.(collect(v)) .^ 2 .+ eltype(v)(c.ϵ))
end

"""
    FixedCovariance(Σ)

A known covariance that is not learned (zero parameters). `Σ` must be symmetric
positive definite.
"""
struct FixedCovariance{M <: AbstractMatrix} <: CovarianceParam
    Σ::M
    function FixedCovariance(Σ::M) where {M <: AbstractMatrix}
        isposdef(Symmetric(Matrix(Σ))) ||
            throw(ArgumentError("FixedCovariance needs a symmetric positive definite matrix"))
        return new{M}(Σ)
    end
end
dim(c::FixedCovariance) = size(c.Σ, 1)
nparams(::FixedCovariance) = 0
covariance(c::FixedCovariance, ::AbstractVector) = c.Σ

function _check_length(c::CovarianceParam, v)
    length(v) == nparams(c) ||
        throw(DimensionMismatch("$(nameof(typeof(c))) of size $(dim(c)) needs $(nparams(c)) parameters, got $(length(v))"))
    return nothing
end
ChainRulesCore.@non_differentiable _check_length(::Any, ::Any)

_std_vector(c, std::Real) = fill(float(std), dim(c))
function _std_vector(c, std::AbstractVector)
    length(std) == dim(c) ||
        throw(DimensionMismatch("expected $(dim(c)) standard deviations, got $(length(std))"))
    return float.(std)
end

"""
    init_covariance_params(c::CovarianceParam, std)

Unconstrained parameter vector that produces (approximately) `Σ = Diagonal(std.^2)`.
`std` can be a scalar or a vector of per-channel standard deviations.
"""
function init_covariance_params(c::CholeskyCovariance, std)
    v = zeros(nparams(c))
    v[c.diag_idx] .= inv_softplus.(_std_vector(c, std))
    return v
end

init_covariance_params(c::DiagonalCovariance, std) = inv_softplus.(_std_vector(c, std))
init_covariance_params(::FixedCovariance, std) = Float64[]

"""
    vec_to_spd(v, n; ϵ = 1e-6)

Map an unconstrained vector of length `n(n+1)/2` to an `n×n` symmetric positive
definite matrix (convenience wrapper around [`CholeskyCovariance`](@ref)).
"""
vec_to_spd(v::AbstractVector, n::Integer; ϵ::Real = 1e-6) = covariance(CholeskyCovariance(n; ϵ), v)
