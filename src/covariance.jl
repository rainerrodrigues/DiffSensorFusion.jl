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
    CovarianceParam(dim; diagonal = false)

Describes how a learnable covariance of size `dim×dim` is parameterised.
"""
struct CovarianceParam
    dim::Int
    diagonal::Bool
end
CovarianceParam(dim::Integer; diagonal::Bool = false) = CovarianceParam(dim, diagonal)

nparams(c::CovarianceParam) = c.diagonal ? c.dim : n_tril(c.dim)
build_cov(c::CovarianceParam, v) = c.diagonal ? vec_to_diag_spd(v) : vec_to_spd(v, c.dim)
init_cov_vec(c::CovarianceParam, Σ0::AbstractMatrix) = spd_to_vec(Σ0; diagonal = c.diagonal)
init_cov_vec(c::CovarianceParam, σ²::Real) = init_cov_vec(c, Matrix(σ² * I, c.dim, c.dim))
