# Kalman filter algebra with hand-written reverse-mode rules.
#
# Letting Zygote trace the update matrix by matrix records about 25 small arrays per
# step and dominates both time and memory. These two functions instead carry
# closed-form adjoints, so each step stores only what its pullback needs.

_sym(A) = (A + A') / 2

"""
    covariance_predict(F, P, Q) -> (F P Fᵀ + Q), symmetrised
"""
covariance_predict(F, P, Q) = _sym(F * P * F' + Q)

function ChainRulesCore.rrule(::typeof(covariance_predict), F, P, Q)
    Pp = covariance_predict(F, P, Q)
    projF, projP, projQ = ProjectTo(F), ProjectTo(P), ProjectTo(Q)
    function covariance_predict_pullback(ΔP)
        ΔP = unthunk(ΔP)
        ΔP isa AbstractZero && return NoTangent(), ZeroTangent(), ZeroTangent(), ZeroTangent()
        G = _sym(ΔP)
        GF = G * F
        # P is symmetric, so d⟨G, F P Fᵀ⟩/dF = 2 G F P
        return NoTangent(), projF(2 * GF * P), projP(F' * GF), projQ(G)
    end
    return Pp, covariance_predict_pullback
end

const LOG2π = log(2π)

"""
    kalman_update(x_pred, P_pred, y, H, R) -> (x_post, P_post, nll)

Measurement update given the innovation `y = z - ẑ`, its Jacobian `H` and the sensor
noise `R`:

    S  = H P Hᵀ + R,   K = P Hᵀ S⁻¹
    x⁺ = x + K y
    P⁺ = (I - KH) P (I - KH)ᵀ + K R Kᵀ          (Joseph form)
    nll = ½ (log det S + yᵀ S⁻¹ y + m log 2π)

`S` is factorised once with a Cholesky decomposition and reused for the gain, the
solve and the log-determinant. A `PosDefException` means the innovation covariance
lost positive definiteness.

The rrule uses the fact that, at the optimal gain, the Joseph form equals
`P - P Hᵀ S⁻¹ H P` as a function of `(P, H, R)`, so both have the same derivative.
"""
kalman_update(xp, Pp, y, H, R) = Base.front(_kalman_update(xp, Pp, y, H, R))

function _kalman_update(xp, Pp, y, H, R)
    M = Pp * H'
    S = _sym(H * M + R)
    C = cholesky(Symmetric(S))
    v = C \ y
    K = (C \ M')'
    x = xp + M * v
    A = I - K * H
    P = _sym(A * Pp * A' + K * R * K')
    nll = (logdet(C) + dot(y, v) + length(y) * LOG2π) / 2
    return x, P, nll, (; C, M, K, v, S)
end

function ChainRulesCore.rrule(::typeof(kalman_update), xp, Pp, y, H, R)
    x, P, nll, c = _kalman_update(xp, Pp, y, H, R)
    projx, projP, projy, projH, projR = ProjectTo(xp), ProjectTo(Pp), ProjectTo(y), ProjectTo(H), ProjectTo(R)
    function kalman_update_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return (NoTangent(), ntuple(_ -> ZeroTangent(), 5)...)
        x̄, P̄, n̄ = unthunk(Δ[1]), unthunk(Δ[2]), unthunk(Δ[3])
        (; C, M, K, v) = c
        T = eltype(K)
        x̄ = x̄ isa AbstractZero ? zeros(T, length(xp)) : x̄
        n̄ = n̄ isa AbstractZero ? zero(T) : n̄

        v̄ = M' * x̄ + (n̄ / 2) * y          # through x⁺ = x + M v and ½ yᵀv
        w = C \ v̄                          # S⁻¹ v̄
        ȳ = (n̄ / 2) * v + w
        S̄ = (n̄ / 2) * inv(C) - w * v'      # log det S, and v = S⁻¹ y
        M̄ = x̄ * v'
        P̄p = zeros(T, size(Pp))
        if !(P̄ isa AbstractZero)            # through P⁺ = P - M S⁻¹ Mᵀ
            G = _sym(P̄)
            S̄ += K' * G * K
            M̄ -= 2 * G * K
            P̄p += G
        end
        Ŝ = _sym(S̄)                        # S = H P Hᵀ + R and M = P Hᵀ
        H̄ = 2 * Ŝ * H * Pp + M̄' * Pp
        P̄p = _sym(P̄p + H' * Ŝ * H + M̄ * H)
        return NoTangent(), projx(x̄), projP(P̄p), projy(ȳ), projH(H̄), projR(Ŝ)
    end
    return (x, P, nll), kalman_update_pullback
end
