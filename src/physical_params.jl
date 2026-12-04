#=
Learnable physical parameters, shared by HybridTransition and HybridObservation: validation,
unconstrained storage (softplus for positive parameters), and the Lux parameter layout
`(; nn, phys)` for both model types.
=#

function _check_params(params, positive)
    params === nothing && (isempty(positive) || throw(ArgumentError("`positive` given without `params`")))
    params === nothing && return
    for k in positive
        k in keys(params) || throw(ArgumentError("positive parameter :$k is not in params"))
        params[k] > 0 || throw(ArgumentError("positive parameter :$k needs a positive initial value"))
    end
end

# unconstrained storage ↔ physical values
_raw_params(::Nothing, _) = NamedTuple()
_raw_params(p::NamedTuple, positive) =
    NamedTuple{keys(p)}(map(k -> Float64(k in positive ? invsoftplus(p[k]) : p[k]), keys(p)))

function _physical(m, praw)
    names = keys(m.params)
    return NamedTuple{names}(map(k -> k in m.positive ? softplus(getproperty(praw, k)) : getproperty(praw, k), names))
end

# Lux parameters: the network's, plus the unconstrained physical parameters
for M in (:HybridTransition, :HybridObservation)
    @eval begin
        Lux.initialparameters(rng::AbstractRNG, m::$M) =
            (; nn = Lux.initialparameters(rng, m.nn), phys = _raw_params(m.params, m.positive))
        Lux.parameterlength(m::$M) =
            Lux.parameterlength(m.nn) + (m.params === nothing ? 0 : length(m.params))
    end
end
