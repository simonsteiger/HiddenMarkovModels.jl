module HiddenMarkovModelsStaticArraysExt

using ArgCheck: @argcheck
using DensityInterface: logdensityof
using HiddenMarkovModels: HiddenMarkovModels
using StaticArrays: SMatrix, SVector

# The storage columns do not know their length at compile time, so the computations happen on
# `SVector`s, which avoids most allocations in reverse-mode automatic differentiation.

function store!(destination::AbstractVector, source::SVector)
    for i in eachindex(destination, source)
        destination[i] = source[i]
    end
    return destination
end

function HiddenMarkovModels.predict_next_state!(
    next_state_marginals::AbstractVector{<:Real},
    trans::SMatrix{N,N},
    current_state_marginals::AbstractVector{<:Real},
) where {N}
    return store!(
        next_state_marginals, transpose(trans) * SVector{N}(current_state_marginals)
    )
end

function HiddenMarkovModels._forward_digest_observation!(
    current_state_marginals::AbstractVector{<:Real},
    current_obs_likelihoods::AbstractVector{T},
    dists::SVector{N},
    obs;
    error_if_not_finite::Bool,
) where {N,T<:Real}
    a, b = current_state_marginals, current_obs_likelihoods

    logb = map(dist -> convert(T, logdensityof(dist, obs)), dists)
    logm = maximum(logb)
    error_if_not_finite && @argcheck maximum(logb) < typemax(T)

    likelihoods = exp.(logb .- logm)
    unscaled_marginals = SVector{N}(a) .* likelihoods
    c = inv(sum(unscaled_marginals))
    store!(b, likelihoods)
    store!(a, c .* unscaled_marginals)

    logL = -log(c) + logm
    return c, logL
end

end
