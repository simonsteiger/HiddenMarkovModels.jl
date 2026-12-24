using Distributions
using Enzyme: Enzyme
using ForwardDiff: ForwardDiff
using HiddenMarkovModels
import HiddenMarkovModels as HMMs
using HMMTest
using StableRNGs
using StaticArrays
using Test

struct ShrinkingHMM{V1<:AbstractVector,M2<:AbstractMatrix,V3<:AbstractVector} <: AbstractHMM
    init::V1
    trans::M2
    means::V3
end

HMMs.initialization(hmm::ShrinkingHMM) = hmm.init

function HMMs.transition_matrix(hmm::ShrinkingHMM, λ::Number)
    return (1 - λ) .* hmm.trans .+ λ / length(hmm)
end

function HMMs.obs_distributions(hmm::ShrinkingHMM, λ::Number)
    return map(μ -> Normal((1 - λ) * μ), hmm.means)
end

function test_same_inference(hmm1, hmm2, obs_seq, control_seq; seq_ends)
    @test logdensityof(hmm1, obs_seq, control_seq; seq_ends) ≈
        logdensityof(hmm2, obs_seq, control_seq; seq_ends)

    α1, logL1 = forward(hmm1, obs_seq, control_seq; seq_ends)
    α2, logL2 = forward(hmm2, obs_seq, control_seq; seq_ends)
    @test α1 ≈ α2
    @test logL1 ≈ logL2

    γ1, logL1 = forward_backward(hmm1, obs_seq, control_seq; seq_ends)
    γ2, logL2 = forward_backward(hmm2, obs_seq, control_seq; seq_ends)
    @test γ1 ≈ γ2
    @test logL1 ≈ logL2
    return nothing
end

init = [0.5, 0.3, 0.2]
trans = [0.7 0.2 0.1; 0.3 0.6 0.1; 0.2 0.3 0.5]
means = [-1.0, 0.0, 2.0]
dists = Normal.(means)

static_init = SVector{3}(init)
static_trans = SMatrix{3,3}(trans)
static_means = SVector{3}(means)
static_dists = SVector{3}(dists)

seq_ends = cumsum([10, 1, 25, 14])
control_seq = fill(nothing, last(seq_ends))

hmm = HMM(init, trans, dists)
static_hmm = HMM(static_init, static_trans, static_dists)
obs_seq = rand(StableRNG(63), hmm, control_seq).obs_seq

@testset "Inference - $name" for (name, other_hmm) in (
    "all static" => static_hmm,
    "static transition matrix" => HMM(init, static_trans, dists),
    "static distributions" => HMM(init, trans, static_dists),
)
    test_same_inference(other_hmm, hmm, obs_seq, control_seq; seq_ends=(length(obs_seq),))
    test_same_inference(other_hmm, hmm, obs_seq, control_seq; seq_ends)
end

@testset "Inference - controls" begin
    controlled_hmm = ShrinkingHMM(init, trans, means)
    static_controlled_hmm = ShrinkingHMM(static_init, static_trans, static_means)
    λ_seq = rand(StableRNG(63), last(seq_ends))
    @test transition_matrix(static_controlled_hmm, λ_seq[1]) isa SMatrix
    @test obs_distributions(static_controlled_hmm, λ_seq[1]) isa SVector
    test_same_inference(static_controlled_hmm, controlled_hmm, obs_seq, λ_seq; seq_ends)
end

@testset "Gradients" begin
    function loglikelihood(θ, obs_seq)
        return logdensityof(HMM(θ[1:3], reshape(θ[4:12], 3, 3), Normal.(θ[13:15])), obs_seq)
    end

    function static_loglikelihood(θ, obs_seq)
        static_init = SVector{3}(view(θ, 1:3))
        static_trans = SMatrix{3,3}(view(θ, 4:12))
        static_dists = map(Normal, SVector{3}(view(θ, 13:15)))
        return logdensityof(HMM(static_init, static_trans, static_dists), obs_seq)
    end

    θ = vcat(init, vec(trans), means)
    ∇ = ForwardDiff.gradient(_θ -> loglikelihood(_θ, obs_seq), θ)
    @test all(!iszero, ∇)
    @test ForwardDiff.gradient(_θ -> static_loglikelihood(_θ, obs_seq), θ) ≈ ∇

    ∇_enzyme = Enzyme.make_zero(θ)
    Enzyme.autodiff(
        Enzyme.Reverse,
        static_loglikelihood,
        Enzyme.Active,
        Enzyme.Duplicated(θ, ∇_enzyme),
        Enzyme.Const(obs_seq),
    )
    @test ∇_enzyme ≈ ∇
end

@testset "Infinite logdensity" begin
    spiky_dists = [Normal(0.0, 0.0), Normal(0.0), Normal(1.0)]
    spiky_hmm = HMM(init, trans, spiky_dists)
    static_spiky_hmm = HMM(static_init, static_trans, SVector{3}(spiky_dists))
    for infinite_hmm in (spiky_hmm, static_spiky_hmm)
        @test_throws ArgumentError forward(infinite_hmm, [0.0, 1.0])
        @test_throws "maximum(logb) < typemax(T)" forward(infinite_hmm, [0.0, 1.0])
        @test_throws ArgumentError forward_backward(infinite_hmm, [0.0, 1.0])
        @test isnan(logdensityof(infinite_hmm, [0.0, 1.0]))
    end
end

rng = StableRNG(63)
test_type_stability(rng, static_hmm, control_seq; seq_ends)
test_allocations(rng, static_hmm, control_seq; seq_ends)
