# This file is a part of LegendSpecFits.jl, licensed under the MIT License (MIT).

using LegendSpecFits
using LegendSpecFits: fit_mle, mle_covariance, NamedTupleDist, ConstValueDist
using Distributions
using Random
using Test

@testset "fit_mle" begin
    x = 3 .+ 2 .* randn(Xoshiro(1), 10_000)
    f_loglike(v) = loglikelihood(Normal(v.μ, v.σ), x)
    prior = NamedTupleDist(μ = Normal(0, 10), σ = LogNormal(0, 1))

    # the maximum-likelihood estimates of a normal distribution and their uncertainties
    r = fit_mle(f_loglike, prior)
    @test r.converged
    @test r.v_ml.μ ≈ mean(x) rtol = 1e-6
    @test r.v_ml.σ ≈ std(x; corrected = false) rtol = 1e-5
    @test r.v_ml_err.μ ≈ std(x) / sqrt(length(x)) rtol = 1e-3
    @test r.v_ml_err.σ ≈ std(x) / sqrt(2 * length(x)) rtol = 1e-3

    # several starts end in the same maximum; a fixed parameter stays at its value
    r_starts = fit_mle(f_loglike, prior; starts = (nothing, (μ = -5.0, σ = 10.0)), uncertainty = false)
    @test r_starts.v_ml.μ ≈ r.v_ml.μ rtol = 1e-6
    @test isnothing(r_starts.covmat)
    r_fixed = fit_mle(f_loglike, NamedTupleDist(μ = ConstValueDist(2.0), σ = LogNormal(0, 1)))
    @test r_fixed.v_ml.μ == 2.0
    @test r_fixed.v_ml.σ ≈ sqrt(mean(abs2, x .- 2.0)) rtol = 1e-5

    # of two maxima of different height, the higher one is kept, whatever the order of the starts
    f_two(v) = log(exp(-(v.μ + 3)^2) + 2 * exp(-(v.μ - 3)^2))
    prior_two = NamedTupleDist(μ = Normal(0, 10))
    @test fit_mle(f_two, prior_two; starts = ((μ = -3.0,), (μ = 3.0,)), uncertainty = false).v_ml.μ ≈ 3 atol = 1e-3
    @test fit_mle(f_two, prior_two; starts = ((μ = 3.0,), (μ = -3.0,)), uncertainty = false).v_ml.μ ≈ 3 atol = 1e-3

    # a fit that does not converge has no covariance; a fallback continues from its last point
    r_stopped = @test_logs (:warn, r"did not converge") fit_mle(f_loglike, prior; maxiters = 1)
    @test !r_stopped.converged
    @test isnothing(r_stopped.covmat) && isnothing(r_stopped.v_ml_err)
    r_fallback = fit_mle(f_loglike, prior; maxiters = 1, fallback = (alg = LegendSpecFits.LBFGSB(), maxiters = 3000))
    @test r_fallback.converged
    @test r_fallback.v_ml.μ ≈ r.v_ml.μ rtol = 1e-5

    # covariance of a Hessian without curvature
    H_inf = [Inf 0.0; 0.0 1.0]
    @test all(isnan, @test_logs (:warn,) mle_covariance(H_inf, :nan_nonfinite_or_zero))
    @test iszero(@test_logs (:warn,) mle_covariance(H_inf, :zeros_nonfinite))
    @test iszero(@test_logs (:warn,) mle_covariance(zeros(2, 2), :zeros_nonfinite_or_zero))
    @test_throws ArgumentError mle_covariance(ones(2, 2), :unknown)
    # the unbinned truncated Gaussian fits keep throwing on a Hessian that `inv` rejects
    @test_throws Exception mle_covariance([Inf 1.0; 1.0 0.0], :zeros_nonfinite_inv_first)
    @test iszero(@test_logs (:warn,) mle_covariance([Inf 1.0; 1.0 0.0], :zeros_nonfinite))
end
