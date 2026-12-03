# This file is a part of LegendSpecFits.jl, licensed under the MIT License (MIT).

"""
    fit_mle(
        f_loglike, prior::NamedTupleDist;
        starts = (nothing,), alg = LBFGSB(), maxiters::Integer = 3000, fallback = nothing,
        uncertainty::Bool = true, covariance::Symbol = :spd
    )

Maximizes the log-likelihood `f_loglike(v)` of the parameters `v` (a `NamedTuple` with the
keys of `prior`). The optimizer works in the standard-normal space of
`BAT.DistributionTransform(Normal, prior)`, so the support of `prior` bounds the parameters;
parameters with a `ConstValueDist` prior are fixed.

Each element of `starts` is `nothing` (the centre of the transformed prior) or a parameter
`NamedTuple`; with several starts, the converged solution with the largest finite likelihood is kept. If the
optimizer does not converge and `fallback = (alg = ..., maxiters = ...)` is given, the
optimization continues from its last point with that algorithm.

With `uncertainty = true` and a converged fit, the covariance is the inverse Hessian of
`-f_loglike` over all parameters of `prior`, including fixed ones, see
[`LegendSpecFits.mle_covariance`](@ref) for `covariance`.

Returns a `NamedTuple` with the best-fit parameters `v_ml`, `converged`, the covariance matrix
`covmat` and the uncertainties `v_ml_err` (both `nothing` without uncertainties).
"""
function fit_mle(f_loglike, prior::NamedTupleDist; starts = (nothing,), alg = LBFGSB(), maxiters::Integer = 3000, fallback = nothing,
                 uncertainty::Bool = true, covariance::Symbol = :spd)
    f_trafo = BAT.DistributionTransform(Normal, prior)
    optf = OptimizationFunction((u, p) -> ((-) ∘ f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    u_start(v) = isnothing(v) ? Vector(mean(f_trafo.target_dist)) : Vector(f_trafo(v))
    # several starts: the converged solution with the largest finite likelihood
    res = argmin(r -> (r.retcode != ReturnCode.Success || !isfinite(r.objective), isfinite(r.objective) ? r.objective : Inf),
                 [solve(OptimizationProblem(optf, u_start(v), ()), alg; maxiters) for v in starts])
    if res.retcode != ReturnCode.Success && !isnothing(fallback)
        res = solve(OptimizationProblem(optf, res.u, ()), fallback.alg; maxiters = fallback.maxiters)
    end
    converged = res.retcode == ReturnCode.Success
    converged || @warn "Fit did not converge (retcode $(res.retcode))"
    v_ml = inverse(f_trafo)(res.u)

    covmat, v_ml_err = nothing, nothing
    if uncertainty && converged
        H = ForwardDiff.hessian(v -> -f_loglike(array_to_tuple(v, v_ml)), tuple_to_array(v_ml))
        covmat = mle_covariance(H, covariance)
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(covmat))), v_ml)
    end
    return (; v_ml, converged, covmat, v_ml_err)
end

"""
    mle_covariance(H::AbstractMatrix, covariance::Symbol)

Covariance matrix from the Hessian `H` of a negative log-likelihood. The fits of this package
handle a singular or non-finite Hessian in different ways, which `covariance` selects:

* `:spd`: `nearestSPD(inv(H))`.
* `:zeros_nonfinite`: zeros if `H` is not finite, otherwise `inv(H)`; then `nearestSPD` if not positive definite.
* `:zeros_nonfinite_inv_first`: as `:zeros_nonfinite`, but `inv(H)` is evaluated first, so a Hessian that `inv`
  rejects throws (the unbinned truncated Gaussian fits).
* `:zeros_nonfinite_or_zero`: as `:zeros_nonfinite`, zeros also if `H` is all zero.
* `:nan_nonfinite_or_zero`: as `:zeros_nonfinite_or_zero`, but `NaN` instead of zeros.
"""
function mle_covariance(H::AbstractMatrix, covariance::Symbol)
    covariance == :spd && return nearestSPD(inv(H))
    covariance in (:zeros_nonfinite, :zeros_nonfinite_inv_first, :zeros_nonfinite_or_zero, :nan_nonfinite_or_zero) || throw(ArgumentError("Unknown covariance policy $covariance"))
    covariance == :zeros_nonfinite_inv_first && inv(H)
    Σ = if all(isfinite, H) && (covariance in (:zeros_nonfinite, :zeros_nonfinite_inv_first) || !all(iszero, H))
        inv(H)
    else
        @warn "Hessian matrix is not finite"
        covariance == :nan_nonfinite_or_zero && return fill(NaN, size(H))
        zeros(size(H))
    end
    return isposdef(Σ) ? Σ : nearestSPD(Σ)
end

"""
    binned_gof(f_fit, h::Histogram{<:Real, 1}, v_ml; statistic::Symbol = :poisson_deviance)

Goodness of fit of the model `f_fit(x, v_ml)` (a density, the expected count of a bin is
bin width times density at the bin centre) to the histogram `h`: [`p_value_poissonll`](@ref)
(`statistic = :poisson_deviance`) or [`p_value`](@ref) (`statistic = :pearson`), and the
residuals of [`LegendSpecFits.get_residuals`](@ref).

Returns a `NamedTuple` with `pvalue`, `chi2`, `dof`, `residuals`, `residuals_norm` and `bin_centers`.
"""
function binned_gof(f_fit, h::Histogram{<:Real, 1}, v_ml; statistic::Symbol = :poisson_deviance)
    pvalue, chi2, dof = if statistic == :poisson_deviance
        p_value_poissonll(f_fit, h, v_ml)
    elseif statistic == :pearson
        p_value(f_fit, h, v_ml)
    else
        throw(ArgumentError("Unknown goodness-of-fit statistic $statistic"))
    end
    residuals, residuals_norm, _, bin_centers = get_residuals(f_fit, h, v_ml)
    return (; pvalue, chi2, dof, residuals, residuals_norm, bin_centers)
end
