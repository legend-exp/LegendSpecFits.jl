"""
    fit_single_trunc_gauss(
        x::Vector{<:Unitful.RealOrRealQuantity},
        cuts::NamedTuple{(:low, :high, :max)} = (low = NaN, high = NaN, max = NaN);
        uncertainty::Bool = true
    )

Fits a Gaussian, truncated to `[cuts.low, cuts.high]`, to the values `x` by
unbinned maximum likelihood. A `NaN` bound is replaced by the minimum or
maximum of `x`.

`cuts` can be obtained from [`cut_single_peak`](@ref). Only `cuts.low` and
`cuts.high` are used. The goodness of fit is determined from a histogram with the
Freedman-Diaconis bin width.

## Keywords
* `uncertainty::Bool = true`: Calculate parameter uncertainties (from the Hessian of the likelihood) and goodness of fit.

## Returns
A `NamedTuple` `(result, report)`. `result` has the fields `μ` and `σ` (mean and standard
deviation of the Gaussian, in the unit of `x`; `Measurement`s if `uncertainty` is `true` and the fit
converged) and, in that case, `gof` with `pvalue`, `chi2`, `dof`, `covmat`, `residuals`, `residuals_norm`
and `bin_centers`. `report` contains the fitted density `f_fit`, a histogram `h` normalized to a
probability density, `μ`, `σ` and `gof`, for plotting with `LegendMakie.lplot`.
"""
function fit_single_trunc_gauss(x::Vector{<:Unitful.RealOrRealQuantity}, cuts::NamedTuple{(:low, :high, :max), Tuple{<:T, <:T, <:T}}=(low = zero(first(x))*NaN, high = zero(first(x))*NaN, max = zero(first(x))*NaN); uncertainty::Bool=true) where T<:Unitful.RealOrRealQuantity
    x_unit = unit(first(x))
    x, cut_low, cut_high, cut_max = ustrip.(x_unit, x), ustrip(x_unit, cuts.low), ustrip(x_unit, cuts.high), ustrip(x_unit, cuts.max)
    cut_low, cut_high = ifelse(isnan(cut_low), minimum(x), cut_low), ifelse(isnan(cut_high), maximum(x), cut_high)

    bin_width = get_friedman_diaconis_bin_width(x[cut_low .<= x .<= cut_high])
    x_min, x_max = extrema(x)
    x_nocut = copy(x)
    h_nocut = fit(Histogram, x, x_min:bin_width:x_max)
    ps = estimate_single_peak_stats_simple(h_nocut)
    @debug "Peak stats: $ps"

    # cut peak out of data
    x = x[cut_low .<= x .<= cut_high]
    h = fit(Histogram, x, cut_low:bin_width:cut_high)
    n = length(x)

    # create fit functions
    f_fit(x, v) = pdf(truncated(Normal(v.μ, v.σ), cut_low, cut_high), x)
    f_fit_n(x, v) = n * f_fit(x, v)
    
    # create pseudo priors
    pseudo_prior = NamedTupleDist(
        μ = Normal(ps.peak_pos, ps.peak_sigma/4),
        σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma),
    )

    # create fit model
    f_trafo = BAT.DistributionTransform(Normal, pseudo_prior)
    
    # start values for MLE
    v_init = Vector(mean(f_trafo.target_dist))
    
    # create loglikehood function: f_loglike(v) that can be evaluated for any set of v (fit parameter)
    f_loglike = let cut_low = cut_low, cut_high = cut_high, x = x
        v -> (-1) * loglikelihood(truncated(Normal(v[1], v[2]), cut_low, cut_high), x)
    end

    # MLE
    optf = OptimizationFunction((u, p) -> (f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    optpro = OptimizationProblem(optf, v_init, ())
    res = solve(optpro, LBFGSB(), maxiters = 3000)#, maxtime=optim_time_limit)

    converged = (res.retcode == ReturnCode.Success)
    if !converged @warn "Fit did not converge" end

    # best fit results
    v_ml = inverse(f_trafo)(res.u)

    if uncertainty && converged
        # Calculate the Hessian matrix using ForwardDiff
        H = ForwardDiff.hessian(f_loglike, tuple_to_array(v_ml))

        # Calculate the parameter covariance matrix
        param_covariance = inv(H)

        param_covariance = nothing
        if !all(isfinite.(H))
            @warn "Hessian matrix is not finite"
            param_covariance = zeros(length(v_ml), length(v_ml))
        else
            # Calculate the parameter covariance matrix
            param_covariance = inv(H)
        end
        if ~isposdef(param_covariance)
            param_covariance = nearestSPD(param_covariance)
        end
        # Extract the parameter uncertainties
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(param_covariance))), v_ml)
        
        # TODO: p-values etc for unbinned fits
        # get p-value
        pval, chi2, dof = p_value(f_fit_n, h, v_ml)
        
        # calculate normalized residuals
        residuals, residuals_norm, _, bin_centers = get_residuals(f_fit_n, h, v_ml)

        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ) ± $(v_ml_err.μ)"
        @debug "σ: $(v_ml.σ) ± $(v_ml_err.σ)"

        result = merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], v_ml_err[k]) * x_unit for k in keys(v_ml)]...),
                    (gof = (pvalue = pval, chi2 = chi2, dof = dof, covmat = param_covariance, 
                    residuals = residuals, residuals_norm = residuals_norm, bin_centers = bin_centers),))
    else
        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ)"
        @debug "σ: $(v_ml.σ)"

        result = merge(v_ml, )
    end

    # create histogram of nocut data for normalization 20 sigma around peak
    # ensuring that the bin edges are identical to those of h (on which the fit was performed)
    h_nocut = fit(Histogram, x_nocut, (cut_low + floor(((v_ml.μ-20*v_ml.σ) - cut_low) / bin_width) * bin_width):bin_width:(cut_low + ceil(((v_ml.μ+20*v_ml.σ) - cut_low) / bin_width) * bin_width))

    # normalize nocut histogram to PDF of cut histogram
    h_pdf = Histogram(first(h_nocut.edges), h_nocut.weights ./ sum(abs.(h.weights)) ./ step(first(h.edges)))

    report = (
        f_fit = t -> Base.Fix2(f_fit, v_ml)(t),
        h = h_pdf,
        μ = result.μ,
        σ = result.σ,
        gof = get(result, :gof, NamedTuple())
    )
    return (result = result, report = report)
end
export fit_single_trunc_gauss

"""
    fit_half_centered_trunc_gauss(
        x::Vector{<:Unitful.RealOrRealQuantity}, μ::T,
        cuts::NamedTuple{(:low, :high, :max), Tuple{T, T, T}};
        left::Bool = false, uncertainty::Bool = true
    ) where T<:Unitful.RealOrRealQuantity

Fits one half of a Gaussian with fixed mean `μ` to the values `x` by unbinned
maximum likelihood. Only the standard deviation is fitted.

The right half (`x >= μ`, up to `cuts.high`) is used by default; with
`left = true`, the left half (`x <= μ`, down to `cuts.low`). `cuts` can be obtained from
[`cut_single_peak`](@ref).

## Keywords
* `left::Bool = false`: Fit the left half instead of the right half.
* `uncertainty::Bool = true`: Calculate parameter uncertainties and goodness of fit.

## Returns
A `NamedTuple` `(result, report)` with the same structure as [`fit_single_trunc_gauss`](@ref).
"""
function fit_half_centered_trunc_gauss(x::Vector{<:Unitful.RealOrRealQuantity}, μ::T, cuts::NamedTuple{(:low, :high, :max), Tuple{T, T, T}}; left::Bool=false, uncertainty::Bool=true) where T<:Unitful.RealOrRealQuantity
    x_unit = unit(x[1])
    x, cut_low, cut_high, cut_max, μ = ustrip.(x), ustrip(cuts.low), ustrip(cuts.high), ustrip(cuts.max), ustrip(μ)

    # get peak stats
    bin_width = get_friedman_diaconis_bin_width(x[cut_low .<= x .<= cut_high])
    x_min, x_max = extrema(x)
    x_nocut = x
    h_nocut = fit(Histogram, x, x_min:bin_width:x_max)
    ps = estimate_single_peak_stats_simple(h_nocut)
    @debug "Peak stats: $ps"

    # cut peak out of data
    x = x[cut_low .<= x .<= cut_high .&& ifelse(left, x .<= μ, x .>= μ)]
    h = fit(Histogram, x, ifelse(left, cut_low, μ):bin_width:ifelse(left, μ, cut_high))
    n = length(x)

    # create fit functions
    f_fit(x, v) = pdf(truncated(Normal(v.μ, v.σ), ifelse(left, cut_low, μ), ifelse(left, μ, cut_high)), x)
    f_fit_n(x, v) = n * f_fit(x, v)
    
    # create pseudo priors
    pseudo_prior = NamedTupleDist(
        μ = ConstValueDist(μ),
        σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma)
    )

    # create fit model
    f_trafo = BAT.DistributionTransform(Normal, pseudo_prior)
    
    # start values for MLE
    v_init = Vector(mean(f_trafo.target_dist))

    # create loglikehood function: f_loglike(v) that can be evaluated for any set of v (fit parameter)
    f_loglike = let cut_low = ifelse(left, cut_low, μ), cut_high = ifelse(left, μ, cut_high),  x = x
        v -> (-1) * loglikelihood(truncated(Normal(v[1], v[2]), cut_low, cut_high), x)
    end

    # MLE
    optf = OptimizationFunction((u, p) -> (f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    optpro = OptimizationProblem(optf, v_init, ())
    res = solve(optpro, LBFGSB(), maxiters = 3000)#, maxtime=optim_time_limit)

    converged = (res.retcode == ReturnCode.Success)
    if !converged @warn "Fit did not converge" end

    # best fit results
    v_ml = inverse(f_trafo)(res.u)

    if uncertainty && converged
        # Calculate the Hessian matrix using ForwardDiff
        H = ForwardDiff.hessian(f_loglike, tuple_to_array(v_ml))

        # Calculate the parameter covariance matrix
        param_covariance = inv(H)

        param_covariance = nothing
        if !all(isfinite.(H))
            @warn "Hessian matrix is not finite"
            param_covariance = zeros(length(v_ml), length(v_ml))
        else
            # Calculate the parameter covariance matrix
            param_covariance = inv(H)
        end
        if ~isposdef(param_covariance)
            param_covariance = nearestSPD(param_covariance)
        end
        # Extract the parameter uncertainties
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(param_covariance))), v_ml)
        
        # TODO: p-values etc for unbinned fits
        # get p-value
        pval, chi2, dof = p_value(f_fit_n, h, v_ml)
        
        # calculate normalized residuals
        residuals, residuals_norm, _, bin_centers = get_residuals(f_fit_n, h, v_ml)

        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ) ± $(v_ml_err.μ)"
        @debug "σ: $(v_ml.σ) ± $(v_ml_err.σ)"

        result = merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], v_ml_err[k]) * x_unit for k in keys(v_ml)]...),
                    (gof = (pvalue = pval, chi2 = chi2, dof = dof, covmat = param_covariance, 
                    residuals = residuals, residuals_norm = residuals_norm, bin_centers = bin_centers),))
    else
        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ)"
        @debug "σ: $(v_ml.σ)"

        result = merge(v_ml, )
    end

    # create histogram of nocut data for normalization 20 sigma around peak
    # ensuring that the bin edges are identical to those of h (on which the fit was performed)
    h_nocut = fit(Histogram, x_nocut, (ifelse(left, cut_low, μ) + floor(((v_ml.μ-20*v_ml.σ) - ifelse(left, cut_low, μ)) / bin_width) * bin_width):bin_width:(ifelse(left, cut_low, μ) + ceil(((v_ml.μ+20*v_ml.σ) - ifelse(left, cut_low, μ)) / bin_width) * bin_width))

    # normalize nocut histogram to PDF of cut histogram
    h_pdf = Histogram(h_nocut.edges[1], h_nocut.weights ./ sum(abs.(h.weights)) ./ step(h.edges[1]))

    report = (
        f_fit = t -> Base.Fix2(f_fit, v_ml)(t),
        h = h_pdf,
        μ = result.μ,
        σ = result.σ,
        gof = get(result, :gof, NamedTuple())
    )
    return (result = result, report = report)
end
export fit_half_centered_trunc_gauss



"""
    fit_half_trunc_gauss(
        x::Vector{<:Unitful.RealOrRealQuantity}, cuts::NamedTuple{(:low, :high, :max), Tuple{T, T, T}};
        left::Bool = false, uncertainty::Bool = true
    ) where T<:Unitful.RealOrRealQuantity

Fits one half of a Gaussian to the values `x` by unbinned maximum likelihood.
Mean and standard deviation are fitted.

The right half is used by default, i.e. the values between `cuts.max` (the peak
maximum) and `cuts.high`; with `left = true`, the left half between `cuts.low`
and `cuts.max`. `cuts` can be obtained from [`cut_single_peak`](@ref).

## Keywords
* `left::Bool = false`: Fit the left half instead of the right half.
* `uncertainty::Bool = true`: Calculate parameter uncertainties and goodness of fit.

## Returns
A `NamedTuple` `(result, report)` with the same structure as [`fit_single_trunc_gauss`](@ref).
"""
function fit_half_trunc_gauss(x::Vector{<:Unitful.RealOrRealQuantity}, cuts::NamedTuple{(:low, :high, :max), Tuple{T, T, T}}; left::Bool=false, uncertainty::Bool=true) where T<:Unitful.RealOrRealQuantity
    x_unit = unit(x[1])
    x, cut_low, cut_high, cut_max = ustrip.(x), ustrip(cuts.low), ustrip(cuts.high), ustrip(cuts.max)

    # get peak stats
    bin_width = get_friedman_diaconis_bin_width(x[cut_low .<= x .<= cut_high])
    x_min, x_max = extrema(x)
    x_nocut = x
    h_nocut = fit(Histogram, x, x_min:bin_width:x_max)
    ps = estimate_single_peak_stats_simple(h_nocut)
    @debug "Peak stats: $ps"

    # cut peak out of data
    x = x[ifelse(left, cut_low, cut_max) .<= x .<= ifelse(left, cut_max, cut_high)]
    h = fit(Histogram, x, ifelse(left, cut_low, cut_max):bin_width:ifelse(left, cut_max, cut_high))
    n = length(x)

    # create fit functions
    f_fit(x, v) = pdf(truncated(Normal(v.μ, v.σ), ifelse(left, cut_low, cut_max), ifelse(left, cut_max, cut_high)), x)
    f_fit_n(x, v) = n * f_fit(x, v)
    
    # create pseudo priors
    pseudo_prior = NamedTupleDist(
        μ = Normal(ps.peak_pos, ps.peak_sigma/4),
        σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma)
    )

    # create fit model
    f_trafo = BAT.DistributionTransform(Normal, pseudo_prior)
    
    # start values for MLE
    v_init = Vector(mean(f_trafo.target_dist))

    # create loglikehood function: f_loglike(v) that can be evaluated for any set of v (fit parameter)
    f_loglike = let cut_low = cut_low, cut_high = cut_high, cut_max = cut_max, left = left, x = x
        v -> (-1) * loglikelihood(truncated(Normal(v[1], v[2]), ifelse(left, cut_low, cut_max), ifelse(left, cut_max, cut_high)), x)
    end

    # MLE
    optf = OptimizationFunction((u, p) -> (f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    optpro = OptimizationProblem(optf, v_init, ())
    res = solve(optpro, LBFGSB(), maxiters = 3000)#, maxtime=optim_time_limit)

    converged = (res.retcode == ReturnCode.Success)
    if !converged @warn "Fit did not converge" end
    
    # best fit results
    v_ml = inverse(f_trafo)(res.u)
    
    if uncertainty && converged
        # Calculate the Hessian matrix using ForwardDiff
        H = ForwardDiff.hessian(f_loglike, tuple_to_array(v_ml))

        # Calculate the parameter covariance matrix
        param_covariance = inv(H)

        param_covariance = nothing
        if !all(isfinite.(H))
            @warn "Hessian matrix is not finite"
            param_covariance = zeros(length(v_ml), length(v_ml))
        else
            # Calculate the parameter covariance matrix
            param_covariance = inv(H)
        end
        if ~isposdef(param_covariance)
            param_covariance = nearestSPD(param_covariance)
        end
        # Extract the parameter uncertainties
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(param_covariance))), v_ml)
        
        # TODO: p-values etc for unbinned fits
        # get p-value
        pval, chi2, dof = p_value(f_fit_n, h, v_ml)
        
        # calculate normalized residuals
        residuals, residuals_norm, _, bin_centers = get_residuals(f_fit_n, h, v_ml)

        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ) ± $(v_ml_err.μ)"
        @debug "σ: $(v_ml.σ) ± $(v_ml_err.σ)"

        result = merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], v_ml_err[k]) * x_unit for k in keys(v_ml)]...),
                (gof = (pvalue = pval, chi2 = chi2, dof = dof, covmat = param_covariance, 
                residuals = residuals, residuals_norm = residuals_norm, bin_centers = bin_centers),))
    else
        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ)"
        @debug "σ: $(v_ml.σ)"

        result = merge(v_ml, )
    end
    
    # create histogram of nocut data for normalization 20 sigma around peak
    h_nocut = fit(Histogram, x_nocut, (ifelse(left, cut_low, cut_max) + floor(((v_ml.μ-20*v_ml.σ) - ifelse(left, cut_low, cut_max)) / bin_width) * bin_width):bin_width:(ifelse(left, cut_low, cut_max) + ceil(((v_ml.μ+20*v_ml.σ) - ifelse(left, cut_low, cut_max)) / bin_width) * bin_width))

    # normalize nocut histogram to PDF of cut histogram
    h_pdf = Histogram(h_nocut.edges[1], h_nocut.weights ./ sum(abs.(h.weights)) ./ step(h.edges[1]))

    report = (
        f_fit = t -> Base.Fix2(f_fit, v_ml)(t),
        h = h_pdf,
        μ = result.μ,
        σ = result.σ,
        gof = get(result, :gof, NamedTuple())
    )

    return (result = result, report = report)
end
export fit_half_trunc_gauss

#############
# Binned fits
#############

"""
    fit_binned_trunc_gauss(
        h_nocut::Histogram, cuts::NamedTuple{(:low, :high, :max)} = (low = NaN, high = NaN, max = NaN);
        uncertainty::Bool = true
    )

Fits a Gaussian with amplitude `n`, truncated to `[cuts.low, cuts.high]`, to the
histogram `h_nocut` by maximizing the binned Poisson likelihood. A `NaN` bound
is replaced by the edge of the histogram. The units of the cuts must agree.

## Keywords
* `uncertainty::Bool = true`: Calculate parameter uncertainties and goodness of fit.

## Returns
A `NamedTuple` `(result, report)`. `result` has the fields `μ`, `σ` and `n`
(number of counts; `Measurement`s if `uncertainty` is `true` and the fit converged) and, in that
case, `gof` with `pvalue`, `chi2`, `dof`, `covmat`, `residuals`, `residuals_norm` and
`bin_centers`. `report` contains the fit function `f_fit` (counts per bin), the histogram `h`, `μ`,
`σ` and `gof`, for plotting with `LegendMakie.lplot`.
"""
function fit_binned_trunc_gauss(h_nocut::Histogram, cuts::NamedTuple{(:low, :high, :max), Tuple{<:T, <:T, <:T}}=(low = NaN, high = NaN, max = NaN); uncertainty::Bool=true) where T<:Unitful.RealOrRealQuantity
    # get cut windows
    @assert unit(cuts.low) == unit(cuts.high) == unit(cuts.max) "Units of min_x, max_x and x must be the same"
    cut_low, cut_high, cut_max = ustrip(cuts.low), ustrip(cuts.high), ustrip(cuts.max)
    x_min, x_max, bin_width = first(h_nocut.edges[1]), last(h_nocut.edges[1]), step(h_nocut.edges[1])
    cut_low, cut_high = ifelse(isnan(cut_low), x_min, cut_low), ifelse(isnan(cut_high), x_max, cut_high)

    # get peak stats
    ps = estimate_single_peak_stats_simple(h_nocut)
    @debug "Peak stats: $ps"

    # get edges and weights
    edges = h_nocut.edges[1]
    weights = h_nocut.weights

    # truncate edges to specified range
    low_idx = findfirst(x -> x >= cut_low, edges)
    high_idx = findlast(x -> x <= cut_high, edges)
    
    # Extract the edges and weights within the range
    filtered_edges = edges[low_idx:high_idx]  
    filtered_counts = weights[low_idx:high_idx-1] # Since edge vector is one longer than weights vector, we need to remove the last element
    
    # create truncated histogram
    h = Histogram(filtered_edges, filtered_counts)

    # create fit function
    f_fit(x, v) = v.n * gauss_pdf(x, v.μ, v.σ) * heaviside(x - cut_low) * heaviside(cut_high - x)
    
    # create pseudo priors
    pseudo_prior = NamedTupleDist(
                μ = Normal(ps.peak_pos, ps.peak_sigma/4),
                σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma),
                n = weibull_from_mx(ps.peak_counts, 2.0*ps.peak_counts), 
            )
        
    # transform back to frequency space
    f_trafo = BAT.DistributionTransform(Normal, pseudo_prior)

    # start values for MLE
    v_init = Vector(mean(f_trafo.target_dist))
    
    # create loglikehood function
    f_loglike = let f_fit = f_fit, ll = HistLogLike(h), interval = Interval(extrema(h.edges[1])...)
        v -> ll(x -> x in interval ? f_fit(x, v) : 0)
    end

    # MLE
    optf = OptimizationFunction((u, p) -> ((-) ∘ f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    optpro = OptimizationProblem(optf, v_init, ())
    res = solve(optpro, LBFGSB(), maxiters = 3000)#, maxtime=optim_time_limit)

    converged = (res.retcode == ReturnCode.Success)
    if !converged @warn "Fit did not converge" end

    # best fit results
    v_ml = inverse(f_trafo)(res.u)

    if uncertainty && converged
        f_loglike_array(v) = - f_loglike(array_to_tuple(v, v_ml))

        # Calculate the Hessian matrix using ForwardDiff
        H = ForwardDiff.hessian(f_loglike_array, tuple_to_array(v_ml))

        param_covariance = nothing
        if !all(isfinite.(H)) || all(iszero.(H))
            @warn "Hessian matrix is not finite"
            param_covariance = zeros(length(v_ml), length(v_ml))
        else
            # Calculate the parameter covariance matrix
            param_covariance = inv(H)
        end
        if ~isposdef(param_covariance)
            param_covariance = nearestSPD(param_covariance)
        end
        # Extract the parameter uncertainties
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(param_covariance))), v_ml)

        # get p-value
        pval, chi2, dof = p_value(f_fit, h, v_ml)
        
        # calculate normalized residuals
        residuals, residuals_norm, _, bin_centers = get_residuals(f_fit, h, v_ml)

        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ) ± $(v_ml_err.μ)"
        @debug "σ: $(v_ml.σ) ± $(v_ml_err.σ)"
        @debug "n: $(v_ml.n) ± $(v_ml_err.n)"

        result = merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], v_ml_err[k]) for k in keys(v_ml)]...),
                (gof = (pvalue = pval, chi2 = chi2, dof = dof, covmat = param_covariance, 
                residuals = residuals, residuals_norm = residuals_norm, bin_centers = bin_centers),))
    else
        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ)"
        @debug "σ: $(v_ml.σ)"
        @debug "n: $(v_ml.n)"

        result = merge(v_ml, )
    end

    report = (
            f_fit = x -> Base.Fix2(f_fit, v_ml)(x) * bin_width,
            h = h_nocut,
            μ = result.μ,
            σ = result.σ,
            gof = get(result, :gof, NamedTuple())
        )
    return (result = result, report = report)
end
export fit_binned_trunc_gauss



"""
    fit_binned_half_trunc_gauss(
        h_nocut::Histogram, cuts::NamedTuple{(:low, :high, :max)} = (low = NaN, high = NaN, max = NaN);
        left::Bool = false, uncertainty::Bool = true
    )

Deprecated: unused, will be removed in the next breaking release.

Fits one half of a Gaussian with amplitude `n` to the histogram `h_nocut` by
maximizing the binned Poisson likelihood. Mean and standard deviation are fitted.

The right half (between `cuts.max` and `cuts.high`) is used by default; with
`left = true`, the left half (between `cuts.low` and `cuts.max`). The units of
the cuts must agree.

## Keywords
* `left::Bool = false`: Fit the left half instead of the right half.
* `uncertainty::Bool = true`: Calculate parameter uncertainties and goodness of fit.

## Returns
A `NamedTuple` `(result, report)` with the same structure as [`fit_binned_trunc_gauss`](@ref).
"""
function fit_binned_half_trunc_gauss(h_nocut::Histogram, cuts::NamedTuple{(:low, :high, :max), Tuple{<:T, <:T, <:T}}=(low = NaN, high = NaN, max = NaN); left::Bool=false, uncertainty::Bool=true) where T<:Unitful.RealOrRealQuantity
    Base.depwarn("`fit_binned_half_trunc_gauss` is deprecated and will be removed in the next breaking release.", :fit_binned_half_trunc_gauss)
    @assert unit(cuts.low) == unit(cuts.high) == unit(cuts.max) "Units of min_x, max_x and x must be the same"
    # get cut windows
    cut_low, cut_high, cut_max = ustrip(cuts.low), ustrip(cuts.high), ustrip(cuts.max)
    x_min, x_max, bin_width = first(h_nocut.edges[1]), last(h_nocut.edges[1]), step(h_nocut.edges[1])
    cut_low, cut_high = ifelse(isnan(cut_low), x_min, cut_low), ifelse(isnan(cut_high), x_max, cut_high)
    # get peak stats
    ps = estimate_single_peak_stats_simple(h_nocut)
    @debug "Peak stats: $ps"

    # get edges and weights
    edges = h_nocut.edges[1]
    weights = h_nocut.weights

    # truncate edges to specified range
    low_idx = findfirst(x -> x >= cut_low, edges)
    high_idx = findlast(x -> x <= cut_high, edges)

    # Extract the edges and weights within the range
    filtered_edges = edges[low_idx:high_idx]  
    filtered_counts = weights[low_idx:high_idx-1] # Since edge vector is one longer than weights vector, we need to remove the last element

    # create truncated histogram
    h = Histogram(filtered_edges, filtered_counts)


    # create fit function
    f_fit(x, v) = v.n * gauss_pdf(x, v.μ, v.σ) * heaviside(x - ifelse(left, cut_low, cut_max)) * heaviside(ifelse(left, cut_max, cut_high) - x)
    
    # create pseudo priors
    pseudo_prior = NamedTupleDist(
                μ = Normal(ps.peak_pos, ps.peak_sigma/4),
                σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma),
                n = weibull_from_mx(ps.peak_counts, 2.0*ps.peak_counts), 
            )
        
    # transform back to frequency space
    f_trafo = BAT.DistributionTransform(Normal, pseudo_prior)

    # start values for MLE
    v_init = Vector(mean(f_trafo.target_dist))
    
    # create loglikehood function
    f_loglike = let f_fit = f_fit, ll = HistLogLike(h), interval = Interval(extrema(h.edges[1])...)
        v -> ll(x -> x in interval ? f_fit(x, v) : 0)
    end

    # MLE
    optf = OptimizationFunction((u, p) -> ((-) ∘ f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    optpro = OptimizationProblem(optf, v_init, ())
    res = solve(optpro, LBFGSB(), maxiters = 3000)#, maxtime=optim_time_limit)

    converged = (res.retcode == ReturnCode.Success)
    if !converged @warn "Fit did not converge" end

    # best fit results
    v_ml = inverse(f_trafo)(res.u)
    
    if uncertainty && converged
        f_loglike_array(v) = - f_loglike(array_to_tuple(v, v_ml))
        # Calculate the Hessian matrix using ForwardDiff
        H = ForwardDiff.hessian(f_loglike_array, tuple_to_array(v_ml))

        param_covariance = nothing
        if !all(isfinite.(H)) || all(iszero.(H))
            @warn "Hessian matrix is not finite"
            param_covariance = zeros(length(v_ml), length(v_ml))
        else
            # Calculate the parameter covariance matrix
            param_covariance = inv(H)
        end
        if ~isposdef(param_covariance)
            param_covariance = nearestSPD(param_covariance)
        end
        # Extract the parameter uncertainties
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(param_covariance))), v_ml)

        # get p-value
        pval, chi2, dof = p_value(f_fit, h, v_ml)

        # calculate normalized residuals
        residuals, residuals_norm, _, bin_centers = get_residuals(f_fit, h, v_ml)

        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ) ± $(v_ml_err.μ)"
        @debug "σ: $(v_ml.σ) ± $(v_ml_err.σ)"
        @debug "n: $(v_ml.n) ± $(v_ml_err.n)"

        result = merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], v_ml_err[k]) for k in keys(v_ml)]...),
                (gof = (pvalue = pval, chi2 = chi2, dof = dof, covmat = param_covariance, 
                residuals = residuals, residuals_norm = residuals_norm, bin_centers = bin_centers),))
    else
        @debug "Best Fit values"
        @debug "μ: $(v_ml.μ)"
        @debug "σ: $(v_ml.σ)"
        @debug "n: $(v_ml.n)"

        result = merge(v_ml, )
    end

    report = (
        f_fit = x -> Base.Fix2(f_fit, v_ml)(x) * bin_width,
        h = h_nocut,
        μ = result.μ,
        σ = result.σ,
        gof = get(result, :gof, NamedTuple())
    )

    return (result = result, report = report)
end
export fit_binned_half_trunc_gauss



"""
    fit_binned_double_gauss(h::Histogram, ps::NamedTuple; uncertainty::Bool = true)

Fits the sum of two Gaussians ([`double_gaussian`](@ref)) to the histogram `h`
by maximizing the binned Poisson likelihood.

The priors of the first Gaussian are centered on the peak statistics `ps`
(`peak_pos`, `peak_sigma`, `peak_counts`, e.g. from [`estimate_single_peak_stats`](@ref)); the second
Gaussian has a wide prior with a mean between 0 and 1200.

## Keywords
* `uncertainty::Bool = true`: Calculate parameter uncertainties and goodness of fit.

## Returns
A tuple `(result, report)`. `result` is a `NamedTuple` with the parameters `μ1`, `σ1`, `n1`,
`μ2`, `σ2`, `n2` (`Measurement`s if `uncertainty` is `true` and the fit converged) and, in that
case, `gof`. `report` contains the best-fit values `v`, the histogram `h`, the total
fit function `f_fit` and the two components `f_gauss_1` and `f_gauss_2`.
"""
function fit_binned_double_gauss(h::Histogram, ps::NamedTuple; uncertainty::Bool=true)

    # define double gaussina fit function
    f_double_gauss(x,v) = double_gaussian(x, v.μ1, v.σ1, v.n1, v.μ2, v.σ2, v.n2)

    # create pseudo priors
    pseudo_prior = NamedTupleDist(
                #μ1 = Normal(ps.peak_pos, 5*ps.peak_sigma),
                μ1 = Uniform(ps.peak_pos-5*ps.peak_sigma, ps.peak_pos+5*ps.peak_sigma),
                #σ1 = Normal(ps.peak_sigma, 2*ps.peak_sigma),
                σ1 = Uniform(0.1*ps.peak_sigma, 5*ps.peak_sigma),
                n1 = Uniform(0.01*ps.peak_counts, 5*ps.peak_counts),
                #µ2 = Normal(ps.peak_pos, 5*ps.peak_sigma),
                µ2 = Uniform(0, 1200),
                #σ2 = Normal(ps.peak_sigma, 2*ps.peak_sigma),
                σ2 = Uniform(0.5*ps.peak_sigma, 5*ps.peak_sigma),
                n2 = Uniform(0.01*ps.peak_counts, 5*ps.peak_counts)
            )
        
    # transform back to frequency space
    f_trafo = BAT.DistributionTransform(Normal, pseudo_prior)

    # start values for MLE
    v_init = Vector(mean(f_trafo.target_dist))

    # create loglikehood function
    f_loglike = let f_fit = f_double_gauss, ll = HistLogLike(h), interval = Interval(extrema(h.edges[1])...)
        v -> ll(x -> x in interval ? f_fit(x, v) : 0)
    end

    # MLE
    optf = OptimizationFunction((u, p) -> ((-) ∘ f_loglike ∘ inverse(f_trafo))(u), AutoForwardDiff())
    optpro = OptimizationProblem(optf, v_init, ())
    res = solve(optpro, LBFGSB(), maxiters = 3000)#, maxtime=optim_time_limit)

    converged = (res.retcode == ReturnCode.Success)
    if !converged @warn "Fit did not converge" end

    # best fit results
    v_ml = inverse(f_trafo)(res.u)

    if uncertainty && converged
        f_loglike_array = let f_fit = double_gaussian, ll = HistLogLike(h), interval = Interval(extrema(h.edges[1])...)
            v -> - ll(x -> x in interval ? f_fit(x, v...) : 0)
        end

    
        # Calculate the Hessian matrix using ForwardDiff
        H = ForwardDiff.hessian(f_loglike_array, tuple_to_array(v_ml))

        param_covariance = nothing
        if !all(isfinite.(H))
            @warn "Hessian matrix is not finite"
            param_covariance = zeros(length(v_ml), length(v_ml))
        else
            # Calculate the parameter covariance matrix
            param_covariance = inv(H)
        end
        if ~isposdef(param_covariance)
            param_covariance = nearestSPD(param_covariance)
        end
        # Extract the parameter uncertainties
        v_ml_err = array_to_tuple(sqrt.(abs.(diag(param_covariance))), v_ml)

        # get p-value 
        pval, chi2, dof = p_value(f_double_gauss, h, v_ml)
        # calculate normalized residuals
        residuals, residuals_norm, _, bin_centers = get_residuals(f_double_gauss, h, v_ml)

        @debug "Best Fit values"
        @debug "μ1: $(v_ml.μ1) ± $(v_ml_err.μ1)"
        @debug "σ1: $(v_ml.σ1) ± $(v_ml_err.σ1)"
        @debug "n1: $(v_ml.n1) ± $(v_ml_err.n)1"
        @debug "μ2: $(v_ml.μ2) ± $(v_ml_err.μ2)"
        @debug "σ2: $(v_ml.σ2) ± $(v_ml_err.σ2)"
        @debug "n2: $(v_ml.n2) ± $(v_ml_err.n2)"

        result = merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], v_ml_err[k]) for k in keys(v_ml)]...),
                (gof = (pvalue = pval, chi2 = chi2, dof = dof, covmat = param_covariance, 
                residuals = residuals, residuals_norm = residuals_norm, bin_centers = bin_centers),))
    else
        @debug "Best Fit values"
        @debug "μ1: $(v_ml.μ1)"
        @debug "σ1: $(v_ml.σ1)"
        @debug "n1: $(v_ml.n1)"
        @debug "μ2: $(v_ml.μ2)"
        @debug "σ2: $(v_ml.σ2)"
        @debug "n2: $(v_ml.n2)"

        result = merge(v_ml, )
    end
    report = (
            v = v_ml,
            h = h,
            f_fit = x -> Base.Fix2(f_double_gauss, v_ml)(x),
            f_gauss_1 = x -> aoe_compton_signal_peakshape(x, v_ml.μ1, v_ml.σ1, v_ml.n1),
            f_gauss_2 = x -> aoe_compton_signal_peakshape(x, v_ml.μ2, v_ml.σ2, v_ml.n2)
        )
    return result, report
end
export fit_binned_double_gauss
