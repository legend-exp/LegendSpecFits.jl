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
    x, cut_low, cut_high = ustrip.(x_unit, x), ustrip(x_unit, cuts.low), ustrip(x_unit, cuts.high)
    cut_low, cut_high = ifelse(isnan(cut_low), minimum(x), cut_low), ifelse(isnan(cut_high), maximum(x), cut_high)
    fit_unbinned_trunc_gauss(x, x_unit, cut_low, cut_high, x[cut_low .<= x .<= cut_high], cut_low, cut_high, nothing; uncertainty)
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
    x, cut_low, cut_high, μ = ustrip.(x), ustrip(cuts.low), ustrip(cuts.high), ustrip(μ)
    x_fit = x[cut_low .<= x .<= cut_high .&& ifelse(left, x .<= μ, x .>= μ)]
    fit_unbinned_trunc_gauss(x, x_unit, cut_low, cut_high, x_fit, ifelse(left, cut_low, μ), ifelse(left, μ, cut_high), μ; uncertainty)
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
    lo, hi = ifelse(left, cut_low, cut_max), ifelse(left, cut_max, cut_high)
    fit_unbinned_trunc_gauss(x, x_unit, cut_low, cut_high, x[lo .<= x .<= hi], lo, hi, nothing; uncertainty)
end
export fit_half_trunc_gauss

# Fits a Gaussian, truncated to `[lo, hi]`, to the values `x_fit` by unbinned maximum likelihood; the mean is fixed
# to `μ` unless it is `nothing`. The bin width (Freedman-Diaconis rule of the values of `x` in `[cut_low, cut_high]`)
# and the start values come from all values `x`. Returns `(result, report)` as `fit_single_trunc_gauss`.
function fit_unbinned_trunc_gauss(x::Vector{<:Real}, x_unit, cut_low::Real, cut_high::Real, x_fit::Vector{<:Real}, lo::Real, hi::Real, μ::Union{Real, Nothing}; uncertainty::Bool)
    bin_width = get_friedman_diaconis_bin_width(x[cut_low .<= x .<= cut_high])
    x_min, x_max = extrema(x)
    ps = estimate_single_peak_stats_simple(fit(Histogram, x, x_min:bin_width:x_max))
    @debug "Peak stats: $ps"
    h = fit(Histogram, x_fit, lo:bin_width:hi)
    n = length(x_fit)

    f_fit(x, v) = pdf(truncated(Normal(v.μ, v.σ), lo, hi), x)
    f_fit_n(x, v) = n * f_fit(x, v)
    pseudo_prior = NamedTupleDist(
        μ = isnothing(μ) ? Normal(ps.peak_pos, ps.peak_sigma/4) : ConstValueDist(μ),
        σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma),
    )
    f_loglike = let lo = lo, hi = hi, x_fit = x_fit
        v -> loglikelihood(truncated(Normal(v[1], v[2]), lo, hi), x_fit)
    end
    mle = fit_mle(f_loglike, pseudo_prior; uncertainty, covariance = :zeros_nonfinite_inv_first)
    v_ml = mle.v_ml
    @debug "Best fit values" v_ml mle.v_ml_err

    # TODO: p-values etc for unbinned fits
    result = if isnothing(mle.covmat)
        v_ml
    else
        g = binned_gof(f_fit_n, h, v_ml; statistic = :pearson)
        merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], mle.v_ml_err[k]) * x_unit for k in keys(v_ml)]...),
              (gof = (pvalue = g.pvalue, chi2 = g.chi2, dof = g.dof, covmat = mle.covmat, residuals = g.residuals, residuals_norm = g.residuals_norm, bin_centers = g.bin_centers),))
    end

    # histogram of all values 20 sigma around the peak, normalized to the PDF of the fitted values, with the bin edges of h
    h_nocut = fit(Histogram, x, (lo + floor(((v_ml.μ-20*v_ml.σ) - lo) / bin_width) * bin_width):bin_width:(lo + ceil(((v_ml.μ+20*v_ml.σ) - lo) / bin_width) * bin_width))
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
    fit_binned_trunc_gauss_window(h_nocut, cuts, :both; uncertainty)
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
    fit_binned_trunc_gauss_window(h_nocut, cuts, ifelse(left, :left, :right); uncertainty)
end
export fit_binned_half_trunc_gauss

# Fits a Gaussian with amplitude `n` to the histogram `h_nocut`, restricted to `[cuts.low, cuts.high]`, by maximizing the
# binned Poisson likelihood. The model is zero outside the window `[cuts.low, cuts.high]` (`window = :both`),
# `[cuts.low, cuts.max]` (`:left`) or `[cuts.max, cuts.high]` (`:right`). Returns `(result, report)` as `fit_binned_trunc_gauss`.
function fit_binned_trunc_gauss_window(h_nocut::Histogram, cuts::NamedTuple{(:low, :high, :max)}, window::Symbol; uncertainty::Bool)
    @assert unit(cuts.low) == unit(cuts.high) == unit(cuts.max) "Units of min_x, max_x and x must be the same"
    cut_low, cut_high, cut_max = ustrip(cuts.low), ustrip(cuts.high), ustrip(cuts.max)
    x_min, x_max, bin_width = first(h_nocut.edges[1]), last(h_nocut.edges[1]), step(h_nocut.edges[1])
    cut_low, cut_high = ifelse(isnan(cut_low), x_min, cut_low), ifelse(isnan(cut_high), x_max, cut_high)
    lo, hi = window == :both ? (cut_low, cut_high) : window == :left ? (cut_low, cut_max) : (cut_max, cut_high)

    ps = estimate_single_peak_stats_simple(h_nocut)
    @debug "Peak stats: $ps"

    # histogram truncated to the cut range; the edge vector is one longer than the weights
    edges, weights = h_nocut.edges[1], h_nocut.weights
    low_idx, high_idx = findfirst(x -> x >= cut_low, edges), findlast(x -> x <= cut_high, edges)
    h = Histogram(edges[low_idx:high_idx], weights[low_idx:high_idx-1])

    f_fit(x, v) = v.n * gauss_pdf(x, v.μ, v.σ) * heaviside(x - lo) * heaviside(hi - x)
    pseudo_prior = NamedTupleDist(
                μ = Normal(ps.peak_pos, ps.peak_sigma/4),
                σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma),
                n = weibull_from_mx(ps.peak_counts, 2.0*ps.peak_counts),
            )
    f_loglike = let f_fit = f_fit, ll = HistLogLike(h), interval = Interval(extrema(h.edges[1])...)
        v -> ll(x -> x in interval ? f_fit(x, v) : 0)
    end
    mle = fit_mle(f_loglike, pseudo_prior; uncertainty, covariance = :zeros_nonfinite_or_zero)
    v_ml = mle.v_ml
    @debug "Best fit values" v_ml mle.v_ml_err

    result = if isnothing(mle.covmat)
        v_ml
    else
        g = binned_gof(f_fit, h, v_ml; statistic = :pearson)
        merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], mle.v_ml_err[k]) for k in keys(v_ml)]...),
              (gof = (pvalue = g.pvalue, chi2 = g.chi2, dof = g.dof, covmat = mle.covmat, residuals = g.residuals, residuals_norm = g.residuals_norm, bin_centers = g.bin_centers),))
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
    f_double_gauss(x,v) = double_gaussian(x, v.μ1, v.σ1, v.n1, v.μ2, v.σ2, v.n2)
    pseudo_prior = NamedTupleDist(
                μ1 = Uniform(ps.peak_pos-5*ps.peak_sigma, ps.peak_pos+5*ps.peak_sigma),
                σ1 = Uniform(0.1*ps.peak_sigma, 5*ps.peak_sigma),
                n1 = Uniform(0.01*ps.peak_counts, 5*ps.peak_counts),
                μ2 = Uniform(0, 1200),
                σ2 = Uniform(0.5*ps.peak_sigma, 5*ps.peak_sigma),
                n2 = Uniform(0.01*ps.peak_counts, 5*ps.peak_counts)
            )
    f_loglike = let f_fit = f_double_gauss, ll = HistLogLike(h), interval = Interval(extrema(h.edges[1])...)
        v -> ll(x -> x in interval ? f_fit(x, v) : 0)
    end
    mle = fit_mle(f_loglike, pseudo_prior; uncertainty, covariance = :zeros_nonfinite)
    v_ml = mle.v_ml
    @debug "Best fit values" v_ml mle.v_ml_err

    result = if isnothing(mle.covmat)
        v_ml
    else
        g = binned_gof(f_double_gauss, h, v_ml; statistic = :pearson)
        merge(NamedTuple{keys(v_ml)}([measurement(v_ml[k], mle.v_ml_err[k]) for k in keys(v_ml)]...),
              (gof = (pvalue = g.pvalue, chi2 = g.chi2, dof = g.dof, covmat = mle.covmat, residuals = g.residuals, residuals_norm = g.residuals_norm, bin_centers = g.bin_centers),))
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
