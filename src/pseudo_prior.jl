# Empirical value:
const _almost_zero = 1e-7

# Fit parameters of the gamma peak models of `get_th228_fit_functions`, in the order of the fit results.
const gamma_model_pars = (
    gamma_def           = (:μ, :σ, :n, :skew_fraction, :skew_width, :background, :step_amplitude),
    gamma_bckFlat       = (:μ, :σ, :n, :skew_fraction, :skew_width, :background),
    gamma_tails         = (:μ, :σ, :n, :skew_fraction, :skew_width, :background, :step_amplitude, :skew_fraction_highE, :skew_width_highE),
    gamma_tails_bckFlat = (:μ, :σ, :n, :skew_fraction, :skew_width, :background, :skew_fraction_highE, :skew_width_highE),
    gamma_bckSlope      = (:μ, :σ, :n, :skew_fraction, :skew_width, :background, :step_amplitude, :background_slope),
    gamma_bckExp        = (:μ, :σ, :n, :skew_fraction, :skew_width, :background, :step_amplitude, :background_exp),
    gamma_minimal       = (:μ, :σ, :n, :background),
)
gamma_model_pars_of(fit_func::Symbol) = get(() -> throw(ArgumentError("Unknown fit function: $fit_func")), gamma_model_pars, fit_func)

function get_standard_pseudo_prior(h::Histogram, ps::NamedTuple{(:peak_pos, :peak_fwhm, :peak_sigma, :peak_counts, :bin_width, :mean_background, :mean_background_step, :mean_background_std), NTuple{8, T}}, fit_func::Symbol; low_e_tail::Bool=true, fixed_position::Bool=false) where T<:Real
    # base priors common with all functions
    window_left = ps.peak_pos - minimum(h.edges[1])
    window_right = maximum(h.edges[1]) - ps.peak_pos
    step_median = max(ps.mean_background_step, ps.mean_background_std)
    # base priors common with all functions
    pprior_base = NamedTupleDist(
            μ = ifelse(fixed_position, ConstValueDist(ps.peak_pos), Normal(ps.peak_pos, 0.2*ps.peak_sigma)),
            σ = weibull_from_mx(ps.peak_sigma, 1.5*ps.peak_sigma),
            n = weibull_from_mx(ps.peak_counts, 1.5*ps.peak_counts),
            skew_fraction = ifelse(low_e_tail, truncated(weibull_from_mx(0.002, 0.008), _almost_zero, 0.5), ConstValueDist(0.0)),
            skew_width = ifelse(low_e_tail, weibull_from_mx(ps.peak_sigma/ps.peak_pos, 1.2*ps.peak_sigma/ps.peak_pos), ConstValueDist(1.0)),
            background = weibull_from_mx(ps.mean_background, ps.mean_background + 5*ps.mean_background_std),
            step_amplitude = weibull_from_mx(step_median, step_median + 5*ps.mean_background_std),
            skew_fraction_highE = ifelse(low_e_tail, truncated(weibull_from_mx(0.002, 0.008), _almost_zero, 0.1), ConstValueDist(0.0)),
            skew_width_highE = ifelse(low_e_tail, weibull_from_mx(ps.peak_sigma/ps.peak_pos, 1.2*ps.peak_sigma/ps.peak_pos), ConstValueDist(1.0)),
            background_slope = ifelse(ps.mean_background < 5, ConstValueDist(0), truncated(Normal(0, 0.1*ps.mean_background_std / (window_left + window_right)), - ps.mean_background / window_right, 0)),
            background_exp = weibull_from_mx(3e-2, 5e-2)
        )
    
    # the priors of the parameters of the fit function
    NamedTupleDist(; (p => getproperty(pprior_base, p) for p in gamma_model_pars_of(fit_func))...)
end

function get_pseudo_prior(h::Histogram, ps::NamedTuple{(:peak_pos, :peak_fwhm, :peak_sigma, :peak_counts, :bin_width, :mean_background, :mean_background_step, :mean_background_std), NTuple{8, T}}, fit_func::Symbol; pseudo_prior::NamedTupleDist=NamedTupleDist(empty = true), kwargs...) where T<:Real
    standard_pseudo_prior = get_standard_pseudo_prior(h, ps, fit_func; kwargs...)
    # use standard priors in case of no overwrites given
    if !(:empty in keys(pseudo_prior))
        # check if input overwrite prior has the same fields as the standard prior set
        @assert all(f -> f in keys(standard_pseudo_prior), keys(pseudo_prior)) "Pseudo priors can only have $(keys(standard_pseudo_prior)) as fields."
        # replace standard priors with overwrites
        merge(standard_pseudo_prior, pseudo_prior)
    else
        # take standard priors as pseudo priors with overwrites
        standard_pseudo_prior
    end
end


function get_subpeaks_pseudo_prior(h_survived::Histogram, h_cut::Histogram, ps::NamedTuple, fit_func::Symbol; 
                        pseudo_prior::NamedTupleDist=NamedTupleDist(empty = true), low_e_tail::Bool=true, 
                        fix_σ::Bool=true, fix_skew_fraction::Bool=true, fix_skew_width::Bool=true)
    
    # get standard pseudo priors for both histograms
    standard_pseudo_prior_cut = get_standard_pseudo_prior(h_cut, estimate_single_peak_stats_th228(h_cut), fit_func; low_e_tail=low_e_tail)
    standard_pseudo_prior_survived = get_standard_pseudo_prior(h_survived, estimate_single_peak_stats_th228(h_survived), fit_func; low_e_tail=low_e_tail)
    
    # create standard prior
    standard_pseudo_prior = merge(
            NamedTupleDist(
                μ = ConstValueDist(mvalue(ps.μ)),
                n = ConstValueDist(mvalue(ps.n)),
                background = ConstValueDist(mvalue(ps.background)),
                
                sf = Uniform(0,1), # signal survival fraction
                bsf = Uniform(0,1), # background survival fraction

                σ_survived = ifelse(fix_σ, ConstValueDist(mvalue(ps.σ)), weibull_from_mx(mvalue(ps.σ), 1.5*mvalue(ps.σ))),
                σ_cut = ifelse(fix_σ, ConstValueDist(mvalue(ps.σ)), weibull_from_mx(mvalue(ps.σ), 1.5*mvalue(ps.σ))),
            ),

            if haskey(ps, :skew_fraction) && haskey(ps, :skew_width)
                NamedTupleDist(
                    skew_fraction_survived = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.skew_fraction)), standard_pseudo_prior_survived.skew_fraction),
                    skew_fraction_cut = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.skew_fraction)), standard_pseudo_prior_cut.skew_fraction),
                    skew_width_survived = ifelse(fix_skew_width, mvalue(ps.skew_width), standard_pseudo_prior_survived.skew_width),
                    skew_width_cut = ifelse(fix_skew_width, mvalue(ps.skew_width), standard_pseudo_prior_cut.skew_width),
                )
            else
                NamedTupleDist(
                    μ = ConstValueDist(mvalue(ps.μ)),
                )
            end,

            if haskey(ps, :step_amplitude)
                NamedTupleDist(
                    step_amplitude = ConstValueDist(mvalue(ps.step_amplitude)),
                    sasf = Uniform(0,1), # step amplitude survival fraction
                )
            else
                NamedTupleDist(
                    μ = ConstValueDist(mvalue(ps.μ)),
                )
            end,

            if haskey(ps, :skew_fraction_highE) && haskey(ps, :skew_width_highE)
                NamedTupleDist(
                    skew_fraction_highE_survived = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.skew_fraction_highE)), standard_pseudo_prior_survived.skew_fraction_highE),
                    skew_fraction_highE_cut = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.skew_fraction_highE)), standard_pseudo_prior_cut.skew_fraction_highE),
                    skew_width_highE_survived = ifelse(fix_skew_width, mvalue(ps.skew_width_highE), standard_pseudo_prior_survived.skew_width_highE),
                    skew_width_highE_cut = ifelse(fix_skew_width, mvalue(ps.skew_width_highE), standard_pseudo_prior_cut.skew_width_highE),
                )
            else
                NamedTupleDist(
                    μ = ConstValueDist(mvalue(ps.μ)),
                )
            end,

            if haskey(ps, :background_slope)
                NamedTupleDist(
                    background_slope_survived = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.background_slope)), standard_pseudo_prior_survived.background_slope),
                    background_slope_cut = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.background_slope)), standard_pseudo_prior_cut.background_slope)
                )
            else
                NamedTupleDist(
                    μ = ConstValueDist(mvalue(ps.μ)),
                )
            end,

            if haskey(ps, :background_exp)
                NamedTupleDist(
                    background_exp_survived = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.background_exp)), standard_pseudo_prior_survived.background_exp),
                    background_exp_cut = ifelse(fix_skew_fraction, ConstValueDist(mvalue(ps.background_exp)), standard_pseudo_prior_survived.background_exp),
                )
            else
                NamedTupleDist(
                    μ = ConstValueDist(mvalue(ps.μ)),
                )
            end
    )

    # use standard priors in case of no overwrites given
    if !(:empty in keys(pseudo_prior))
        # check if input overwrite prior has the same fields as the standard prior set
        @assert all(f -> f in keys(standard_pseudo_prior), keys(pseudo_prior)) "Pseudo priors can only have $(keys(standard_pseudo_prior)) as fields."
        # replace standard priors with overwrites
        merge(standard_pseudo_prior, pseudo_prior)
    else
        # take standard priors as pseudo priors with overwrites
        standard_pseudo_prior
    end
end


"""
    get_subpeaks_v_ml(v::NamedTuple, fit_func::Symbol)

Parameters of the survived and of the cut histogram from the parameters `v` of the fit of
[`fit_subpeaks_th228`](@ref): the position `μ` is shared, the counts `n`, `background` and
`step_amplitude` are split by the survival fractions `sf`, `bsf` and `sasf`, and every other
parameter `p` of `fit_func` has its own values `p_survived` and `p_cut`.
"""
get_subpeaks_v_ml(v::NamedTuple, fit_func::Symbol) = split_subpeaks(v, Val(gamma_model_pars_of(fit_func)))

# Expression of the parameter `p` of the survived (`part = :survived`) or the cut (`:cut`) histogram in `get_subpeaks_v_ml`.
function subpeak_par_expr(p::Symbol, part::Symbol)
    fractions = (n = :sf, background = :bsf, step_amplitude = :sasf)
    p == :μ && return :(v.μ)
    haskey(fractions, p) || return :(v.$(Symbol(p, :_, part)))
    part == :survived ? :(v.$p * v.$(fractions[p])) : :(v.$p * (1 - v.$(fractions[p])))
end
subpeak_part_expr(pars::Tuple, part::Symbol) = :(NamedTuple{$pars}(($(map(p -> subpeak_par_expr(p, part), pars)...),)))

# The mapping of `get_subpeaks_v_ml` for the parameters `pars`, generated so that the likelihood stays type-stable.
@generated split_subpeaks(v::NamedTuple, ::Val{pars}) where pars = :(($(subpeak_part_expr(pars, :survived)), $(subpeak_part_expr(pars, :cut))))
