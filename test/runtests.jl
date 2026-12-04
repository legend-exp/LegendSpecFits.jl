# This file is a part of LegendSpecFits.jl, licensed under the MIT License (MIT).

import Test

Test.@testset "Package LegendSpecFits" begin
    include("test_aqua.jl")
    include("test_fitting_api.jl")
    include("test_filter_optimization.jl")
    include("test_likelihoods.jl")
    include("test_fit_core.jl")
    include("test_filter_optimization_objective.jl")
    include("test_specfit.jl")
    include("test_gof.jl")
    include("test_fit_chisq.jl")
    include("test_singlefit.jl")
    include("test_cuts.jl")
    include("test_calibration.jl")
    include("test_docs.jl")
    include("test_lq.jl")
    include("test_aoe.jl")
    include("test_survival_fractions.jl")
    include("test_simplecal.jl")
    include("test_sipm.jl")
    include("test_pmtfit.jl")
    isempty(Test.detect_ambiguities(LegendSpecFits))
end # testset
