module DeconvolutionEngine

DECONVOLUTION_ENGINE_LOGGING = true
include("Legendre.jl")
include("ZSH.jl")
include("SH.jl")
include("Predefined.jl")
include("Sphere.jl")
include("Segmenter.jl")
include("OptimalThreshold.jl")
include("ConstrainedLeastSquares.jl")
include("NonLinearCLS.jl")
include("Amp2response.jl")
include("MSMT_CSD.jl")
include("CSD.jl")
include("LoadDWI.jl")
include("DWIBrainMask.jl")
include("Dhollander.jl")
include("Tournier.jl")
end