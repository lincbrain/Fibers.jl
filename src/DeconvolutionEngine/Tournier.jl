"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Tournier

using ..Sphere
using ..Response
using ..CSD
using ..Lobes
using ..LoadDWI
using ..Mask
using ..DeconvolutionEngine: DECONVOLUTION_ENGINE_LOGGING
using JLD
using NIfTI



"""
Run tournier response function estimation

# Parameters
- `nii_file::String`: path to .nii.gz file that contains the diffusion_signals
- `bvals_file::String`: path to .bvals file containing the b value for each direction
- `bvecs::String`: path to .bvecs file containing all directions sampled
- `T::AbstractFloat`: type of float you want to run calculations in
- `arg_lmax::Int`: the lmax of the response function to return

# Returns
- `Vector{T}`: response function
"""
function tournier(dwi_file::String, bval_file::String, bvecs_file::String; T::Union{Type{Float32},Type{Float64}}=Float32, arg_lmax::Int=10)
    diffusion_dirs, diffusion_signals, bval_shell, affine =
        LoadDWI.load_single_shell_dwi(dwi_file, bval_file, bvecs_file, T=T)

    return @time tournier(diffusion_dirs, diffusion_signals, arg_lmax)

end

"""
Run tournier response function estimation

This code is heavily inspired by MRtrix's tournier pipeline    

# Parameters
- `diffusion_dirs::Matrix{T}`: the directions of signals
- `diffusion_signals::Array{T,4}`: the diffusion signals
- `arg_lmax::Int`: the lmax of the response function to return

# Returns
- `Vector{T}`: response function
"""
function tournier(diffusion_dirs::Matrix{T}, diffusion_signals::Array{T,4}, arg_lmax::Int=10) where {T<:Union{Float32,Float64}}
    diffusion_dirs = Sphere.cartesian2spherical(diffusion_dirs)
    rf::Vector{T} = [1.0, -1.0, 1.0]
    mask = Mask.get_mask(diffusion_signals)
    ni_out = NIVolume(Int.(mask))

    NIfTI.niwrite("mask_jl.nii.gz", ni_out)

    original_mask = mask
    lmax = 4

    for i in 1:10
        if DECONVOLUTION_ENGINE_LOGGING
            println("iteration ", i)
            println("CSD start")
        end
        out = CSD.dwi2fod(rf, diffusion_signals, diffusion_dirs, mask)

        DECONVOLUTION_ENGINE_LOGGING && println("lobes start")

        out_dir, out_ratio = Lobes.get_all_lobes(out, mask)

        indices_flat = partialsortperm(vec(out_ratio), 1:300, rev=true)

        mask_flat = falses(length(vec(out_ratio)))
        mask_flat[indices_flat] .= true

        mask_lobes = reshape(mask_flat, size(out_ratio))
        DECONVOLUTION_ENGINE_LOGGING && println("response calculation start")
        if T != Float64
            println("warning: amp2response calculations not on Float64 can be very inaccurate. converting to Float64 for this step")
            rf = Response.amp2response(Float64.(diffusion_signals), mask_lobes, Float64.(diffusion_dirs), Float64.(out_dir), lmax)
        else
            rf = Response.amp2response(diffusion_signals, mask_lobes, diffusion_dirs, out_dir, lmax)
        end
        indices_flat = partialsortperm(vec(out_ratio), 1:3000, rev=true)

        mask_flat = falses(length(vec(out_ratio)))
        mask_flat[indices_flat] .= true

        mask = reshape(mask_flat, size(out_ratio))
        mask .= Mask.dilate(mask)
        mask .= mask .& original_mask
        DECONVOLUTION_ENGINE_LOGGING && println(rf)
        lmax = arg_lmax
    end
    return rf
end
end