module LoadDWI

using NIfTI
using LinearAlgebra
using DelimitedFiles
using Statistics

"""
Loads the largest shell value from files

# Parameters
- `nii_file::String`: path to .nii.gz file that contains the diffusion_signals
- `bvals_file::String`: path to .bvals file containing the b value for each direction
- `bvecs::String`: path to .bvecs file containing all directions sampled

# Returns
- `Matrix{T}`: extracted directions
- `Vector{T, 4}`: diffusion signals
- `T`: the b_value of the shell that was extracted
- `Matrix{T}`: the affine matrix found in nii_file
"""

function load_single_shell_dwi(
    nii_file::String,
    bvals_file::String,
    bvecs_file::String;
    T::Union{Type{Float32},Type{Float64}}=Float32
)
    # Load NIfTI
    nii = niread(nii_file)
    affine = getaffine(nii)
    R = affine[1:3, 1:3]
    diffusion_signals = T.(nii.raw)

    # Load bvals and bvecs
    bvals = vec(readdlm(bvals_file))
    bvecs::Matrix{T} = T.(readdlm(bvecs_file))

    # Ensure bvecs is 3 x N
    if size(bvecs, 1) != 3
        bvecs = transpose(bvecs)
    end

    bvecs = R * bvecs

    # Normalize gradient directions
    diffusion_dirs_norm = zeros(T, size(bvecs))
    for i in axes(bvecs, 2)
        n = norm(bvecs[:, i])
        diffusion_dirs_norm[:, i] .= n > 0 ? bvecs[:, i] / n : 0.0
    end
    b_val = maximum(bvals)

    b_value_mask = b_val .== bvals
    diffusion_signals = diffusion_signals[:, :, :, b_value_mask]
    diffusion_dirs::Matrix{T} = diffusion_dirs_norm[:, b_value_mask]

    ndirs = size(diffusion_dirs, 2)
    #lmax_data = 2 * floor(Int, sqrt(ndirs) - 1)
    #lmax_data = max(lmax_data, 0)

    return collect(diffusion_dirs'), diffusion_signals, b_val, affine
end

"""
Loads multi-shell values from files

# Parameters
- `nii_file::String`: path to .nii.gz file that contains the diffusion_signals
- `bvals_file::String`: path to .bvals file containing the b value for each direction
- `bvecs::String`: path to .bvecs file containing all directions sampled
- `T::Type`: Type of float you want the results in

# Returns
- `Matrix{T}`: extracted directions
- `Vector{T, 4}`: diffusion signals
- `T`: the b_value of the shell that was extracted
- `Matrix{T}`: the affine matrix found in nii_file
"""
function load_multi_shell_dwi(
    nii_file::String,
    bvals_file::String,
    bvecs_file::String;
    T::Union{Type{Float32},Type{Float64}}=Float32
)
    # Load NIfTI
    nii = niread(nii_file)
    affine = getaffine(nii)
    R = T.(affine[1:3, 1:3])
    diffusion_signals = T.(nii.raw)

    # Load bvals and bvecs
    bvals::Vector{T} = vec(readdlm(bvals_file))
    bvecs::Matrix{T} = T.(readdlm(bvecs_file))

    # Ensure bvecs is 3 x N
    if size(bvecs, 1) != 3
        bvecs = transpose(bvecs)
    end

    bvecs = R * bvecs

    # Normalize gradient directions
    diffusion_dirs_norm = zeros(T, size(bvecs))
    for i in axes(bvecs, 2)
        n = norm(bvecs[:, i])
        diffusion_dirs_norm[:, i] .= n > 0 ? bvecs[:, i] / n : 0.0
    end

    return collect(diffusion_dirs_norm'), T.(diffusion_signals), bvals, affine
end
end