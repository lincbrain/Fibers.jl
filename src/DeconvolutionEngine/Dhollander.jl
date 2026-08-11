"""All of the code in this file is heavily inspired by a combination of MRtrix's c++ implementation and doi: 10.1002/hbm.25241"""
module Dhollander

using ..Sphere
using ..Response
using ..MSMT_CSD
using ..Lobes
using ..SH
using ..LoadDWI
using ..Mask
using ..ZSH
using ..Threshold
using ..Predefined
using ..NonLinearCLS
using ..DeconvolutionEngine: DECONVOLUTION_ENGINE_LOGGING

using JLD
using NIfTI
using Statistics
using LinearAlgebra
using StaticArrays
using Base.Threads

maxit = 2

"""
Build the B-matrix for DTI fitting from gradient directions and b-values.

# Arguments
- `diffusion_dirs::Matrix{T}`: diffusion directions in cartesian coordinates.
- `b_values::Vector{T}`: b-value for each direction.

# Returns
- `Matrix{T}`: B-matrix with columns `[Dxx, Dyy, Dzz, 2Dxy, 2Dxz, 2Dyz, -1]`.
"""
function grad2bmatrix(diffusion_dirs::Matrix{T}, b_values::Vector{T}) where {T<:Union{Float32,Float64}}
    bmat = zeros(T, (size(diffusion_dirs, 1), 7))
    for i in 1:size(diffusion_dirs, 1)
        bmat[i, 1] = b_values[i] * diffusion_dirs[i, 1] * diffusion_dirs[i, 1]
        bmat[i, 2] = b_values[i] * diffusion_dirs[i, 2] * diffusion_dirs[i, 2]
        bmat[i, 3] = b_values[i] * diffusion_dirs[i, 3] * diffusion_dirs[i, 3]
        bmat[i, 4] = b_values[i] * diffusion_dirs[i, 1] * diffusion_dirs[i, 2] * 2
        bmat[i, 5] = b_values[i] * diffusion_dirs[i, 1] * diffusion_dirs[i, 3] * 2
        bmat[i, 6] = b_values[i] * diffusion_dirs[i, 2] * diffusion_dirs[i, 3] * 2
        bmat[i, 7] = -1.0
    end
    return bmat
end

"""
Fit a diffusion tensor per voxel using iteratively reweighted least squares.

# Arguments
- `dwi_values::AbstractArray{T,4}`: DWI signal array of shape `(X, Y, Z, V)`.
- `mask::AbstractArray{Bool,3}`: voxel mask of shape `(X, Y, Z)`.
- `B::AbstractMatrix{T}`: B-matrix of shape `(V, 7)`.

# Returns
- `Array{T,4}`: tensor parameters of shape `(X, Y, Z, 6)` — `[D11, D22, D33, D12, D13, D23]`.
"""
function dwi2tensor(dwi_values::AbstractArray{T,4}, mask::AbstractArray{Bool,3}, B::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    X, Y, Z = size(mask)
    V, P = size(B)

    @assert P == 7 "Expected 7 parameters (D11,D22,D33,D12,D13,D23,logS0)."
    @assert size(dwi_values, 4) == V "4th dim of dwi_values must equal number of rows in B (volumes)."

    out = zeros(T, X, Y, Z, 6)

    @threads for x in 1:X
        p = zeros(T, P)         # parameter vector
        w = ones(T, V)          # weights (signal magnitude)
        y = zeros(T, V)         # data vector: -log(S)
        w2 = zeros(T, V)        # w.^2
        WB = similar(B, T)      # row-scaled B (W^2 * B)
        work = zeros(T, P, P)   # normal matrix B' * diag(w.^2) * B
        rhs = zeros(T, P)       # right-hand side B' * diag(w.^2) * y

        for yidx in 1:Y, z in 1:Z
            if !mask[x, yidx, z]
                continue
            end
            small_intensity = maximum(dwi_values[x, yidx, z, :]) * 1.0e-6

            @inbounds for v in 1:V
                s = dwi_values[x, yidx, z, v]
                s = s > small_intensity ? s : small_intensity
                w[v] = s
                y[v] = -log(s)
            end

            for it in 0:maxit
                @inbounds @fastmath for v in 1:V
                    w2[v] = w[v] * w[v]
                end

                @inbounds for v in 1:V
                    @views WB[v, :] .= B[v, :] .* w2[v]
                end

                work .= 0
                mul!(work, B', WB)
                @inbounds @views rhs .= B' * (w2 .* y)

                F = cholesky(Symmetric(work, :L))
                p .= F \ rhs

                if it < maxit
                    @inbounds @fastmath for v in 1:V
                        w[v] = exp(-dot(B[v, :], p))
                        if w[v] < 1e-6
                            w[v] = 1e-6
                        end
                    end
                end
            end

            @inbounds out[x, yidx, z, :] .= p[1:6]
        end
    end

    return out
end

"""
Compute the mean signal per unique b-value shell for each voxel.

# Arguments
- `dwi_values::AbstractArray{T,4}`: DWI signal array of shape `(X, Y, Z, V)`.
- `b_vals::Vector{T}`: b-value for each volume.
- `mask::BitArray{3}`: voxel mask of shape `(X, Y, Z)`.

# Returns
- `Array{T,4}`: mean signal per shell of shape `(X, Y, Z, S)`.
- `Vector{T}`: sorted unique b-values of length `S`.
"""
function get_mean_b(dwi_values::AbstractArray{T,4}, b_vals::Vector{T}, mask::BitArray{3}) where {T<:Union{Float32,Float64}}
    b_value_tolerance = 0.1
    b_list = T[]
    for i in eachindex(b_vals)
        b_value = b_vals[i]
        found = false
        for b in eachindex(b_list)
            if abs(b_value - b_list[b]) < b_value_tolerance
                found = true
                break
            end
        end
        if !found
            push!(b_list, b_value)
        end
    end
    sort!(b_list)
    X, Y, Z, _ = size(dwi_values)
    ret = zeros(T, (X, Y, Z, length(b_list)))
    for b in eachindex(b_list)
        bval = b_list[b]
        b_indices = abs.(b_vals .- bval) .< b_value_tolerance
        for x in 1:X
            for y in 1:Y
                for z in 1:Z
                    if mask[x, y, z]
                        ret[x, y, z, b] = Statistics.mean(max.(dwi_values[x, y, z, b_indices], zero(T)))
                    end
                end
            end
        end
    end
    return ret, b_list
end

"""
Estimate a non-spherical (axially symmetric) response function from a set of voxels.

The implementation is inspired by doi: 10.1002/hbm.25241.

# Arguments
- `diffusion_signals::Array{T,4}`: DWI signal array of shape `(X, Y, Z, V)`.
- `mask::BitArray{3}`: voxel mask selecting the tissue class.
- `vectors::Array{T,4}`: principal eigenvectors of shape `(X, Y, Z, 3)`.
- `diffusion_dirs::Matrix{T}`: gradient directions of shape `(V, 3)`.
- `bvals::Vector{T}`: b-value for each volume.
- `b_list::Vector{T}`: sorted unique b-values.
- `l_max::Int`: maximum SH order for the response (`0` for isotropic).

# Returns
- `Vector`: response coefficients per shell.
"""
function non_spherical_response(diffusion_signals::Array{T,4}, mask::BitArray{3}, vectors::Array{T,4}, diffusion_dirs::Matrix{T}, bvals::Vector{T}, b_list::Vector{T}, l_max::Int) where {T<:Union{Float32,Float64}}
    b_vecs = Matrix{T}(undef, 0, 3)
    b_vals = T[]
    signal_vec = T[]

    X, Y, Z = size(mask)

    for x in 1:X
        for y in 1:Y
            for z in 1:Z
                if mask[x, y, z]
                    min_vector = vectors[x, y, z, :]
                    rotation_matrix = Response.generate_rotation_matrix(min_vector)
                    b_vecs = vcat(b_vecs, (rotation_matrix * diffusion_dirs')')
                    b_vals = vcat(b_vals, bvals)
                    signal_vec = vcat(signal_vec, diffusion_signals[x, y, z, :])
                end
            end
        end
    end

    params = NonLinearCLS.nonLinearCLS(signal_vec, b_vals, b_vecs, isotropic=l_max == 0)
    num_angles = l_max == 0 ? 0 : 90
    els = [i * pi / 180 for i in 0:num_angles]
    new_vecs = zeros(T, (num_angles + 1, 2))
    new_vecs[:, 2] = els
    new_vecs = Sphere.spherical2cartesian(new_vecs)

    responses = []
    for b in eachindex(b_list)
        amps = [NonLinearCLS.run_props(params, new_vecs[i, :], b_list[b]) for i in 1:size(new_vecs, 1)]
        dwis = zeros(T, (1, 1, 1, num_angles + 1))
        dwis[1, 1, 1, :] = amps
        dir = zeros(T, (1, 1, 1, 3))
        dir[3] = 1.0
        if b_list[b] <= 0.1
            res = zeros(T, ZSH.NforL(l_max))
            res[1] = Response.amp2response(dwis, trues((1, 1, 1)), new_vecs, dir, 0)[1]
            push!(responses, res)
        else
            push!(responses, Response.amp2response(dwis, trues((1, 1, 1)), new_vecs, dir, l_max))
        end
    end
    return responses
end

"""
Estimate white matter, gray matter, and CSF response functions using the Dhollander algorithm.

# Arguments
- `diffusion_dirs::Matrix{T}`: gradient directions of shape `(V, 3)`.
- `diffusion_signals::Array{T,4}`: DWI signal array of shape `(X, Y, Z, V)`.
- `bvals::Array{T}`: b-value for each volume.
- `mask::Union{BitArray{3},Nothing}`: brain mask; computed automatically if `nothing`.
- `arg_lmax::Int`: maximum SH order for the WM response.
- `spherical::Bool`: if true uses a spherical response model, otherwise axially symmetric.

# Returns
- `Matrix{T}`: WM response coefficients.
- `Matrix{T}`: GM response coefficients.
- `Matrix{T}`: CSF response coefficients.
"""
function dhollander(diffusion_dirs::Matrix{T}, diffusion_signals::Array{T,4}, bvals::Array{T}; mask::Union{BitArray{3},Nothing}=nothing, arg_lmax::Int=10, spherical::Bool=true) where {T<:Union{Float32,Float64}}
    X, Y, Z, _ = size(diffusion_signals)
    if isnothing(mask)
        mask = Mask.get_mask(diffusion_signals, bvals)
    end
    eroded_mask = Mask.erode(mask, npass=3)

    DECONVOLUTION_ENGINE_LOGGING && println("calculating basic values")
    mean_bs, b_list = get_mean_b(diffusion_signals, bvals, eroded_mask)
    b_length = [length(bvals[bvals .== i]) for i in b_list]

    sdm = zeros(T, (X, Y, Z, length(b_list) - 1))
    sdm_avg = zeros(T, (X, Y, Z))
    bmatrix = grad2bmatrix(diffusion_dirs, bvals)

    DECONVOLUTION_ENGINE_LOGGING && println("calculating sdm")
    for x in 1:X
        for y in 1:Y
            for z in 1:Z
                if eroded_mask[x, y, z]
                    v = view(mean_bs, x, y, z, :)
                    eroded_mask[x, y, z] = all(isfinite, v) && all(>(zero(T)), v)
                    if eroded_mask[x, y, z]
                        sum = 0
                        weights = 0
                        for b in 2:length(b_list)
                            sdm[x, y, z, b-1] = log(mean_bs[x, y, z, 1] / mean_bs[x, y, z, b])
                            sum += sdm[x, y, z, b-1] * b_length[b]
                            weights += b_length[b]
                        end
                        avg = min(sum / weights, 10.0)
                        eroded_mask[x, y, z] = avg >= zero(T) && isfinite(avg)
                        if eroded_mask[x, y, z]
                            sdm_avg[x, y, z] = avg
                        end
                    end
                end
            end
        end
    end

    DECONVOLUTION_ENGINE_LOGGING && println("calculating tensors")
    tensors = dwi2tensor(diffusion_signals, eroded_mask, bmatrix)

    DECONVOLUTION_ENGINE_LOGGING && println("calculating eigenvectors")
    vectors = zeros(T, (X, Y, Z, 3))
    MD = zeros(T, (X, Y, Z))
    @threads for x in 1:X
        for y in 1:Y
            for z in 1:Z
                if eroded_mask[x, y, z]
                    t = @view tensors[x, y, z, :]
                    mat = @SMatrix [t[1] t[4] t[5];
                        t[4] t[2] t[6];
                        t[5] t[6] t[3]]
                    E = eigen(Symmetric(mat))
                    v1 = E.vectors[:, argmax(E.values)]
                    MD[x, y, z] = sum(E.values) / 3
                    vectors[x, y, z, :] .= v1
                end
            end
        end
    end

    DECONVOLUTION_ENGINE_LOGGING && println("calculating FA")
    fa = zeros(T, (X, Y, Z))
    @threads for x in 1:X
        for y in 1:Y
            for z in 1:Z
                if eroded_mask[x, y, z]
                    trace = Statistics.mean(tensors[x, y, z, 1:3])
                    a = tensors[x, y, z, 1:3] .- trace
                    trace = sum(tensors[x, y, z, 1:3] .* tensors[x, y, z, 1:3]) + 2.0 * sum(tensors[x, y, z, 4:6] .* tensors[x, y, z, 4:6])
                    fa[x, y, z] = trace == 0 ? zero(T) : sqrt(1.5 * (sum(a .* a) + 2.0 * sum(tensors[x, y, z, 4:6] .* tensors[x, y, z, 4:6])) / trace)
                end
            end
        end
    end

    DECONVOLUTION_ENGINE_LOGGING && println("calculating crude masks")
    crude_wm = eroded_mask .& (fa .> 0.2)
    crude_nonwm = eroded_mask .& .!crude_wm

    med_sdm = median(sdm_avg[crude_nonwm])
    threshold = Threshold.estimate_optimal_threshold((sdm_avg .- med_sdm), crude_nonwm) + med_sdm
    crude_csf = crude_nonwm .& (sdm_avg .> threshold)
    crude_gm = crude_nonwm .& .!crude_csf

    DECONVOLUTION_ENGINE_LOGGING && println("refining wm")
    crude_wm_median = median(sdm_avg[crude_wm])
    crude_wm_mad = median(abs.(sdm_avg .- crude_wm_median)[crude_wm])
    threshold = crude_wm_median + (1.4826 * crude_wm_mad * 2.0)
    crude_wm_outliers = crude_wm .& (sdm_avg .> threshold)
    refined_wm = crude_wm .& .!crude_wm_outliers

    DECONVOLUTION_ENGINE_LOGGING && println("refining gm")
    crude_gm_median = median(sdm_avg[crude_gm])
    crude_gm_tophalf = crude_gm .& (sdm_avg .> crude_gm_median)
    tophalf_gm_threshold = Threshold.estimate_optimal_threshold((sdm_avg .- crude_gm_median), crude_gm_tophalf) + crude_gm_median
    crude_gm_bothalf = crude_gm .& (sdm_avg .<= crude_gm_median)
    bothalf_gm_threshold = -Threshold.estimate_optimal_threshold((crude_gm_median .- sdm_avg), crude_gm_bothalf) + crude_gm_median
    refined_gm = crude_gm .& (sdm_avg .<= tophalf_gm_threshold) .& (sdm_avg .>= bothalf_gm_threshold)

    DECONVOLUTION_ENGINE_LOGGING && println("refining csf")
    crude_csf_min = minimum(sdm_avg[crude_csf])
    recovered_csf = crude_csf .| (crude_wm_outliers .& (sdm_avg .> crude_csf_min))
    csf_threshold = Threshold.estimate_optimal_threshold((sdm_avg .- crude_csf_min), recovered_csf) + crude_csf_min
    refined_csf = recovered_csf .& (sdm_avg .> csf_threshold)

    DECONVOLUTION_ENGINE_LOGGING && println("csf response")
    csf_voxels_number = Int(floor(length(sdm_avg[refined_csf]) * T(0.10)))
    sdm_csf = zeros(T, size(refined_csf))
    sdm_csf[refined_csf] .= sdm_avg[refined_csf]
    indices_flat = partialsortperm(vec(sdm_csf), 1:csf_voxels_number, rev=true)
    mask_flat = falses(length(vec(sdm_avg)))
    mask_flat[indices_flat] .= true
    csf_voxels = reshape(mask_flat, size(sdm_avg))

    csf_responses = []
    if spherical
        for b in b_list
            b_mask = bvals .== b
            push!(csf_responses, amp2response(diffusion_signals[:, :, :, b_mask], csf_voxels, diffusion_dirs[b_mask, :], vectors, 0))
        end
    else
        csf_responses = non_spherical_response(diffusion_signals, csf_voxels, vectors, diffusion_dirs, bvals, b_list, 0)
    end
    csf_responses = stack(csf_responses, dims=1)

    DECONVOLUTION_ENGINE_LOGGING && println("gm response")
    gm_voxels_number = Int(floor(length(sdm_avg[refined_gm]) * T(0.02)))
    gm_refined_med = median(sdm_avg[refined_gm])
    sdm_gm = zeros(T, size(sdm_avg))
    sdm_gm[refined_gm] .= abs.(sdm_avg .- gm_refined_med)[refined_gm]
    sdm_gm[.!refined_gm] .= Inf64
    indices_flat = partialsortperm(vec(sdm_gm), 1:gm_voxels_number)
    mask_flat = falses(length(vec(sdm_avg)))
    mask_flat[indices_flat] .= true
    gm_voxels = reshape(mask_flat, size(sdm_avg))

    gm_responses = []
    if spherical
        for b in b_list
            b_mask = bvals .== b
            push!(gm_responses, amp2response(diffusion_signals[:, :, :, b_mask], gm_voxels, diffusion_dirs[b_mask, :], vectors, 0))
        end
    else
        gm_responses = non_spherical_response(diffusion_signals, gm_voxels, vectors, diffusion_dirs, bvals, b_list, 0)
    end
    gm_responses = stack(gm_responses, dims=1)

    DECONVOLUTION_ENGINE_LOGGING && println("wm response")
    wm_voxels_number = Int(floor(length(sdm_avg[refined_wm]) * T(0.005)))
    mean_dwis = zeros(T, (X, Y, Z))
    @threads for x in 1:X
        for y in 1:Y
            for z in 1:Z
                mean_dwis[x, y, z] = Statistics.mean(diffusion_signals[x, y, z, :])
            end
        end
    end

    refwmcoef = median(mean_dwis[refined_wm]) * T(sqrt(4π))
    responses = zeros(T, (length(b_list), 4))
    for b in eachindex(b_list)
        if abs(b_list[b]) < 0.1
            responses[b, :] .= [refwmcoef, zero(T), zero(T), zero(T)]
        else
            responses[b, :] .= [refwmcoef, -refwmcoef, refwmcoef, -refwmcoef]
        end
    end

    # First CSD pass: coarse WM selection using lmax=2
    shared = MSMT_CSD.Shared([responses, csf_responses], diffusion_dirs, bvals, lmax_cmd=[2, 0])
    out = zeros(T, X, Y, Z, SH.NforL(maximum(shared.lmax)) + 1)
    MSMT_CSD.process_volume!(shared, diffusion_signals, out, refined_wm)
    sum_out = out[:, :, :, 1] + out[:, :, :, (SH.NforL(maximum(shared.lmax))+1):(SH.NforL(maximum(shared.lmax))+1)]
    sum_out[sum_out .== zero(T)] .= 10000
    out = out[:, :, :, 1:SH.NforL(maximum(shared.lmax))]

    out_dir, out_ratio = Lobes.get_all_lobes(out, refined_wm, false)
    indices_flat = partialsortperm(vec(abs.(out_ratio ./ sum_out)), 1:(wm_voxels_number*2), rev=true)
    mask_flat = falses(length(vec(out_ratio)))
    mask_flat[indices_flat] .= true
    refined_wmsh = reshape(mask_flat, size(out_ratio))

    # Second CSD pass: refined WM selection at full lmax
    shared = MSMT_CSD.Shared([responses, csf_responses], diffusion_dirs, bvals)
    out = zeros(T, X, Y, Z, SH.NforL(maximum(shared.lmax)) + 1)
    MSMT_CSD.process_volume!(shared, diffusion_signals, out, refined_wmsh)
    sum_out = out[:, :, :, 1] + out[:, :, :, (SH.NforL(maximum(shared.lmax))+1):(SH.NforL(maximum(shared.lmax))+1)]
    sum_out[sum_out .== zero(T)] .= 10000
    out = out[:, :, :, 1:SH.NforL(maximum(shared.lmax))]
    out_dir, out_ratio = Lobes.get_all_lobes(out, refined_wmsh, false)
    indices_flat = partialsortperm(vec(abs.(out_ratio ./ sum_out)), 1:wm_voxels_number, rev=true)
    mask_flat = falses(length(vec(out_ratio)))
    mask_flat[indices_flat] .= true
    refined_wmsh = reshape(mask_flat, size(out_ratio))

    # Replace zero gradient directions with a default axis to avoid NaN in amp2response
    for i in 1:size(diffusion_dirs, 1)
        if sum(abs.(diffusion_dirs[i, :])) < T(0.1)
            diffusion_dirs[i, :] .= [zero(T), zero(T), 1.0]
        end
    end

    wm_responses = zeros(T, (length(b_list), ZSH.NforL(arg_lmax)))
    if T != Float64
        println("warning: amp2response calculations not on Float64 can be inaccurate. converting to Float64 for this step")
        diffusion_signals = Float64.(diffusion_signals)
        diffusion_dirs = Float64.(diffusion_dirs)
        vectors = Float64.(vectors)
        b_list = Float64.(b_list)
        bvals = Float64.(bvals)
    end
    if spherical
        for b in eachindex(b_list)
            b_mask = bvals .== b_list[b]
            if b_list[b] < 0.01
                wm_responses[b, 1:1] = amp2response(diffusion_signals[:, :, :, b_mask], refined_wmsh, diffusion_dirs[b_mask, :], vectors, 0)
            else
                wm_responses[b, 1:ZSH.NforL(arg_lmax)] = amp2response(diffusion_signals[:, :, :, b_mask], refined_wmsh, diffusion_dirs[b_mask, :], vectors, arg_lmax)
            end
        end
    else
        wm_responses = non_spherical_response(diffusion_signals, refined_wmsh, vectors, diffusion_dirs, bvals, b_list, 10)
        wm_responses = stack(wm_responses, dims=1)
    end

    if DECONVOLUTION_ENGINE_LOGGING
        println("wm_response: ", wm_responses)
        println("gm_response: ", gm_responses)
        println("csf_response: ", csf_responses)
    end

    return wm_responses, gm_responses, csf_responses
end

"""
Load DWI data from disk and estimate WM, GM, and CSF response functions.

# Arguments
- `nii_file::String`: path to the `.nii.gz` DWI file.
- `bvals_file::String`: path to the `.bvals` file.
- `bvecs_file::String`: path to the `.bvecs` file.
- `T::Type`: floating-point precision (`Float32` or `Float64`).
- `arg_lmax::Int`: maximum SH order for the WM response.
- `mask::Union{BitArray{3},Nothing}`: brain mask; computed automatically if `nothing`.
- `spherical::Bool`: if true uses a spherical response model, otherwise axially symmetric.

# Returns
- `Matrix{T}`: WM response coefficients.
- `Matrix{T}`: GM response coefficients.
- `Matrix{T}`: CSF response coefficients.
"""
function dhollander(nii_file::String, bvals_file::String, bvecs_file::String; T::Union{Type{Float32},Type{Float64}}=Float32, arg_lmax::Int=10, mask::Union{BitArray{3},Nothing}=nothing, spherical=true)
    diffusion_dirs, diffusion_signals, bvals, affine =
        LoadDWI.load_multi_shell_dwi(nii_file, bvals_file, bvecs_file, T=T)
    return @time dhollander(diffusion_dirs, diffusion_signals, bvals, mask=mask, arg_lmax=arg_lmax, spherical=spherical)
end

end