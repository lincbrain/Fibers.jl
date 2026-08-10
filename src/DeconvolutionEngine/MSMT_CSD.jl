"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module MSMT_CSD
using ..ZSH
using ..SH
using ..Sphere
using ..ConstrainedLeastSquares
using ..Predefined
using ..DeconvolutionEngine: DECONVOLUTION_ENGINE_LOGGING
using LinearAlgebra
using Base.Threads
using InteractiveUtils

DEFAULT_CSD_LMAX = 8
NORM_LAMBDA_MULTIPLIER = 0.0002

DEFAULT_MSMTCSD_NORM_LAMBDA = 1.0e-10
DEFAULT_MSMTCSD_NEG_LAMBDA = 1.0e-10


mutable struct Shared{T<:Union{Float32,Float64}}
    grad::Matrix{T}
    shells::Vector{Vector{Int}}
    bvals::Vector{T}
    HR_dirs::Matrix{T}
    lmax::Vector{Int}
    lmax_response::Vector{Int}
    responses::Vector{Matrix{T}}
    problem::ConstrainedLeastSquares.Problem
    solution_min_norm_regularization::T
    constraint_min_norm_regularization::T
end

"""
Assembles the shared state for multi-shell, multi-tissue CSD, including shell detection,
response alignment to `lmax`, sampling transforms, and the constrained least-squares problem.

# Parameters:
- `responses::Vector{Matrix{T}}`: Per-tissue response functions; rows = shells, columns = per-degree coefficients.
- `diffusion_dirs::Matrix{T}`: Sampling directions for the diffusion signals. If 3 columns, treated as Cartesian XYZ and converted to spherical.
- `b_values::Vector{T}`: b-values for each diffusion volume.
- `lmax_cmd::Vector{Int}`: Optional per-tissue `lmax`. If empty, inferred from each response and capped (default cap = 8).
- `b_value_tolerance::T`: Tolerance for grouping volumes into the same shell (default `T(1.0)`).

# Returns
- `Shared{T}`: A populated shared state containing geometry, transforms, aligned responses, and the optimization problem.
"""
function Shared(responses::Vector{Matrix{T}}, diffusion_dirs::Matrix{T}, b_values::Vector{T}; lmax_cmd::Vector{Int}=Int[], b_value_tolerance::T=T(1.0)) where {T<:Union{Float32,Float64}}

    responses = copy(responses)
    bvals = T[]
    shells::Vector{Vector{Int}} = []
    lmax_response::Vector{Int} = []
    for i in responses
        push!(lmax_response, ZSH.LforN(size(i, 2)))
    end


    for i in 1:length(b_values)
        b_value = b_values[i]
        found = false
        for b in eachindex(bvals)
            if abs(b_value - bvals[b]) < b_value_tolerance
                push!(shells[b], i)
                found = true
                break
            end
        end
        if !found
            push!(bvals, b_value)
            push!(shells, [i])
        end
    end

    if isempty(lmax_cmd)
        lmax = [min(lmax_response[i], 8) for i in eachindex(lmax_response)]
    else
        lmax = lmax_cmd
    end
    solution_min_norm_regularization = T(DEFAULT_MSMTCSD_NORM_LAMBDA)
    constraint_min_norm_regularization = T(DEFAULT_MSMTCSD_NEG_LAMBDA)

    for t in eachindex(responses)
        @assert(size(responses[t], 1) == length(shells))
        if size(responses[t], 2) > ZSH.NforL(lmax[t])
            responses[t] = responses[t][:, 1:ZSH.NforL(lmax[t])]
        end
        if size(responses[t], 2) < ZSH.NforL(lmax[t])
            temp_res = zeros(T, (size(responses[t], 1), ZSH.NforL(lmax[t])))
            temp_res[:, 1:size(responses[t], 2)] .= responses[t]
            responses[t] = temp_res
        end
    end

    nparams = 0
    maxlmax = maximum(lmax)
    for i in 1:length(responses)
        nparams += SH.NforL(lmax[i])
    end
    DECONVOLUTION_ENGINE_LOGGING && println("initializing multi-tissue CSD for ", length(responses), " tissue types, with ", nparams, " parameters")

    directions = diffusion_dirs
    if size(diffusion_dirs, 2) == 3
        directions = Sphere.cartesian2spherical(diffusion_dirs)
    end

    C = zeros(T, size(diffusion_dirs, 1), nparams)
    SHT = SH.init_transform(directions, maxlmax)
    SHT[isnan.(SHT)] .= 0.0

    DSH__ = SH.init_transform(T.([0.0 0.0;]), maxlmax)
    DSH_ = DSH__[1, :]
    DSH = zeros(T, Int(maxlmax / 2 + 1))
    j = 1
    for i in eachindex(DSH_)
        if DSH_[i] != 0.0
            DSH[j] = DSH_[i]
            j += 1
        end
    end

    pbegin = 1
    for tissue_idx in eachindex(responses)
        tissue_lmax = lmax[tissue_idx]
        tissue_n = SH.NforL(tissue_lmax)
        tissue_nmzero = Int(tissue_lmax / 2 + 1)

        for shell_idx in 1:length(shells)
            response_ = responses[tissue_idx][shell_idx, :]
            response_ = response_ ./ DSH[1:tissue_nmzero]
            fconv = zeros(T, tissue_n)
            li = 1
            mi = 1
            for l in 0:2:tissue_lmax
                for m in (-l):l
                    fconv[mi] = response_[li]
                    mi += 1
                end
                li += 1
            end
            vols = shells[shell_idx]
            for idx in eachindex(vols)
                SHT_ = SHT[vols[idx], 1:tissue_n]
                SHT_ = SHT_ .* fconv
                C[vols[idx], pbegin:(pbegin+tissue_n-1)] = SHT_
            end

        end
        pbegin += tissue_n

    end

    m = zeros(Int, length(responses))
    n = zeros(Int, length(responses))
    M = 0
    N = 0

    HR_dirs = T.(Predefined.electrostatic_repulsion_300_data)

    HR_SHT = SH.init_transform(HR_dirs, maxlmax)
    for i in 1:length(responses)
        if lmax[i] > 0
            m[i] = size(HR_dirs, 1)
        else
            m[i] = 1
        end
        M += m[i]
        n[i] = SH.NforL(lmax[i])
        N += n[i]
    end

    A = zeros(T, (M, N))
    b_m = 1
    b_n = 1
    for i in 1:length(responses)
        A[b_m:(b_m+m[i]-1), b_n:(b_n+n[i]-1)] = HR_SHT[1:m[i], 1:n[i]]
        b_m += m[i]
        b_n += n[i]
    end
    problem = ConstrainedLeastSquares.Problem(C, A, T[], 0, T(solution_min_norm_regularization), T(constraint_min_norm_regularization))
    DECONVOLUTION_ENGINE_LOGGING && println("Multi-shell, multi-tissue CSD initialized successfully")



    return Shared(
        directions,
        shells,
        bvals,
        HR_dirs,
        lmax,
        lmax_response,
        responses,
        problem,
        T(solution_min_norm_regularization),
        T(constraint_min_norm_regularization))

end


"""
Solves the constrained least-squares problem voxel-wise to estimate SH coefficients
for all tissues, writing results into `out` in place.

# Parameters:
- `shared::Shared{T}`: Shared state containing sampling transforms, responses, and the CLS problem.
- `diffusion_signals::Array{T,4}`: 4D diffusion data with shape `(X, Y, Z, N)`, where `N` is the number of volumes.
- `out::Array{T,4}`: Preallocated 4D array `(X, Y, Z, P)` for output SH coefficients across all tissues, where `P = sum(SH.NforL(lmax[t]))`.
- `mask::BitArray{3}`: 3D mask `(X, Y, Z)` indicating voxels to process.
"""
function process_volume!(shared::Shared{T}, diffusion_signals::Array{T,4}, out::Array{T,4}, mask::BitArray{3}) where {T<:Union{Float32,Float64}}
    diffusion_signals = T.(diffusion_signals)
    X, Y, Z, N = size(diffusion_signals)
    chnl = Channel{ConstrainedLeastSquares.Solver}(Threads.nthreads())
    foreach(1:Threads.nthreads()) do _
        put!(chnl, ConstrainedLeastSquares.Solver(shared.problem))
    end
    @inbounds @threads for x in 1:X
        begin
            solver = take!(chnl)
            @inbounds for y in 1:Y
                @inbounds for z in 1:Z
                    if mask[x, y, z]
                        @views out_view = out[x, y, z, :]
                        @views signal = diffusion_signals[x, y, z, :]
                        ConstrainedLeastSquares.run!(solver, out_view, signal)
                    end
                end
            end
            put!(chnl, solver)
        end
    end
end

"""
Calculates the FODs of each voxel for each tissue response function provided.

# Parameters:
- `responses::Vector{Matrix{T}}`: for each tissue, have a matrix for responses
- `diffusion_dirs::Matrix{T}`: the directions of the diffusion signals
- `diffusion_signals::Array{T,4}`: the signals for each voxel
- `b_values::Vector{T}`: b_values for each diffusion signal
- `mask::Union{BitArray{3}, Nothing}`: mask of what diffusion signals to calculate for. If nothing creates a mask of all trues
- `lmax_cmd::Vector{Int}`: manually inputted lmax for each tissue. If empty calculates default based on response size
- `b_value_tolerance::T`: how close two b_values have to be to be considered in the same shell

# Returns
- `Vector{Array{T, 4}}`: each element is a 4D array of the fod for each voxel for each tissue

"""
function dwi2fod(responses::Vector{Matrix{T}}, diffusion_dirs::Matrix{T}, diffusion_signals::Array{T,4}, b_values::Vector{T}; mask::Union{BitArray{3},Nothing}=nothing, lmax_cmd::Vector{Int}=Int[], b_value_tolerance::T=T(1.0)) where {T<:Union{Float32,Float64}}

    shared = Shared(responses, diffusion_dirs, b_values, lmax_cmd=lmax_cmd, b_value_tolerance=b_value_tolerance)

    X, Y, Z, N = size(diffusion_signals)

    if isnothing(mask)
        mask = trues((X, Y, Z))
    end

    total = 0
    for l in shared.lmax
        total += SH.NforL(l)
    end

    out = zeros(T, X, Y, Z, total)

    process_volume!(shared, diffusion_signals, out, mask)

    outputs = []

    pointer = 1
    for l in shared.lmax
        width = SH.NforL(l)
        push!(outputs, out[:, :, :, pointer:(pointer+width-1)])
    end

    return out
end
end

