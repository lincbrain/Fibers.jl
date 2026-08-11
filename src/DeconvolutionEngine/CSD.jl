"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module CSD

export dwi2fod
using ..ZSH
using ..SH
using ..Sphere
using ..Predefined
using ..DeconvolutionEngine: DECONVOLUTION_ENGINE_LOGGING

using LinearAlgebra
using Base.Threads

DEFAULT_CSD_LMAX = 8
NORM_LAMBDA_MULTIPLIER = 0.0002




mutable struct Shared{T<:Union{Float32,Float64}}
    response::Vector{T}
    lmax_data::Int
    lmax_response::Int
    lmax_cmdline::Int
    diffusion_dirs::Matrix{T}
    HR_dirs::Matrix{T} # internal state 
    lmax::Int
    init_filter::Vector{T}
    RH::Vector{T}
    rconv::Matrix{T}
    fconv::Matrix{T}
    HR_trans::Matrix{T}
    M::Matrix{T}
    Mt_M::Matrix{T}
    threshold::T
    neg_lambda::T
    norm_lambda::T
end

"""
Initialize all precomputations and matrices required for Constrained Spherical
Deconvolution (CSD).

# Parameters
- `response::Vector{T}`: ZSH coefficients of the single-fiber response.
- `diffusion_dirs::Matrix{T}`: DWI directions as either:
  - `(N, 3)` Cartesian unit vectors, or
  - `(N, 2)` spherical angles `[az, el]` (radians). If `(N, 3)`, converted to spherical.
- `HR_dirs::Matrix{T}`: High-resolution constraint sampling directions (usually large, e.g., 300).

# Keyword Parameters
- `lmax_cmdline::Int=0`: User-requested (even) lmax. If 0, it is inferred as `min(lmax_response, DEFAULT_CSD_LMAX)`.
- `threshold::T=0.0`: Amplitude threshold for non-negativity constraint (scaled internally).
- `neg_lambda::T=1.0`: Weighting factor for negativity constraints.
- `norm_lambda::T=1.0`: Tikhonov/L2 regularization strength (scaled internally by `NORM_LAMBDA_MULTIPLIER`).

# Returns
- `Shared`: A fully initialized `Shared` object with transforms and system matrices prepared.
"""

function Shared(response::Vector{T}, diffusion_dirs::Matrix{T}, HR_dirs::Matrix{T}; lmax_cmdline::Int=0, threshold::T=T(0.0), neg_lambda::T=T(1.0), norm_lambda::T=T(1.0)) where {T<:Union{Float32,Float64}}
    lmax_response = ZSH.LforN(length(response))
    lmax_data = 2 * floor(Int, sqrt(size(diffusion_dirs, 1)) - 1)

    if size(diffusion_dirs, 2) == 3
        diffusion_dirs = Sphere.cartesian2spherical(diffusion_dirs)
    end

    shared = Shared(
        response,
        lmax_data,
        lmax_response,
        lmax_cmdline,
        diffusion_dirs,
        HR_dirs,
        0, # lmax
        T[], # init_filter 
        T[], # RH 
        zeros(T, (0, 0)), # rconv 
        zeros(T, (0, 0)), # fconv 
        zeros(T, (0, 0)), # HR_trans 
        zeros(T, (0, 0)), # M 
        zeros(T, (0, 0)), # Mt_M 
        threshold,
        neg_lambda,
        norm_lambda
    )



    if shared.lmax_data <= 0
        throw(ArgumentError("data contains too few directions even for lmax = 2"))
    end
    if shared.lmax_response <= 0
        throw(ArgumentError("response function does not contain anisotropic terms"))
    end

    shared.lmax = shared.lmax_cmdline != 0 ? shared.lmax_cmdline : min(shared.lmax_response, DEFAULT_CSD_LMAX)

    if shared.lmax <= 0 || shared.lmax % 2 == 1
        throw(ErrorException("lmax must be a positive even integer"))
    end
    shared.lmax_response = min(shared.lmax_response, shared.lmax_data, shared.lmax)
    DECONVOLUTION_ENGINE_LOGGING && println("calculating even spherical harmonic components up to order ", shared.lmax_response, " for initialization")
    shared.init_filter = zeros(ZSH.NforL(shared.lmax_response))
    shared.init_filter[1:3] .= 1.0
    shared.RH = ZSH.ZSH2RH(shared.response)
    if length(shared.RH) < ZSH.NforL(shared.lmax)
        resize!(shared.RH, ZSH.NforL(shared.lmax))
    end
    shared.fconv = SH.init_transform(shared.diffusion_dirs, shared.lmax_response)
    n = minimum(size(shared.fconv))
    for i = 1:n
        shared.fconv[i, i] += 1e-2
    end
    shared.rconv = pinv(shared.fconv)
    l = 0
    nl = 1
    for row in 0:(size(shared.rconv, 1)-1)
        if row >= nl
            l += 1
            nl = SH.NforL(2 * l)
        end
        shared.rconv[row+1, :] .*= shared.init_filter[l+1] / shared.RH[l+1]
    end
    DECONVOLUTION_ENGINE_LOGGING && println("calculating even spherical harmonic components up to order ", shared.lmax, " for output")
    shared.fconv .= SH.init_transform(shared.diffusion_dirs, shared.lmax)
    l = 0
    nl = 1
    for col in 0:(size(shared.fconv, 2)-1)
        if col >= nl
            l += 1
            nl = SH.NforL(2 * l)
        end
        shared.fconv[:, col+1] .*= shared.RH[l+1]
    end

    shared.HR_trans = SH.init_transform(shared.HR_dirs, shared.lmax)
    constraint_multiplier = shared.neg_lambda * 50.0 * shared.response[1] / size(shared.HR_trans, 1)
    shared.HR_trans .*= constraint_multiplier

    shared.threshold *= constraint_multiplier

    shared.M = zeros((size(shared.diffusion_dirs, 1), size(shared.HR_trans, 2)))
    shared.M[:, 1:size(shared.fconv, 2)] .= shared.fconv
    shared.Mt_M = shared.M' * shared.M

    if shared.norm_lambda != 0
        shared.norm_lambda *= NORM_LAMBDA_MULTIPLIER * shared.Mt_M[1, 1]
        n = minimum(size(shared.Mt_M))
        for i = 1:n
            shared.Mt_M[i, i] += shared.norm_lambda
        end
    end
    DECONVOLUTION_ENGINE_LOGGING && println("constrained spherical deconvolution initialized successfully")

    return shared
end

mutable struct CSD_Obj{T<:Union{Float32,Float64}}
    shared::Shared
    work::Matrix{T}
    HR_T::Matrix{T}
    HR_gram::Matrix{T}
    F::Vector{T}
    init_F::Vector{T}
    HR_amps::Vector{T}
    Mt_b::Vector{T}
    neg::Vector{Int}
    old_neg::Vector{Int}
    neg_mask::Vector{Bool}
end

"""
Create a per-voxel CSD solver workspace with pre-allocated buffers.

# Parameters
- `shared::Shared`: The shared/precomputed transforms and matrices produced by `Shared(...)`.

# Returns
- `CSD`: Solver state containing temporary matrices/vectors used across iterations
"""
function CSD_Obj(shared::Shared; T::Union{Type{Float32},Type{Float64}}=Float32)
    obj = CSD_Obj(
        shared,
        zeros(T, size(shared.Mt_M)), #work
        zeros(T, size(shared.HR_trans)), #HR_T
        zeros(T, size(shared.Mt_M)), #HR_gram
        zeros(T, size(shared.HR_trans, 2)), #F
        zeros(T, size(shared.rconv, 1)), #init_F
        zeros(T, size(shared.HR_trans, 1)), #HR_amps
        zeros(T, size(shared.HR_trans, 2)), #Mt_b
        zeros(Int, 0), #neg
        zeros(Int, 0), #old_neg
        zeros(Bool, size(shared.HR_trans, 1)) #neg_mask
    )

    return obj
end

"""
Initialize the CSD state for a single voxel's DWI signal:

# Parameters
- `csd::CSD`: The CSD workspace to populate/update.
- `diffusion_signals::AbstractVector{T}`: Voxel's diffusion signal sampled at `size(shared.diffusion_dirs, 1)` directions.
"""
function set!(csd::CSD_Obj{T}, diffusion_signals::AbstractVector{T}) where {T<:Union{Float32,Float64}}
    mul!(view(csd.F, 1:size(csd.shared.rconv, 1)), csd.shared.rconv, diffusion_signals)
    csd.F[(size(csd.shared.rconv, 1)+1):end] .= 0.0
    resize!(csd.old_neg, 1)
    csd.old_neg[1] = -1
    mul!(csd.Mt_b, csd.shared.M', diffusion_signals)
end

"""
Perform one CSD iteration

# Parameters
- `csd::CSD`: CSD solver workspace (mutated in-place).

# Returns
- `Bool`: `true` if the active set of constraints is unchanged (converged), `false` otherwise.

"""
function iterate!(csd::CSD_Obj{T}) where {T<:Union{Float32,Float64}}
    empty!(csd.neg)
    mul!(csd.HR_amps, csd.shared.HR_trans, csd.F)
    csd.neg_mask .= csd.HR_amps .< csd.shared.threshold
    append!(csd.neg, findall(csd.neg_mask))

    if csd.neg == csd.old_neg
        return true
    end
    copy!(csd.work, csd.shared.Mt_M)
    if length(csd.neg) > 0
        @views for i in 1:length(csd.neg)
            csd.HR_T[i, :] = csd.shared.HR_trans[csd.neg[i], :]
        end
        HR_T_view::AbstractMatrix{T} = @view csd.HR_T[1:length(csd.neg), :]
        mul!(csd.HR_gram, HR_T_view', HR_T_view)
        csd.work .+= csd.HR_gram
    end

    C = cholesky!(Symmetric(csd.work, :L))
    ldiv!(csd.F, C, csd.Mt_b)


    empty!(csd.old_neg)
    append!(csd.old_neg, csd.neg)

    return false

end

"""
Compute Fiber Orientation Distributions (FODs) from 4D diffusion data using
Constrained Spherical Deconvolution (CSD).

# Parameters
- `response::Vector{T}`: ZSH single-fiber response coefficients.
- `diffusion_signals::Array{T,4}`: Diffusion data `(X, Y, Z, N)`, where `N = size(diffusion_dirs, 1)`.
- `diffusion_dirs::Matrix{T}`: Direction sampling as `(N, 3)` Cartesian or `(N, 2)` spherical `[az, el]`.
- `mask::BitArray{3}`: Boolean processing mask `(X, Y, Z)`; only `true` voxels are processed.

# Returns
- `Array{T,4}`: FOD SH coefficients per voxel with shape `(X, Y, Z, K)`,
  where `K = size(shared.HR_trans, 2)` is determined by the output lmax.
"""
function dwi2fod(response::Vector{T}, diffusion_signals::Array{T,4}, diffusion_dirs::Matrix{T}, mask::BitArray{3}) where {T<:Union{Float32,Float64}}
    HR_dirs = T.(Predefined.electrostatic_repulsion_300_data)

    shared = Shared(response, diffusion_dirs, HR_dirs)
    X, Y, Z, N = size(diffusion_signals)
    out::Array{T,4} = zeros(T, (X, Y, Z, size(shared.HR_trans, 2)))
    chnl = Channel{CSD_Obj{T}}(Threads.nthreads())
    foreach(1:Threads.nthreads()) do _
        put!(chnl, CSD_Obj(shared, T=T))
    end
    @threads for x in 1:X
        csd::CSD_Obj{T} = take!(chnl)
        for y in 1:Y
            for z in 1:Z
                if mask[x, y, z]
                    signal = @view diffusion_signals[x, y, z, :]
                    set!(csd, signal)
                    for _ in 1:50
                        iterate!(csd) && break
                    end
                    out[x, y, z, :] .= csd.F
                end
            end
        end
        put!(chnl, csd)
    end
    return out
end

end