"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Lobes

using ..SH
using ..Sphere
using ..Predefined
using LinearAlgebra
using Base.Threads
using StaticArrays

export getAllLobes

""" 
Convert an `Nx3` matrix into a `Vector{SVector{3,T}}`.
"""
function matrix_to_svec3(A::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    @assert size(A, 2) == 3
    return [SVector{3,T}(A[i, 1], A[i, 2], A[i, 3])
            for i in axes(A, 1)]
end

"""
Convert an `Nx2` matrix into a `Vector{SVector{2,T}}`.
"""
function matrix_to_svec2(A::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    @assert size(A, 2) == 2
    return [SVector{2,T}(A[i, 1], A[i, 2])
            for i in axes(A, 1)]
end


"""
Holds directions and the indices of their adjacent directions.
"""
struct Directions{T}
    dirs::Vector{MVector{3,T}}      # vector of directions in cartesian space
    adjacent::Vector{Vector{Int}}   # vector of vectors containing all indexes adjacent its corresponding direction
end

""" 
Get the index of the closest direction to the vector `v`.

# Arguments
- `dirs::Directions`: direction set.
- `v::MVector{3,T}`: query vector.

# Returns
- `Int`: index of the best matching direction in `dirs.dirs`.
"""
@inline function closest_direction(dirs::Directions, v::MVector{3,T}) where {T<:Union{Float32,Float64}}
    best_i = 1
    best = T(-Inf)
    @inbounds for i in eachindex(dirs.dirs)
        s = abs(dot(dirs.dirs[i], v))
        if s > best
            best = s
            best_i = i
        end
    end
    return best_i
end


"""
Generate quadrature-like weights for each direction so that the weighted sum
over sample amplitudes approximates the spherical surface integral.

# Arguments
- `az_el::Vector{SVector{2,T}}`: directions as `[azimuth, elevation]`.

# Returns
- `Vector{T}`: per-sample weights.
"""
function IntegrationWeights(az_el::Vector{SVector{2,T}}) where {T<:Union{Float32,Float64}}
    N = size(az_el, 1)

    calibration_lmax = SH.LforN(N) + 2
    calibration_SH2A = SH.init_transform(az_el, calibration_lmax)
    num_basis_fns = size(calibration_SH2A, 2)

    integral_results = zeros(T, num_basis_fns)
    integral_results[1] = T(2.0) * sqrt(T(pi))

    A = Matrix{T}(undef, num_basis_fns, N)

    SH_in = zeros(T, num_basis_fns)
    for k in 1:num_basis_fns
        SH_in .= 0.0
        SH_in[k] = 1.0
        A[k, :] .= calibration_SH2A * SH_in
    end

    weights = A \ integral_results

    return weights
end


"""
Represents a segmented lobe over the spherical volume.
"""
mutable struct FODLobe{T}
    mask::BitVector                 # membership of directions in this lobe.
    values::Vector{T}               # sampled amplitudes at each direction (only trusted in-mask).
    max_peak_value::T               # maximum refined peak value.
    peak_dirs::Vector{MVector{3,T}} # refined peak directions (first is primary)
    mean_dir::MVector{3,T}          # amplitude-weighted mean direction (unit after finalise!)
    integral::T                     # accumulated integral proxy
    neg::Bool                       # whether the lobe is negative-valued
end

"""
Construct a new `FODLobe` for a single direction.

# Arguments
- `dirs::Directions`: direction set and adjacency.
- `index::Int`: direction index.
- `value::T`: amplitude at the direction.
- `weight::T`: weight for the direction.

# Returns
- `FODLobe`: initialized lobe.
"""
function FODLobe(dirs::Directions, index::Int, value::T, weight::T) where {T<:Union{Float32,Float64}}
    N = size(dirs.dirs, 1)
    mask = falses(N)
    values = zeros(T, N)

    mask[index] = true
    values[index] = value

    dir = copy(dirs.dirs[index])
    mean_dir = abs(value) * weight .* dir

    FODLobe(mask,
        values,
        abs(value),
        [dir],
        mean_dir,
        abs(value * weight),
        value <= 0.0)
end

""" 
Add a direction to a lobe, updating mask, directional mean, and integral.

# Arguments
- `l::FODLobe`: lobe to extend.
- `bin::Int`: direction index to add.
- `value::T`: sampled value at `index`.
- `weight::T`: integration weight for `index`.
- `dirs::Directions`: directions container.
"""
function add!(l::FODLobe, index::Int, value::T, weight::T, dirs::Directions) where {T<:Union{Float32,Float64}}
    @assert (value <= 0 && l.neg) || (value >= 0 && !l.neg)

    l.mask[index] = true
    l.values[index] = value

    dir = copy(dirs.dirs[index])
    multiplier = dot(l.mean_dir, dir) > 0 ? T(1.0) : T(-1.0)

    l.mean_dir .+= multiplier .* abs(value) .* weight .* dir
    l.integral += abs(value * weight)
end

finalise!(l::FODLobe) = (l.mean_dir ./= norm(l.mean_dir))


"""
Segmentation context.
"""
mutable struct Segmenter{T}
    dirs::Directions{T}                 # direction set and adjacency.
    lmax::Int                           # maximum SH degree used.
    transform::Matrix{T}                # SH → sample transform for the tessellation.
    precomputer::SH.PrecomputedAL{T}    # precomputed Legendre table for peak refining.
    weights::Vector{T}                  # per-direction integration weights.
    integral_threshold::T               # minimum lobe integral allowed.
    peak_threshold::T                   # minimum refined peak value allowed.
end

"""
Construct a `Segmenter`.

# Arguments
- `dirs::Directions`: direction set and adjacency.
- `az_el::Vector{SVector{2,T}}`: directions as `[az, el]`.
- `lmax::Int`: maximum SH degree.
- `integral_threshold::T`: lobe filter (default: 0).
- `peak_threshold::T`: lobe filter on refined peak (default: 0).

# Returns
- `Segmenter`
"""
function Segmenter(
    dirs::Directions{T},
    az_el::Vector{SVector{2,T}},
    lmax::Int;
    integral_threshold::T=T(0.0),
    peak_threshold::T=T(0.0),
) where {T<:Union{Float32,Float64}}
    N = size(dirs.dirs, 1)
    transform = SH.init_transform(az_el, lmax)
    precomputer = SH.PrecomputedAL(lmax, 2 * N, T=T)
    weights = IntegrationWeights(az_el)

    return Segmenter(
        dirs,
        lmax,
        transform,
        precomputer,
        weights,
        integral_threshold,
        peak_threshold,
    )
end

"""
Workspace for segmentation (one per thread).
Used to preallocate memory
"""
mutable struct SegmentWorkspace{T}
    values::Vector{T}       # SH amplitudes
    order::Vector{Int}      # SH amplitudes order
    adj::Vector{Int}        # list of adjacent lobes for current searched point
    nadj::Int               # number of adjacent lobes for current searched point
    tmp_dir::MVector{3,T}   # temporary peak direction buffer (used in get_peak)
end

"""
Initialize a `SegmentWorkspace` for a given `Segmenter`.

# Arguments
- `seg::Segmenter`

# Returns
- `SegmentWorkspace`
"""
function SegmentWorkspace(seg::Segmenter{T}) where {T<:Union{Float32,Float64}}
    n = length(seg.weights)
    SegmentWorkspace(
        zeros(T, n),                    # values
        Vector{Int}(undef, n),          # order
        Vector{Int}(undef, 7),          # adj (no dir has more than 7 adj so this will never overflow)
        0,                              # nadj
        MVector{3,T}(0.0, 0.0, 0.0),    # tmp_dir
    )
end

""" 
Check if `idx` has any neighbor that is `true` in `mask`, using `adjacent` lists.

# Arguments
- `mask::BitVector`: membership mask.
- `adjacent::Vector{Vector{Int}}`: adjacency lists per direction.
- `idx::Int`: direction index to query.

# Returns
- `Bool`: true if any neighbor of `idx` is in `mask`.
"""
@inline function has_adjacent(mask::BitVector, adjacent::Vector{Vector{Int}}, idx::Int)::Bool
    @inbounds for j in 1:length(adjacent[idx])
        mask[adjacent[idx][j]] && return true
    end
    return false
end


""" 
Segment a set of lobes from SH coefficients.

# Arguments
- `seg::Segmenter`: segmentation context.
- `ws::SegmentWorkspace`: per-thread workspace.
- `SHcoefs::AbstractVector{T}`: SH coefficients for a voxel.
- `out_lobes::Vector{FODLobe}`: (output) list of lobes.
"""
function segment!(
    seg::Segmenter{T},
    ws::SegmentWorkspace{T},
    SHcoefs::AbstractVector{T},
    out_lobes::Vector{FODLobe},
) where {T<:Union{Float32,Float64}}

    empty!(out_lobes)

    if SHcoefs[1] <= 0 || !isfinite(SHcoefs[1])
        return
    end
    mul!(ws.values, seg.transform, SHcoefs)

    sortperm!(ws.order, ws.values, by=abs, rev=true)

    if ws.values[ws.order[1]] <= 0
        return
    end

    @inbounds for k in eachindex(ws.order)
        idx = ws.order[k]
        val = ws.values[idx]

        ws.nadj = 0
        for l in 1:length(out_lobes)
            lob = out_lobes[l]
            if ((val <= 0 && lob.neg) || (val > 0 && !lob.neg)) &&
               has_adjacent(lob.mask, seg.dirs.adjacent, idx)
                ws.nadj += 1
                ws.adj[ws.nadj] = l
            end
        end

        if ws.nadj == 0
            push!(out_lobes, FODLobe(seg.dirs, idx, val, seg.weights[idx]))

        else
            add!(out_lobes[ws.adj[1]], idx, val, seg.weights[idx], seg.dirs)
        end
    end

    i = 1
    while i <= length(out_lobes)
        l = out_lobes[i]

        if l.neg || l.integral < seg.integral_threshold
            deleteat!(out_lobes, i)
            continue
        end

        @inbounds for p in eachindex(l.peak_dirs)
            ws.tmp_dir[1] = l.peak_dirs[p][1]
            ws.tmp_dir[2] = l.peak_dirs[p][2]
            ws.tmp_dir[3] = l.peak_dirs[p][3]

            amp = SH.get_peak!(SHcoefs, seg.lmax, ws.tmp_dir, seg.precomputer)

            if isfinite(amp)
                newid = closest_direction(seg.dirs, ws.tmp_dir)
                if l.mask[newid]
                    l.peak_dirs[p][1] = ws.tmp_dir[1]
                    l.peak_dirs[p][2] = ws.tmp_dir[2]
                    l.peak_dirs[p][3] = ws.tmp_dir[3]
                    p == 1 && (l.max_peak_value = amp)
                end
            end
        end

        if l.max_peak_value < seg.peak_threshold
            deleteat!(out_lobes, i)
        else
            finalise!(l)
            i += 1
        end
    end

    return
end


""" 
Get the dominant lobe direction and a ratio score from SH coefficients.

# Arguments
- `seg::Segmenter`
- `SHcoefs::AbstractVector{T}`
- `ws::SegmentWorkspace`
- `use_ratio::Bool`

# Returns
- `Vector{T}`: `[azimuth, elevation]` for the dominant lobe direction.
- `T`: ratio score when use_ratio is true. Otherwise the max amplitude
"""
function get_dir_ratio(seg::Segmenter, SHcoefs::AbstractVector{T}, ws::SegmentWorkspace, use_ratio::Bool=true) where {T<:Union{Float32,Float64}}
    lobes = FODLobe[]
    segment!(seg, ws, SHcoefs, lobes)
    for i in length(lobes):-1:2
        for j in 1:(i-1)
            if abs(dot(lobes[i].peak_dirs[1], lobes[j].peak_dirs[1])) > T(0.98)
                deleteat!(lobes, i)
                break
            end
        end
    end
    if use_ratio
        ratio::T = 0.0
        if length(lobes) > 0
            ratio = sqrt(lobes[1].max_peak_value)
            if length(lobes) > 1
                ratio *= ((1 - lobes[2].max_peak_value / lobes[1].max_peak_value)^2)
            end
        else
            return T[0, 0], -1.0
        end
        az = atan(lobes[1].mean_dir[2], lobes[1].mean_dir[1])
        el = acos(lobes[1].mean_dir[3])
        return [az, el], isfinite(ratio) ? ratio : 0.0
    else
        if length(lobes) > 0
            az = atan(lobes[1].mean_dir[2], lobes[1].mean_dir[1])
            el = acos(lobes[1].mean_dir[3])
            return [az, el], lobes[1].max_peak_value
        else
            return T[0, 0], -1.0
        end
    end
end

""" 
Compute the dominant direction and ratio per voxel for a 4D SH field.

# Arguments
- `SHMatrix::Array{T}`: `(X,Y,Z,N)` SH coefficients per voxel.
- `mask::BitArray{3}`: `(X,Y,Z)` boolean mask of voxels to process.
- `use_ratio::Bool`: `if true returns ratios, otherwise returns peak_amplitude` 

# Returns
- `Array{T,4}`: `(X,Y,Z,2)` peak azimuth/elevation (radians) per voxel.
- `Array{T,3}`: `(X,Y,Z)` ratio score per voxel if use_ratio is true. amplitude score per voxel otherwise
"""
function get_all_lobes(SHMatrix::Array{T}, mask::BitArray{3}, use_ratio::Bool=true) where {T<:Union{Float32,Float64}}
    X, Y, Z, N = size(SHMatrix)
    cart_dirs = matrix_to_svec3(Sphere.spherical2cartesian(T.(Predefined.PREDEFINED_DIRECTIONS_AZEL_1281)))
    lmax = SH.LforN(N)
    dirs = Directions{T}(cart_dirs, Predefined.PREDEFINED_ADJACENT_1281)
    seg = Segmenter(dirs, matrix_to_svec2(T.(Predefined.PREDEFINED_DIRECTIONS_AZEL_1281)), lmax)
    out_ratio = zeros(T, (X, Y, Z))
    out_dir = zeros(T, (X, Y, Z, 2))
    chnl = Channel{SegmentWorkspace{T}}(Threads.nthreads())
    foreach(1:Threads.nthreads()) do _
        put!(chnl, SegmentWorkspace(seg))
    end
    @threads for x in 1:X
        ws = take!(chnl)
        for y in 1:Y
            for z in 1:Z
                if mask[x, y, z]
                    shview = @view SHMatrix[x, y, z, :]
                    dir, ratio = get_dir_ratio(seg, shview, ws, use_ratio)
                    out_ratio[x, y, z] = ratio
                    out_dir[x, y, z, :] .= dir
                end
            end
        end
        put!(chnl, ws)
    end
    return out_dir, out_ratio
end
end