"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Mask

using Base.Threads
using ..Threshold

"""
Apply a 3x3x3 median filter to a 3D boolean mask.

# Parameters
- `input::BitArray{3}`: A 3D boolean mask.

# Returns
- `BitArray{3}`: A new mask where each voxel is `true` if more than half of the
  values in its local 3x3x3 window are `true`.
"""
function get_median(input::BitArray{3})
    ret = falses(size(input))
    X, Y, Z = size(input)
    for x in 1:X
        for y in 1:Y
            for z in 1:Z
                total = 0
                sum = 0
                for panX in max(x-1, 1):min(x+1, X)
                    for panY in max(y-1, 1):min(y+1, Y)
                        for panZ in max(z-1, 1):min(z+1, Z)
                            total += 1
                            sum += input[panX, panY, panZ] ? 1 : 0
                        end
                    end
                end
                ret[x, y, z] = sum * 2 > total
            end
        end
    end
    return ret
end

"""
Find the largest 3D connected component in a boolean mask and return a mask
containing only that component.

Connectivity is 6-connected (face neighbors only), not 26-connected.

# Parameters
- `mask::BitArray{3}`: A 3D mask where `true` indicates active voxels.

# Returns
- `BitArray{3}`: A mask with only the largest connected cluster preserved.
  All other clusters are removed.
"""
function get_largest_cluster(mask::BitArray{3})
    in_cluster = falses(size(mask))

    cluster_size = 0
    largest_cluster = falses(size(mask))

    X, Y, Z = size(mask)
    max = [X, Y, Z]
    for x in 1:X
        for y in 1:Y
            for z in 1:Z
                if mask[x, y, z] && !in_cluster[x, y, z]
                    cur_size = 1
                    cur_cluster = falses(size(mask))
                    indices_found = []
                    coord = [x, y, z]
                    newCoord = [x, y, z]
                    push!(indices_found, [x, y, z])
                    cur_cluster[x, y, z] = true
                    in_cluster[x, y, z] = true
                    while length(indices_found) > 0
                        coord .= pop!(indices_found)
                        for index in 1:3
                            for d in [-1, 1]
                                if coord[index] + d > 0 && coord[index] + d <= max[index]
                                    newCoord .= coord
                                    newCoord[index] += d
                                    if mask[newCoord[1], newCoord[2], newCoord[3]] && !cur_cluster[newCoord[1], newCoord[2], newCoord[3]]
                                        push!(indices_found, [newCoord[1], newCoord[2], newCoord[3]])
                                        cur_cluster[newCoord[1], newCoord[2], newCoord[3]] = true
                                        in_cluster[newCoord[1], newCoord[2], newCoord[3]] = true
                                        cur_size += 1
                                    end
                                end
                            end
                        end
                    end
                    if cur_size > cluster_size
                        largest_cluster .= cur_cluster
                        cluster_size = cur_size
                    end
                end
            end
        end
    end
    return largest_cluster
end


"""
Generate a brain-like mask from a 4D diffusion dataset by:

# Parameters
- `input::Array{T,4}`: A 4D array `(X, Y, Z, N)` containing diffusion signals.

# Returns
- `BitArray{3}`: A 3D boolean mask of shape `(X, Y, Z)`.
"""
function get_mask(input::Array{T,4}, b_values::Union{Vector{T},Nothing}=nothing) where {T<:Union{Float32,Float64}}

    if isnothing(b_values)
        b_values = zeros(T, size(input, 4))
    end
    bvals = T[]
    shells::Vector{Vector{Int}} = []

    for i in eachindex(b_values)
        b_value = b_values[i]
        found = false
        for b in eachindex(bvals)
            if abs(b_value - bvals[b]) < 0.1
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
    X, Y, Z, N = size(input)
    mask = falses((X, Y, Z))
    shell_image = zeros(T, X, Y, Z)
    for b in shells
        fill!(shell_image, zero(T))
        total = length(b)
        @inbounds for x in 1:X
            for y in 1:Y
                for z in 1:Z
                    sum::T = zero(T)
                    for n in b
                        if input[x, y, z, n] > 0
                            sum += input[x, y, z, n]
                        end
                    end
                    shell_image[x, y, z] = sum / total
                end
            end
        end

        threshold = Threshold.estimate_optimal_threshold(shell_image)


        @inbounds for x in 1:X
            for y in 1:Y
                for z in 1:Z
                    if shell_image[x, y, z] > threshold
                        mask[x, y, z] = true
                    end
                end
            end
        end
    end

    mask = get_median(mask)

    mask = .!get_largest_cluster(mask)

    mask = .!get_largest_cluster(mask)

    scale = 2
    old_mask = falses(size(mask))

    while old_mask != mask
        old_mask = mask
        temp = mask

        for s = scale:-1:1
            eroded = erode(temp, npass=s)
            largest = get_largest_cluster(eroded)
            deletion = eroded .& .!largest
            deletion = dilate(deletion, npass=s + 1)
            temp = temp .& .!deletion
        end

        mask = get_largest_cluster(temp)
    end

    return mask
end

"""
Perform binary dilation on a 3D boolean mask using 6-connected neighbors.

# Parameters
- `mask::BitArray{3}`: Input mask to dilate.
- `npass::Int=1`: Number of dilation iterations to perform.

# Returns
- `BitArray{3}`: A new mask after `npass` dilation steps.
"""
function dilate(mask::BitArray{3}; npass::Int=1)
    X, Y, Z = size(mask)
    tmp = falses(X, Y, Z)
    inmask = copy(mask)

    for pass in 1:npass
        fill!(tmp, false)

        @inbounds for x in 1:X, y in 1:Y, z in 1:Z
            v = inmask[x, y, z]
            if !v
                v |= (x > 1) && inmask[x-1, y, z]
                v |= (x < X) && inmask[x+1, y, z]
                v |= (y > 1) && inmask[x, y-1, z]
                v |= (y < Y) && inmask[x, y+1, z]
                v |= (z > 1) && inmask[x, y, z-1]
                v |= (z < Z) && inmask[x, y, z+1]
            end
            tmp[x, y, z] = v
        end

        inmask, tmp = tmp, inmask
    end

    return inmask
end

"""
Erode the edges of a mask

# Parameters
 - `mask::BitArray{3}`: the mask to erode
 - `npass::Int=1`: the number of times to erode

# Returns
 - `BitArray{3}`: the eroded mask
"""
function erode(mask::BitArray{3}; npass::Int=1)
    X, Y, Z = size(mask)
    tmp = falses(X, Y, Z)
    inmask = copy(mask)

    for pass in 1:npass
        fill!(tmp, false)

        @inbounds for x in 1:X, y in 1:Y, z in 1:Z
            v = inmask[x, y, z]
            if v
                v &= (x > 1) && inmask[x-1, y, z]
                v &= (x < X) && inmask[x+1, y, z]
                v &= (y > 1) && inmask[x, y-1, z]
                v &= (y < Y) && inmask[x, y+1, z]
                v &= (z > 1) && inmask[x, y, z-1]
                v &= (z < Z) && inmask[x, y, z+1]
            end
            tmp[x, y, z] = v
        end

        inmask, tmp = tmp, inmask
    end

    return inmask
end
end