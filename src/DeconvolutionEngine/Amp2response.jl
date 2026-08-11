"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Response

using ..ZSH
using ..SH
using ..ConstrainedLeastSquares
using ..Sphere
using LinearAlgebra
using StaticArrays
using Base.Threads
using JLD


export amp2response

"""
Holds shared data used by all thread-local `Accumulator` objects during
response-function estimation.
"""
mutable struct Shared{T<:Union{Float32,Float64}}
    lmax::Int               # Maximum spherical harmonic degree for ZSH
    dirs::Matrix{T}   # Sampling directions in Cartesian coordinates (Nd x 3)
    M::Matrix{T}      # Global normal-equations matrix accumulator
    b::Vector{T}      # Global RHS accumulator
    count::Int              # Count of included voxels processed across all threads
end

"""
Construct a new shared workspace for a given SH order and direction set.

# Arguments
- `lmax::Int`: Maximum SH degree.
- `dirs`: Direction matrix (Nd x 3) in Cartesian coordinates.

# Returns
A `Shared` instance containing zeroed accumulators sized appropriately.
"""
function Shared(lmax::Int, dirs::Matrix{T}) where {T<:Union{Float32,Float64}}
    obj = Shared(
        lmax,
        dirs,
        zeros(T, (ZSH.NforL(lmax), ZSH.NforL(lmax))),
        zeros(T, (ZSH.NforL(lmax))),
        0
    )
    return obj
end

"""
Thread-local accumulator used to avoid race conditions. Each thread maintains
its own M and b matrices, combined at the end. 
"""
mutable struct Accumulator{T<:Union{Float32,Float64}}
    S::Shared                               # Reference to shared parameters.
    b::Vector{T}                      # Local RHS accumulator.
    M::Matrix{T}                      # Local normal-equations accumulator.
    count::Int                              # Number of voxels processed by this accumulator.
    rotated_dirs_cartesian::Matrix{T} # Workspace for rotated directions.
end

"""
Initialize a thread-local accumulator with zeroed local matrices.

# Arguments
- `shared::Shared`: Shared workspace reference.

# Returns
An initialized `Accumulator`.
"""
function Accumulator(shared::Shared{T}) where {T<:Union{Float32,Float64}}
    obj = Accumulator(
        shared,
        zeros(T, size(shared.b)),
        zeros(T, size(shared.M)),
        0,
        zeros(T, (size(shared.dirs, 1), 3))
    )
    return obj
end

"""
Accumulate contributions from one voxel into the thread-local accumulator.

# Arguments
- `accumulator::Accumulator`: Thread-local workspace.
- `amps::Vector{T}`: Raw DWI amplitudes for this voxel.
- `dir::Vector{T}`: Peak direction (Cartesian) for this voxel.
- `mask::Bool`: Whether this voxel should be included.
"""
function run!(accumulator::Accumulator{T}, amps::AbstractArray{T}, dir::AbstractArray{T}, mask::Bool) where {T<:Union{Float32,Float64}}
    if mask
        accumulator.count += 1
        normalize!(dir)

        R::Matrix{T} = generate_rotation_matrix(dir)
        rotated_dirs_cartesian::Matrix{T} = (R * accumulator.S.dirs')'

        rotated_dirs_azel::Matrix{T} = Sphere.cartesian2spherical(rotated_dirs_cartesian)

        # Hemisphere folding
        for i in eachindex(rotated_dirs_azel[:, 1])
            if rotated_dirs_azel[i, 2] > pi / 2
                if rotated_dirs_azel[i, 1] > pi
                    rotated_dirs_azel[i, 1] -= pi
                else
                    rotated_dirs_azel[i, 1] += pi
                end
                rotated_dirs_azel[i, 2] = pi - rotated_dirs_azel[i, 2]
            end
        end

        transform = ZSH.init_amp_transform(rotated_dirs_azel[:, 2], accumulator.S.lmax)

        accumulator.b += transform' * amps
        accumulator.M += transform' * transform
        accumulator.M = Symmetric(accumulator.M)
    end
end

"""
Compute a rotation matrix to rotate dir to [0, 0, 1]

# Arguments
- `dir::Vector{T}`: Unit direction defining the target Z-axis.

# Returns
A 3x3 rotation matrix as `Matrix{T}`.
"""
function generate_rotation_matrix(dir::Vector{T}) where {T<:Union{Float32,Float64}}
    d = SVector{3,T}(dir[1], dir[2], dir[3])

    vec2 = cross(d, @SVector randn(T, 3))
    while norm(vec2) < 1e-10
        vec2 = cross(d, @SVector randn(T, 3))
    end
    vec2 = normalize(vec2)

    vec3 = normalize(cross(d, vec2))

    R = @SMatrix [vec2[1] vec2[2] vec2[3];
        vec3[1] vec3[2] vec3[3];
        d[1] d[2] d[3]]

    return Matrix{T}(R)
end


"""
Estimate a single-fiber response function given amplitudes and mri data.

# Arguments
- `dwi::Array{T,4}`: 4D diffusion data (X x Y x Z x Ndirections).
- `masks::BitArray{3}`: Brain mask (X x Y x Z).
- `dirs::Matrix{T}`:
    - Either Cartesian (Nd x 3)
    - Or spherical (Nd x 2) `[az, el]`
- `peak_dirs::Array{T,4}`:
    - Either Cartesian (X x Y x Z x 3)
    - Or spherical (X x Y x Z x 2)
- `lmax::Int`: Maximum (even) SH degree.

# Returns
- `Vector{T}` containing the estimated ZSH response function coefficients.
"""
function amp2response(dwi::Array{T,4}, masks::BitArray{3}, dirs::Matrix{T}, peak_dirs::Array{T,4}, lmax::Int) where {T<:Union{Float32,Float64}}
    #save("response_mask_peaks.jld", "mask", masks, "peak_dirs", peak_dirs, "dwi", dwi, "dirs", dirs)

    # Convert sampling directions to Cartesian
    if size(dirs, 2) == 3
        dirs_cartesian = dirs
    else
        dirs_cartesian = Sphere.spherical2cartesian(dirs)
    end

    # Convert voxel peak directions to Cartesian
    if size(peak_dirs, 4) == 3
        peak_dirs_cart = peak_dirs
    else
        peak_dirs_cart = reshape(Sphere.spherical2cartesian(reshape(peak_dirs, (:, 2))), (size(peak_dirs, 1), size(peak_dirs, 2), size(peak_dirs, 3), 3))
    end

    X, Y, Z, _ = size(dwi)

    shared::Shared = Shared(lmax, dirs_cartesian)
    accumulator::Accumulator{T} = Accumulator(shared)

    chnl = Channel{Accumulator{T}}(Threads.nthreads())
    foreach(1:Threads.nthreads()) do _
        put!(chnl, Accumulator(shared))
    end

    @threads for x in 1:X
        acc = take!(chnl)
        for y in 1:Y
            for z in 1:Z
                run!(acc, dwi[x, y, z, :], peak_dirs_cart[x, y, z, :], masks[x, y, z])
            end
        end
        put!(chnl, acc)
    end

    # Reduce accumulators into the main one
    foreach(1:Threads.nthreads()) do _
        acc = take!(chnl)
        accumulator.M += acc.M
        accumulator.b += acc.b
    end

    # Build constraints (0..90 degrees, 1-degree resolution)
    num_angles_constraint = 90
    els = zeros(T, num_angles_constraint + 1)
    for i in 0:num_angles_constraint
        els[i+1] = i * pi / 180
    end

    amp_transform = ZSH.init_amp_transform(els, lmax)
    deriv_transform = ZSH.init_deriv_transform(els, lmax)

    constraints = zeros(T, (size(amp_transform, 1) + size(deriv_transform, 1), size(deriv_transform, 2)))
    constraints[1:size(amp_transform, 1), 1:size(amp_transform, 2)] = amp_transform
    constraints[(size(amp_transform, 1)+1):(size(amp_transform, 1)+size(deriv_transform, 1)), 1:size(deriv_transform, 2)] = deriv_transform

    # Solve constrained least squares system
    problem = ConstrainedLeastSquares.Problem(accumulator.M, constraints, T[], 0, T(1e-10), T(1e-10), 0, zero(T), true)
    solver = ConstrainedLeastSquares.Solver(problem)
    rf = zeros(T, length(solver.y_u))
    ConstrainedLeastSquares.run!(solver, rf, accumulator.b)

    return T.(rf)
end

end # module