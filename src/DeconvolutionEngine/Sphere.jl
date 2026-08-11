"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Sphere
using LinearAlgebra

"""
Convert Nx3 Cartesian direction vectors into Nx2 spherical coordinates.

# Arguments
- `dirs`: an Nx3 matrix of Cartesian vectors.

# Returns
- `Matrix{T}` of size Nx2.
"""
function cartesian2spherical(dirs::Matrix{T}) where {T<:Union{Float32,Float64}}
    N = size(dirs, 1)
    ang = zeros(T, (N, 2))

    for i in 1:N
        x, y, z = dirs[i, :]
        phi = atan(y, x)
        r = sqrt(x^2 + y^2 + z^2)
        theta = acos(clamp(z / r, -1, 1))

        ang[i, 1] = phi
        ang[i, 2] = theta
    end

    return ang
end


"""
Convert Nx2 spherical coordinates to Nx3 Cartesian unit vectors.

# Arguments
- `az_el`: an Nx2 matrix or a `Vector{SVector{2,T}}`.

# Returns
- `Matrix{T}` size Nx3 of unit Cartesian coordinates.
"""
function spherical2cartesian(az_el::Matrix{T}) where {T<:Union{Float32,Float64}}
    cartesian = zeros(T, size(az_el, 1), 3)
    for dir in 1:size(az_el, 1)
        cartesian[dir, 1] = sin(az_el[dir, 2]) * cos(az_el[dir, 1])
        cartesian[dir, 2] = sin(az_el[dir, 2]) * sin(az_el[dir, 1])
        cartesian[dir, 3] = cos(az_el[dir, 2])
    end
    return cartesian
end


end