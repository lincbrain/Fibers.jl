"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module ZSH
using ..Legendre

"""
Number of zonal SH coefficients up to `lmax`.
"""
function NforL(lmax::Int)
    return Int(1 + lmax / 2)
end

"""
Maximum even degree `lmax` for a ZSH vector of length `N`.
"""
function LforN(N::Int)
    return (2 * (N - 1))
end

"""index for even degree `l` in a ZSH vector."""
function index(l::Int)
    return Int(l / 2 + 1)
end


"""
Converts zonal ZSH vector to response function vector

# Arguments
- `zsh::AbstractVector{T}`: ZSH vector

# Returns
- `Vector{T}` of the same length as `zsh`.
"""
function ZSH2RH(zsh::AbstractVector{T}) where {T<:Union{Float32,Float64}}
    rh = zeros(T, length(zsh))
    rh = Vector{T}(undef, length(zsh))
    lmax = LforN(length(zsh))
    AL = Legendre.Plm_sph(lmax, 0, T(1.0))
    for l in 0:2:lmax
        rh[index(l)] = zsh[index(l)] / AL[l+1]
    end
    return rh
end

"""
Build a ZSH sampling matrix with even `l`.

# Arguments
- `els::AbstractVector{T}`: vector of elevations `θ` in radians (0..π).
- `lmax::Int`: maximum even degree.

# Returns
- `Matrix{T}` of size `(length(els), 1 + lmax/2)`.
"""
function init_amp_transform(els::AbstractVector{T}, lmax::Int) where {T<:Union{Float32,Float64}}
    ZSHT = zeros(T, length(els), NforL(lmax))

    for i in eachindex(els)
        AL = Legendre.Plm_sph(lmax, 0, cos(els[i]))
        for l in 0:2:lmax
            ZSHT[i, index(l)] = AL[l+1]
        end
    end
    return ZSHT
end

"""
Build a ZSH sampling matrix for the partial derivative w.r.t. elevation `θ`.

# Arguments
- `els::AbstractVector{T}`: vector of elevations `θ` in radians.
- `lmax::Int`: maximum even degree.

# Returns
- `Matrix{T}` of size `(length(els), 1 + lmax/2)`.
"""
function init_deriv_transform(els::AbstractVector{T}, lmax::Int) where {T<:Union{Float32,Float64}}
    if lmax == 0
        return zeros(T, length(els), NforL(lmax))
    end

    dZSHdelT = zeros(T, length(els), NforL(lmax))

    for i in eachindex(els)
        AL = Legendre.Plm_sph(lmax, 1, cos(els[i]))
        dZSHdelT[i, index(0)] = zero(T)
        for l in 2:2:lmax
            dZSHdelT[i, index(l)] = AL[l+1] * sqrt(T(l * (l + 1)))
        end
    end
    return dZSHdelT
end


end