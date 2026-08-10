"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Legendre


"""
Recursive helper used in the construction of associated Legendre polynomial
normalization terms for spherical-harmonic computations.

# Parameters
- `x`: `T` or numeric value, typically `1 - x²` where `x = cos(θ)`.
- `m::T`: Even integer-like value (e.g., 2m), decremented by 2 per recursion.

# Returns
- `T`: Accumulated multiplicative factor used in initializing `Pₘᵐ(x)` within
  `Plm_sph`.
"""
function Plm_sph_helper(x::T, m::T) where {T<:Union{Float32,Float64}}
    return m < 1.0 ? 1.0 : x * (m - 1.0) / m * Plm_sph_helper(x, T(m - 2.0))
end



"""
Compute all associated Legendre functions `P_l^m(x)` (with the spherical-harmonic
normalization used in this project) for a fixed order `m` and degrees `l = m:m+1:...:lmax`.

# Parameters
- `lmax::Int`: Maximum degree `l` to compute.
- `m::Int`: Fixed order `m ≥ 0`.
- `x`: Real value typically equal to `cos(θ)` for some elevation θ.

# Returns
- `Vector{T}`: A length `lmax + 1` array such that:
    - Indices `1:m` are zero,
    - `array[m+1]` contains the normalized base value,
    - `array[l+1]` contains the computed `P_l^m(x)` for all `l ≥ m`.
"""
function Plm_sph(lmax::Int, m::Int, x::T) where {T<:Union{Float32,Float64}}
    array = zeros(T, lmax + 1)

    x2 = x * x

    if m != 0 && x2 >= 1.0
        for n in m:lmax
            array[n+1] = 0.0
        end
        return array
    end

    array[m+1] = T(0.282094791773878)

    if m != 0
        array[m+1] *= sqrt((2 * m + 1) * Plm_sph_helper(T(1.0) - x2, T(2 * m)))
    end

    if m & 1 == 1
        array[m+1] = -array[m+1]
    end

    if lmax == m
        return array
    end

    f = sqrt(2 * m + 3)
    array[m+2] = x * f * array[m+1]

    for n in (m+2):lmax
        array[n+1] = x * array[n] - array[n-1] / f
        f = sqrt((4 * n * n - 1) / (n * n - m * m))
        array[n+1] *= f
    end

    return array
end

end