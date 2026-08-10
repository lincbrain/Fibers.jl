"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module SH
using ..Legendre
using LinearAlgebra
using StaticArrays

sqrt2::Float64 = 1.41421356237309504880

mutable struct PrecomputedFraction{T}
    f1::T
    f2::T
    p1::AbstractArray{T}
    p2::AbstractArray{T}
end


mutable struct PrecomputedAL{T}
    lmax::Int
    ndir::Int
    nAL::Int
    inc::T
    AL::Vector{T}
end


"""
Precomputed Associated Legendre Polynomials

# Arguments
- `dirs::Int`: an Nx2 matrix or a `Vector{SVector{2,T}}`.
- `lmax::Int`: largest l value to create samples for

# Returns
- `Matrix{T}` SH sampling matrix
"""
function PrecomputedAL(lmax::Int, ndir::Int; T::Union{Type{Float32},Type{Float64}}=Float32)
    obj = PrecomputedAL{T}(
        lmax,
        ndir,
        NforL_mpos(lmax),
        pi / (ndir - 1),
        zeros(ndir * NforL_mpos(lmax))
    )
    for n in 0:(ndir-1)
        p = @view obj.AL[((n)*obj.nAL+1):((n+1)*obj.nAL)]
        cos_el = cos(n * obj.inc)
        for m in 0:lmax
            buf = Legendre.Plm_sph(lmax, m, cos_el)
            for l in (m%2==1 ? m+1 : m):2:lmax
                p[index_mpos(l, m)] = buf[l+1]
            end
        end
    end

    return obj
end

"""
Number of SH coefficients
"""
function NforL(lmax::Int)
    return Int((lmax + 1) * (lmax + 2) / 2)
end

"""
Given a coefficient count, return the lmax.
"""
function LforN(N::Int)
    return Int(N > 0 ? 2 * floor((sqrt(1.0 + 8.0 * N) - 3.0) / 4.0) : 0)
end

"""
Linear index into SH coefficient vector for degree `l`, order `m`.
"""
function index(l::Int, m::Int)
    return Int(l * (l + 1) / 2 + m + 1)
end

"""
Create an SH sampling matrix for directions `[az, el]`.
Supports matrix or vector-of-SVector inputs.

# Arguments
- `dirs::Matrix{T}`: an Nx2 matrix or a `Vector{SVector{2,T}}`.
- `lmax::Int`: largest l value to create samples for

# Returns
- `Matrix{T}` SH sampling matrix
"""
function init_transform(dirs::Matrix{T}, lmax::Int) where {T<:Union{Float32,Float64}}
    if size(dirs, 2) != 2
        throw(ArgumentError("direction matrix should have 2 columns: [ azimuth elevation ]"))
    end
    SHT = zeros(T, (size(dirs, 1), NforL(lmax)))
    for i in 1:size(dirs, 1)
        z = cos(dirs[i, 2])

        AL = Legendre.Plm_sph(lmax, 0, z)
        for l in 0:2:lmax
            SHT[i, index(l, 0)] = AL[l+1]
        end

        for m in 1:lmax
            AL = Legendre.Plm_sph(lmax, m, z)
            lstart = isodd(m) ? m + 1 : m
            for l in lstart:2:lmax
                SHT[i, index(l, m)] = sqrt(2.0) * AL[l+1] * cos(m * dirs[i, 1])
                SHT[i, index(l, -m)] = sqrt(2.0) * AL[l+1] * sin(m * dirs[i, 1])
            end
        end
    end
    return SHT
end

"""
Create an SH sampling matrix for directions `[az, el]`.
Supports matrix or vector-of-SVector inputs.

# Arguments
- `dirs::Vector{SVector{2, T}}`: an Nx2 matrix or a `Vector{SVector{2,T}}`.
- `lmax::Int`: largest l value to create samples for

# Returns
- `Matrix{T}` SH sampling matrix
"""
function init_transform(dirs::Vector{SVector{2,T}}, lmax::Int) where {T<:Union{Float32,Float64}}
    SHT = zeros(T, (length(dirs), NforL(lmax)))
    for i in 1:length(dirs)
        z = cos(dirs[i][2])

        AL = Legendre.Plm_sph(lmax, 0, z)
        for l in 0:2:lmax
            SHT[i, index(l, 0)] = AL[l+1]
        end

        for m in 1:lmax
            AL = Legendre.Plm_sph(lmax, m, z)
            lstart = isodd(m) ? m + 1 : m
            for l in lstart:2:lmax
                SHT[i, index(l, m)] = sqrt(2.0) * AL[l+1] * cos(m * dirs[i][1])
                SHT[i, index(l, -m)] = sqrt(2.0) * AL[l+1] * sin(m * dirs[i][1])
            end
        end
    end
    return SHT
end

"""
Number of SH coefficients for m ≥ 0 only.
"""
function NforL_mpos(lmax::Int)
    return Int((lmax / 2 + 1) * (lmax / 2 + 1))
end

"""
Index into m ≥ 0 compressed representation.
"""
function index_mpos(l::Int, m::Int)
    return Int(l * l / 4 + m + 1)
end

"""
Evaluate a real spherical-harmonic (SH) function and its first/second partial derivatives
at a given direction specified by spherical angles.

# Parameters
- `sh::AbstractArray{T}`: Vector of SH coefficients for a single voxel.
- `lmax::Int`: Maximum SH degree.
- `elevation::T`: Polar angle θ in radians (0 ≤ θ ≤ π), where θ = 0 is the +Z axis.
- `azimuth::T`: Azimuthal angle φ in radians (-π ≤ φ ≤ π).
- `precomputer::PrecomputedAL{T}`: Precomputed associated Legendre table.

# Returns
A 6-tuple of `T` values:
- `amplitude::T`: SH function value f(θ, φ) at the given direction.
- `dSH_del::T`: ∂f/∂θ, first derivative w.r.t. elevation (θ).
- `dSH_daz::T`: (1/sin θ) ∂f/∂φ, azimuthal derivative projected with the conventional
  1/sin(θ) factor (handled internally; near the poles it uses a guarded computation).
- `d2SH_del2::T`: ∂²f/∂θ², second derivative w.r.t. elevation.
- `d2SH_deldaz::T`: (1/sin θ) ∂²f/(∂θ ∂φ), mixed second derivative with azimuthal scaling.
- `d2SH_daz2::T`: (1/sin² θ) ∂²f/∂φ², azimuthal second derivative with the conventional scaling.
"""
function derivatives!(
    sh::AbstractArray{T},
    lmax::Int,
    elevation::T,
    azimuth::T,
    precomputer::PrecomputedAL{T},
) where {T<:Union{Float32,Float64}}
    sel::T = sin(elevation)
    cel::T = cos(elevation)
    atpole = sel < 1e-4
    dSH_del::T = 0.0
    dSH_daz::T = 0.0
    d2SH_del2::T = 0.0
    d2SH_deldaz::T = 0.0
    d2SH_daz2::T = 0.0
    f::PrecomputedFraction{T} = PrecomputedFraction{T}(0.0, 0.0, [], [])
    AL = zeros(T, NforL_mpos(lmax))
    set!(precomputer, f, elevation)
    get(precomputer, AL, f)
    amplitude::T = sh[1] * AL[1]
    for l in 2:2:lmax
        v = sh[index(l, 0)]
        amplitude += v * AL[index_mpos(l, 0)]
        dSH_del += v * sqrt(l * (l + 1)) * AL[index_mpos(l, 1)]
        d2SH_del2 += v * (sqrt(l * (l + 1) * (l - 1) * (l + 2)) * AL[index_mpos(l, 2)] - l * (l + 1) * AL[index_mpos(l, 0)]) / 2.0
    end
    for m in 1:lmax
        caz::T = sqrt2 * cos(m * azimuth)
        saz::T = sqrt2 * sin(m * azimuth)
        for l in (m%2==1 ? m+1 : m):2:lmax
            vp::T = sh[index(l, m)]
            vm::T = sh[index(l, -m)]
            amplitude += (vp * caz + vm * saz) * AL[index_mpos(l, m)]
            tmp::T = sqrt((l + m) * (l - m + 1)) * AL[index_mpos(l, m - 1)]
            if l > m
                tmp -= sqrt((l - m) * (l + m + 1)) * AL[index_mpos(l, m + 1)]
            end
            tmp /= -2.0
            dSH_del += (vp * caz + vm * saz) * tmp
            tmp2::T = -((l + m) * (l - m + 1) + (l - m) * (l + m + 1)) * AL[index_mpos(l, m)]
            if m == 1
                tmp2 -= sqrt((l + m) * (l - m + 1) * (l + m - 1) * (l - m + 2)) * AL[index_mpos(l, 1)]
            else
                tmp2 += sqrt((l + m) * (l - m + 1) * (l + m - 1) * (l - m + 2)) * AL[index_mpos(l, m - 2)]
            end
            if l > m + 1
                tmp2 += sqrt((l - m) * (l + m + 1) * (l - m - 1) * (l + m + 2)) * AL[index_mpos(l, m + 2)]
            end
            tmp2 /= 4.0
            d2SH_del2 += (vp * caz + vm * saz) * tmp2
            if atpole
                dSH_daz += (vm * caz - vp * saz) * tmp
            else
                d2SH_deldaz += m * (vm * caz - vp * saz) * tmp
                dSH_daz += m * (vm * caz - vp * saz) * AL[index_mpos(l, m)]
                d2SH_daz2 -= (vp * caz + vm * saz) * m * m * AL[index_mpos(l, m)]
            end
        end
    end
    if !atpole
        dSH_daz /= sel
        d2SH_deldaz /= sel
        d2SH_daz2 /= sel * sel
    end
    return amplitude, dSH_del, dSH_daz, d2SH_del2, d2SH_deldaz, d2SH_daz2
end


"""
Populate `f` (fractions + pointer views) for elevation interpolation.
"""
function set!(AL::PrecomputedAL{T}, f::PrecomputedFraction{T}, elevation::T) where {T<:Union{Float32,Float64}}
    f.f2 = elevation / AL.inc
    i = Int(trunc(f.f2))
    if i < 0
        i = 0
        f.f1 = 1.0
        f.f2 = 0.0
    elseif i >= AL.ndir - 1
        i = AL.ndir - 1
        f.f1 = 1.0
        f.f2 = 0.0
    else
        f.f2 -= i
        f.f1 = 1.0 - f.f2
        if f.f2 != 0.0
            f.p2 = @view AL.AL[((i+1)*AL.nAL+1):((i+2)*AL.nAL)]
        end
    end
    f.p1 = @view AL.AL[((i)*AL.nAL+1):((i+1)*AL.nAL)]

end

"""
Interpolate AL value at (l,m) index `i`.
"""
function get(f::PrecomputedFraction{T}, i::Int) where {T<:Union{Float32,Float64}}
    v = f.f1 * f.p1[i]
    if f.f2 != 0
        v += f.f2 * f.p2[i]
    end
    return v
end

"""
Fill `dest` with interpolated AL(l,m) for all m ≥ 0.
"""
function get(ALPrecomputed::PrecomputedAL{T}, dest::Array{T}, f::PrecomputedFraction{T}) where {T<:Union{Float32,Float64}}
    for l in 0:2:ALPrecomputed.lmax
        for m in 0:l
            i = index_mpos(l, m)
            dest[i] = get(f, i)
        end
    end
end

"""
Refine a peak direction of an SH function via Gauss-Newton optimisation

# Parameters
- `sh::AbstractArray{T}`: SH coefficients vector (single voxel)
- `lmax::Int`: Maximum SH degree (even).
- `unit_init_dir::MVector{3,T}`: Initial unit direction (Cartesian).
  Mutated in-place toward the refined peak; set to `NaN` on failure.
- `precomputer::PrecomputedAL{T}`: Precomputed Legendre table

# Returns
- `T`: Amplitude at the refined peak direction if converged; `NaN` if
  the iteration fails to converge within the fixed number of steps.
"""
function get_peak!(sh::AbstractArray{T}, lmax::Int, unit_init_dir::MVector{3,T}, precomputer::PrecomputedAL{T}) where {T<:Union{Float32,Float64}}
    for i in 0:49
        az::T = atan(unit_init_dir[2], unit_init_dir[1])
        el::T = acos(unit_init_dir[3])
        amplitude::T, dSH_del::T, dSH_daz::T, d2SH_del2::T, d2SH_deldaz::T, d2SH_daz2::T = @inline derivatives!(sh, lmax, el, az, precomputer)
        del::T = sqrt(dSH_del * dSH_del + dSH_daz * dSH_daz)
        daz::T = 0.0
        if del != 0.0
            daz = dSH_daz / del
            del = dSH_del / del
        end
        dSH_dt::T = daz * dSH_daz + del * dSH_del
        d2SH_dt2::T = daz * daz * d2SH_daz2 + 2.0 * daz * del * d2SH_deldaz + del * del * d2SH_del2
        dt::T = d2SH_dt2 != 0.0 ? (-dSH_dt / d2SH_dt2) : 0.0
        dt = abs(dt)
        dt = min(dt, T(0.2))
        del *= dt
        daz *= dt


        saz::T, caz::T = sincos(az)
        sel::T, cel::T = sincos(el)


        unit_init_dir[1] += del * caz * cel - daz * saz
        unit_init_dir[2] += del * saz * cel + daz * caz
        unit_init_dir[3] -= del * sel
        normalize!(unit_init_dir)
        if dt < 1e-4
            return amplitude
        end
    end
    unit_init_dir .= NaN
    return NaN
end

end