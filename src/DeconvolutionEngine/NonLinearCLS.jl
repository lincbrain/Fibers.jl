"""All the code in this file is inspired by doi: 10.1002/hbm.25241"""
module NonLinearCLS

using ..Sphere
using JuMP
using Ipopt
using LinearAlgebra

"""
Axially symmetric diffusion signal along direction `gz`.
"""
@inline function D_as(gz, d_delta, d_perp)
    return d_perp + d_delta * gz^2
end

"""
Axially symmetric kurtosis signal along direction `gz`.
"""
@inline function W_as(gz, w0, w2, w4)
    c2 = gz^2
    return w0 + w2 * c2 + w4 * c2^2
end

"""
Fit a non-linear constrained least squares model to diffusion-weighted signals.

# Arguments
- `dwis::Vector{T}`: measured diffusion-weighted signal intensities.
- `bvals::Vector{T}`: b-values corresponding to each measurement.
- `bvecs::Matrix{T}`: gradient directions, one per row.
- `isotropic::Bool`: if true, constrains the fit to an isotropic model.

# Returns
- `NamedTuple`: fitted parameters `(S_0, d_delta, d_perp, w_0, w_2, w_4, C)`.
"""
function nonLinearCLS(dwis::Vector{T}, bvals::Vector{T}, bvecs::Matrix{T}; isotropic::Bool=false) where {T<:Union{Float32,Float64}}
    dwis[dwis .< 1e-6] .= 1e-6
    multiple = 100000
    bmax = maximum(bvals)

    model = Model(Ipopt.Optimizer)
    set_silent(model)

    # WM AS parameters + offset
    @variable(model, S_0 >= 0)
    @variable(model, d_delta >= 0)
    @variable(model, d_perp >= 0)
    @variable(model, w_0)
    @variable(model, w_2)
    @variable(model, w_4)
    @variable(model, C >= 0)

    set_start_value(S_0, maximum(dwis))
    set_start_value(d_perp, 0.3e-3 * multiple)
    set_start_value(d_delta, isotropic ? 0.0 : 0.5e-3 * multiple)
    set_start_value(w_0, 0.0)
    set_start_value(w_2, 0.0)
    set_start_value(w_4, 0.0)
    set_start_value(C, 0.0)

    @objective(model, Min, sum(
        (dwis[i] - (
            S_0 * exp(
                -bvals[i] * D_as(bvecs[i, 3], (isotropic ? 0.0 : d_delta) / multiple, d_perp / multiple)
                +
                bvals[i]^2 * W_as(bvecs[i, 3], w_0 / multiple, (isotropic ? 0.0 : w_2) / multiple, (isotropic ? 0.0 : w_4) / multiple)
            ) + C
        ))^2
        for i in 1:length(dwis)
    ))

    # Sample elevation angles for monotonicity constraints
    num_angles = 5
    els = [i * 18 * pi / 180 for i in 0:num_angles]
    new_vecs = zeros(Float64, (num_angles + 1, 2))
    new_vecs[:, 2] = els
    new_vecs = Sphere.spherical2cartesian(new_vecs)

    # Monotonicity constraint sampled over directions gk
    for k in 1:size(new_vecs, 1)
        @constraint(model,
            2 * W_as(new_vecs[k, 3], w_0 / multiple, (isotropic ? 0.0 : w_2) / multiple, (isotropic ? 0.0 : w_4) / multiple) * bmax
            -
            D_as(new_vecs[k, 3], (isotropic ? 0.0 : d_delta) / multiple, d_perp / multiple)
            <=
            0
        )
    end

    optimize!(model)

    params = (
        S_0=value(S_0),
        d_delta=isotropic ? 0.0 : value(d_delta),
        d_perp=value(d_perp),
        w_0=value(w_0),
        w_2=isotropic ? 0.0 : value(w_2),
        w_4=isotropic ? 0.0 : value(w_4),
        C=value(C)
    )
    return params
end

"""
Evaluate the signal model at a single gradient direction and b-value.

# Arguments
- `props::NamedTuple`: fitted parameters from `nonLinearCLS`.
- `g::Vector`: gradient direction (cartesian).
- `b_value::T`: b-value.

# Returns
- `T`: predicted signal intensity.
"""
function run_props(props, g, b_value)
    multiple = 100000
    return (
        props.S_0 * exp(
            -b_value * D_as(g[3], props.d_delta / multiple, props.d_perp / multiple)
            +
            b_value^2 * W_as(g[3], props.w_0 / multiple, props.w_2 / multiple, props.w_4 / multiple)
        ) + props.C
    )
end

end