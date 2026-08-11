"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module Threshold
using Statistics

export estimate_optimal_threshold

mutable struct ImageCorrelationCostFunction{T}
    input::Array{T,3}
    mask::BitArray{3}
    count::Int
    input_image_mean::T
    input_image_stdev::T
end

"""
Generate the mean, stdev, and number of active voxels

# Arguments
- `input::Array{T,3}`: `(X, Y, Z)` value in each voxel
- `mask::BitArray{3}`: `(X, Y, Z)` mask of what voxels to use in calculations

# Returns
- `ImageCorrelationCostFunction{T}`
"""
function ImageCorrelationCostFunction(input::Array{T,3}, mask::BitArray{3}) where {T<:Union{Float32,Float64}}
    input_image_mean = mean(input[mask])
    input_image_stdev = std(input[mask])
    return ImageCorrelationCostFunction{T}(input, mask, sum(mask), input_image_mean, input_image_stdev)
end

"""
Run one iteration of the golden section search using the Image Correlation Cost Function on all voxels

# Arguments
- `cost_function::ImageCorrelationCostFunction{T}`: the cost function object to run
- `threshold::T`: threshold value that voxels need to pass to be used in calculation

# Returns
- `T`: the cost of threshold at threshold
"""
function run(cost_function::ImageCorrelationCostFunction{T}, threshold::T) where {T<:Union{Float32,Float64}}
    sum = 0
    mean_xy = 0.0
    X, Y, Z = size(cost_function.input)
    for x in 1:X
        for y in 1:Y
            for z in 1:Z
                if cost_function.mask[x, y, z] && cost_function.input[x, y, z] > threshold
                    mean_xy += cost_function.input[x, y, z]
                    sum += 1
                end
            end
        end
    end
    mean_xy /= cost_function.count
    covariance = mean_xy - (sum / cost_function.count) * cost_function.input_image_mean
    mask_stdev = sqrt((sum - (sum * sum) / cost_function.count) / cost_function.count)
    return -covariance / (cost_function.input_image_stdev * mask_stdev)

end

"""
Iteratively calculate cost function to find best threshold value.

# Parameters
- `cost_function::ImageCorrelationCostFunction`: cost function
- `min_bound::T`: minimum value of all voxels
- `init_estimate::T`: initial estimate of the threshold value
- `max_bound::T`: maximum value of all voxels
- `tolerance::T`: convergence tolerance

# Returns
- T: Optimal threshold
"""
function golden_section_search_cost_function(cost_function::ImageCorrelationCostFunction, min_bound::T, init_estimate::T, max_bound::T, tolerance::T=T(0.01)) where {T<:Union{Float32,Float64}}
    g1::T = 0.61803399
    g2::T = 1 - g1
    x0::T = min_bound
    x1::T = 0.0
    x2::T = 0.0
    x3::T = max_bound

    if abs(max_bound - init_estimate) > abs(init_estimate - min_bound)
        x1 = init_estimate
        x2 = init_estimate + g2 * (max_bound - init_estimate)
    else
        x2 = init_estimate
        x1 = init_estimate - g2 * (init_estimate - min_bound)
    end
    f1 = run(cost_function, x1)
    f2 = run(cost_function, x2)

    while tolerance * (abs(x1) + abs(x2)) < abs(x3 - x0)
        if f2 < f1
            x0 = x1
            x1 = x2
            x2 = g1 * x1 + g2 * x3
            f1 = f2
            f2 = run(cost_function, x2)
        else
            x3 = x2
            x2 = x1
            x1 = g1 * x2 + g2 * x0
            f2 = f1
            f1 = run(cost_function, x1)
        end

    end
    return f1 < f2 ? x1 : x2

end


"""
Calculate the optimal threshold value that most cleanly splits the set of numbers into two clusters

# Arguments
- `input::Array{T,3}`: `(X, Y, Z)` Value for each voxel
- `mask::Union{Bool, BitArray{3}}` `(X, Y, Z)` The mask for which voxels to take into consideration

# Returns
- `T`: The optimal threshold value
"""
function estimate_optimal_threshold(input::Array{T,3}, mask::Union{Bool,BitArray{3}}=false) where {T<:Union{Float32,Float64}}

    if mask == false
        mask = trues(size(input))
    end
    min = minimum(input[mask])
    max = maximum(input[mask])

    cost_function = ImageCorrelationCostFunction(input, mask)
    optimal_threshold = golden_section_search_cost_function(cost_function, T(min + 0.001 * (max - min)), T(0.5 * (min + max)), T(max - 0.001 * (max - min)))
    return optimal_threshold

end
end