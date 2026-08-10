"""All the code in this file is heavily inspired by MRtrix's c++ implementation"""
module ConstrainedLeastSquares
using LinearAlgebra

mutable struct Problem{T<:Union{Float32,Float64}}
    H::Matrix{T}
    chol_HtH::Matrix{T}
    B::Matrix{T}
    b2d::Matrix{T}
    t::Vector{T}
    lambda_min_norm::T
    tol::T
    max_niter::Int
    num_eq::Int
end


"""
Construct a quadratic least-squares problem with linear inequality/equality
constraints, preconditioning, and (optional) Tikhonov regularization.

This prepares factorizations and normalized constraint matrices for use by
the active-set `Solver`.

# Parameters
- `H::Matrix{T}`: Design matrix (or lower-triangular Cholesky factor if `problem_in_standard_form=true`).
- `inequality_constraint_matrix::Matrix{T}`: Constraint matrix `B` such that `B * y_u ≥ t` (first `num_ineq` rows) and equalities (last `num_eq` rows) when present.
- `t::Vector{T}=T[]`: Constraint targets (same number of rows as `inequality_constraint_matrix`). If empty, treated as zeros.
- `num_equalities::Int=0`: Number of equality constraints at the bottom of `inequality_constraint_matrix`.
- `solution_min_norm_regularization::T=zero(T)`: Tikhonov parameter for the solution (`H'H` diagonal scaled by `max(diag(H'H))`).
- `constraint_min_norm_regularization::T=zero(T)`: Tikhonov parameter added to diagonal of `B_active * B_active'` during solves.
- `max_iterations::Int=0`: Max active-set iterations (default: `10 * size(H,2)` when 0).
- `tolerance::T=zero(T)`: Numerical tolerance for constraint violations and convergence checks.
- `problem_in_standard_form::Bool=false`: If `true`, treat `H` as already the lower-triangular Cholesky factor `L` (i.e., `H = L`), otherwise compute `L = chol(H'H)`.

# Returns
- `Problem`: A prepared problem with fields:
  - `chol_HtH::Matrix{T}`: Lower-triangular Cholesky factor `L` such that `L*L' = H'H + alpha*I`.
  - `b2d::Matrix{T}`: Matrix mapping the RHS `b` to preconditioned coordinates `y_u = b2d' * b`.
  - `B::Matrix{T}`: Row-normalized constraint matrix in the preconditioned space (`B / L'`).
  - `t::Vector{T}`: (Optional) constraint targets normalized by the same row norms.
  - `lambda_min_norm`, `tol`, `max_niter`, `num_eq`: Scalar parameters controlling solves.

"""
function Problem(
    H::Matrix{T},
    inequality_constraint_matrix::Matrix{T},
    t::Vector{T}=T[],
    num_equalities::Int=0,
    solution_min_norm_regularization::T=T(zero(T)),
    constraint_min_norm_regularization::T=T(zero(T)),
    max_iterations::Int=0,
    tolerance::T=T(zero(T)),
    problem_in_standard_form::Bool=false
) where {T<:Union{Float32,Float64}}
    lambda_min_norm = constraint_min_norm_regularization
    tol = tolerance
    max_niter = max_iterations != 0 ? max_iterations : 10 * size(H, 2)
    num_eq = num_equalities

    @assert size(H, 2) == size(inequality_constraint_matrix, 2)
    @assert solution_min_norm_regularization ≥ 0
    @assert lambda_min_norm ≥ 0
    @assert tolerance ≥ 0
    @assert isempty(t) || length(t) == size(inequality_constraint_matrix, 1)

    if problem_in_standard_form
        chol_HtH = copy(H)
    else
        chol_HtH = H' * H
    end

    d = diag(chol_HtH)
    chol_HtH[diagind(chol_HtH)] .= d .+ solution_min_norm_regularization * maximum(d)

    L = cholesky(Symmetric(chol_HtH, :L)).L
    chol_HtH = L



    if problem_in_standard_form
        b2d = Matrix{T}(I, size(H, 1), size(H, 2)) / transpose(L)
    else
        b2d = H / transpose(L)
    end


    B = inequality_constraint_matrix / transpose(L)

    norms = sqrt.(sum(abs2, B; dims=2))
    B .= B ./ norms

    if !isempty(t)
        t .= t ./ vec(norms)
    end

    return Problem(H, Matrix(chol_HtH), B, b2d, t, lambda_min_norm, tol, max_niter, num_eq)
end

mutable struct Solver{T<:Union{Float32,Float64}}
    P::Problem
    m::Int
    n::Int
    num_ineq::Int

    y_u::Vector{T}
    c::Vector{T}
    c_u::Vector{T}
    l::Vector{T}
    lambda::Vector{T}
    lambda_prev::Vector{T}
    active_mask::BitVector
    active_idx::Vector{Int}
    n_active::Int

    B_active::Matrix{T}
    BtB_active::Matrix{T}
    l_active::Vector{T}

    tmp_x::Vector{T}
end

"""
Create an active-set solver workspace for the given `Problem`. Allocates and
initializes all necessary buffers for the iterative solve.

# Parameters
- `problem::Problem`: Prepared problem instance from `Problem(...)`.

# Returns
- `Solver`: Workspace containing:
  - `P::Problem`: The associated problem.
  - `m:Int`: number of constraints
  - `n:Int`: size of output
  - `num_ineq`: number of inequality constraints
  - `y_u::Vector{T}`: Preconditioned unconstrained solution in `L`-space.
  - `c::Vector{T}`: Current constraint residuals `B * x - t`.
  - `c_u::Vector{T}`: Unconstrained constraint values `B * y_u - t`.
  - `l::Vector{T}`: Right-hand side for the active-set system.
  - `lambda`, `lambda_prev`: Lagrange multipliers (current/previous).
  - `active_mask::Vector{Bool}`: Active set indicator vector (includes equalities if `num_eq > 0`).
  - `active_idx::Vector{Int}.`: indexes of active mask
  - `n_active`: number of active
  - `B_active::Matrix{T}`: Buffer holding currently active constraint rows.
  - `BtB_active::Matrix{T}`: Buffer for `B_active * B_active'`.
  - `l_active::Vector{T}` : Buffer for l_active.
  - `tmp_x::Vector{T}` : Buffer used in calculating new x values
"""
function Solver(P::Problem{T}) where {T<:Union{Float32,Float64}}
    m, n = size(P.B)
    num_ineq = m - P.num_eq
    Solver(
        P,
        m, n, num_ineq,
        zeros(n),          # y_u
        zeros(m),          # c
        zeros(m),          # c_u
        zeros(m),          # l
        zeros(m),          # lambda
        zeros(m),          # lambda_prev
        falses(m),         # active_mask
        Vector{Int}(undef, m),  # active_idx (capacity m)
        0,                 # n_active
        zeros(m, n),       # B_active
        zeros(m, m),       # BtB_active
        zeros(m),          # l_active
        zeros(n)           # tmp_x
    )
end

# Insert idx into sorted active_idx (first n_active entries), shifting right.
@inline function insert_sorted!(active_idx::Vector{Int}, n_active::Int, idx::Int)
    pos = 1
    @inbounds while pos <= n_active && active_idx[pos] < idx
        pos += 1
    end
    @inbounds for k in n_active:-1:pos
        active_idx[k+1] = active_idx[k]
    end
    active_idx[pos] = idx
    return pos
end

# Remove idx from sorted active_idx (first n_active entries), shifting left.
@inline function remove_value!(active_idx::Vector{Int}, n_active::Int, idx::Int)
    pos = 0
    @inbounds for k in 1:n_active
        if active_idx[k] == idx
            pos = k
            break
        end
    end
    if pos == 0
        return 0
    end
    @inbounds for k in pos:(n_active-1)
        active_idx[k] = active_idx[k+1]
    end
    return pos
end

# Argmin over finite entries of c[1:num_ineq]
@inline function argmin_violating(c::Vector{T}, num_ineq::Int) where {T<:Union{Float32,Float64}}
    min_val = Inf
    min_idx = 1
    @inbounds for i in 1:num_ineq
        v = c[i]
        if isfinite(v) && v < min_val
            min_val = v
            min_idx = i
        end
    end
    return min_val, min_idx
end

# In-place LLᵀ Cholesky on top-left n×n block of A. Returns true if SPD.
function chol_lower_inplace!(A::Matrix{T}, n::Int) where {T<:Union{Float32,Float64}}
    @inbounds for j in 1:n
        s = zero(T)
        for k in 1:(j-1)
            s += A[j, k] * A[j, k]
        end
        d = A[j, j] - s
        if !(d > zero(T))
            return false
        end
        ljj = sqrt(d)
        A[j, j] = ljj
        inv_ljj = one(T) / ljj
        for i in (j+1):n
            s2 = zero(T)
            for k in 1:(j-1)
                s2 += A[i, k] * A[j, k]
            end
            A[i, j] = (A[i, j] - s2) * inv_ljj
        end
    end
    return true
end

@inline function forward_solve_lower!(A::Matrix{T}, b::Vector{T}, n::Int) where {T<:Union{Float32,Float64}}
    @inbounds for i in 1:n
        s = zero(T)
        for j in 1:(i-1)
            s += A[i, j] * b[j]
        end
        b[i] = (b[i] - s) / A[i, i]
    end
    return b
end

@inline function backward_solve_lowerT!(A::Matrix{T}, b::Vector{T}, n::Int) where {T<:Union{Float32,Float64}}
    @inbounds for i in n:-1:1
        s = zero(T)
        for j in (i+1):n
            s += A[j, i] * b[j]
        end
        b[i] = (b[i] - s) / A[i, i]
    end
    return b
end


"""
Solve the constrained least-squares system for the given right-hand side `b`
using an active-set method in the preconditioned space, and write the solution
into `x`.

Solve x such that Hx - b = 0

# Parameters
- `solver::Solver`: Active-set workspace (mutated in-place).
- `x::Vector{T}`: Output solution vector; resized/overwritten by the routine.
- `b::Vector{T}`: Right-hand side vector.

# Returns
- `Int`: Number of outer active-set iterations performed.
"""
function run!(solver::Solver, x::AbstractVector{T}, b::AbstractVector{T}) where {T<:Union{Float32,Float64}}
    mul!(solver.y_u, solver.P.b2d', b)
    mul!(solver.c_u, solver.P.B, solver.y_u)
    if length(solver.P.t) > 0
        solver.c_u .-= solver.P.t
    end
    num_eq = solver.P.num_eq
    num_ineq = solver.num_ineq
    fill!(solver.lambda, zero(T))
    fill!(solver.lambda_prev, zero(T))
    fill!(solver.active_mask, false)
    copyto!(x, solver.y_u)
    solver.n_active = 0
    if num_eq > 0
        @inbounds for i in (num_ineq+1):solver.m
            solver.active_mask[i] = true
            solver.n_active += 1
            solver.active_idx[solver.n_active] = i
        end
    end
    copyto!(solver.c, solver.c_u)
    @inbounds for i in 1:solver.m
        solver.l[i] = -solver.c_u[i]
    end
    min_val, min_c_index = argmin_violating(solver.c, num_ineq)
    niter = 0

    while (solver.c[min_c_index] < -solver.P.tol)
        active_set_changed = !solver.active_mask[min_c_index]
        if active_set_changed
            solver.active_mask[min_c_index] = true
            insert_sorted!(solver.active_idx, solver.n_active, min_c_index)
            solver.n_active += 1
        end
        while true
            @inbounds for a in 1:solver.n_active
                row = solver.active_idx[a]
                for j in 1:solver.n
                    solver.B_active[a, j] = solver.P.B[row, j]
                end
                solver.l_active[a] = solver.l[row]
            end

            @inbounds for i in 1:solver.n_active
                for j in 1:i
                    s = zero(T)
                    @simd for k in 1:solver.n
                        s += solver.B_active[i, k] * solver.B_active[j, k]
                    end
                    solver.BtB_active[i, j] = s
                end
            end
            if solver.P.lambda_min_norm != zero(T)
                @inbounds for i in 1:solver.n_active
                    solver.BtB_active[i, i] += solver.P.lambda_min_norm
                end
            end

            ok = chol_lower_inplace!(solver.BtB_active, solver.n_active)
            @assert ok "BtB_active not SPD; consider increasing constraint_min_norm_regularization"
            forward_solve_lower!(solver.BtB_active, solver.l_active, solver.n_active)
            backward_solve_lowerT!(solver.BtB_active, solver.l_active, solver.n_active)

            @inbounds for i in 1:num_ineq
                solver.lambda[i] = zero(T)
            end

            s_min = Inf
            s_min_index = 0

            @inbounds for a in 1:solver.n_active
                nidx = solver.active_idx[a]
                lambda = solver.l_active[a]
                solver.lambda[nidx] = lambda
                if nidx <= num_ineq && lambda < zero(T)
                    num = solver.lambda_prev[nidx]
                    den = num - lambda
                    if den != zero(T)
                        s = num / den
                        if s < s_min
                            s_min = s
                            s_min_index = nidx
                        end
                    end
                end
            end

            if !isfinite(s_min)
                @inbounds fill!(solver.tmp_x, zero(T))
                @inbounds for a in 1:solver.n_active
                    la = solver.l_active[a]
                    for j in 1:solver.n
                        solver.tmp_x[j] += solver.B_active[a, j] * la
                    end
                end
                @. x = solver.y_u + solver.tmp_x

                break
            end
            if solver.active_mask[s_min_index]
                active_set_changed = true
                pos = remove_value!(solver.active_idx, solver.n_active, s_min_index)
                if pos != 0
                    solver.n_active -= 1
                end
            end
            solver.active_mask[s_min_index] = false

        end
        solver.lambda_prev .= solver.lambda
        niter += 1
        if (!active_set_changed || niter > solver.P.max_niter)
            break
        end
        mul!(solver.c, solver.P.B, x)
        if length(solver.P.t) > 0
            solver.c .-= solver.P.t
        end


        min_val, min_c_index = argmin_violating(solver.c, num_ineq)

    end
    #ldiv!(x, solver.P.chol_HtH', x)
    BLAS.trsv!('L', 'T', 'N', solver.P.chol_HtH, x)
    return niter
end
end