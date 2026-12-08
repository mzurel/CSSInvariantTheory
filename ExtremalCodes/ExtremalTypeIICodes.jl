using LinearAlgebra
using Oscar

include("../InvariantTheory/CSSTypeII.jl")
include("tools.jl")

global n = 72
global d = 16

# global n = 96
# global d = 20

# global n = 120
# global d = 24

# global n = 128
# global d = 24

hn = floor(Int, n//2)

function simpleweightenumeratorsystem()
    Rs, (xs, ys) = polynomial_ring(QQ, [:xs,:ys])

    e8s = xs^8+14xs^4*ys^4+ys^8
    g24s = xs^(24) + 759xs^(16)*ys^8 + 2576xs^(12)*ys^(12) + 759xs^8*ys^(16) + ys^(24)
    simplebasis = []
    for j ∈ 0:floor(Int, n // 24)
        push!(simplebasis, e8s^((n-24j) ÷ 8) * g24s^j)
    end

    number_of_rows = d
    number_of_columns = length(simplebasis)

    A = zero_matrix(QQ, number_of_rows, number_of_columns)
    for i ∈ 0:(d-1)
        for j ∈ eachindex(simplebasis)
            A[i+1,j] = QQ(coeff(simplebasis[j], [n-i, i]))
        end
    end
    b = vcat(matrix( [QQ(1)]) , zero_matrix(QQ, size(A)[1]-1, 1))

    flag, sol, kernel = can_solve_with_solution_and_kernel(A, b; side=:right)

    @assert flag
    @assert isempty(kernel)

    W = zero(Rs)
    for i ∈ 1:length(simplebasis)
        W += sol[i] * simplebasis[i]
    end

    W = zero(Rs)
    for k ∈ 1:length(simplebasis)
        W += sol[k] * simplebasis[k]
    end
    return W
end

function cssweightenumeratorsystem()
    PIs, SIs = textbookinvariants()
    basispolynomials = degreeninvariants([values(PIs)...], [values(SIs)...], n)

    constraints = lowweightexponentvectors(n, d)
    number_of_rows = length(constraints)
    number_of_columns = length(basispolynomials)

    A = zero_matrix(QQ, number_of_rows, number_of_columns)
    for (row, constraint) ∈ enumerate(constraints)
        for col ∈ eachindex(basispolynomials)
            A[row, col] = coeff(basispolynomials[col], constraint)
        end
    end

    b = zero_matrix(QQ, number_of_rows, 1)
    b[1,1] = QQ(1)

    flag, sol, kernel = can_solve_with_solution_and_kernel(A, b; side=:right)

    @assert flag
    @assert isempty(kernel)

    R = parent(first(basispolynomials))
    x, y1, y2, y3 = gens(parent(first(basispolynomials)))
    J = zero(R)
    for k ∈ 1:length(basispolynomials)
        J += sol[k]*basispolynomials[k]
    end
    return J
end

function factorial(n::QQFieldElem)
    @assert isinteger(n)
    @assert n ≥ 0
    if iszero(n)
        return one(typeof(n))
    end
    m = n
    while !isone(n)
        n = n - 1
        m *= n
    end
    return m
end

function BMatrix(j, G)
    # This function constructs the matrix B from the proof of Theorem 4 in the paper.
    Q̄ = algebraic_closure(QQ)
    R, (x, y1, y2, y3) = polynomial_ring(QQ, [:x, :y1, :y2, :y3])
    S, (s, t) = polynomial_ring(QQ, [:s, :t])
    
    MS = matrix_space(Q̄, 2j+1, 2j+1)
    B = zero(MS)

    D = copy(G)
    for k ∈ 1:hn-j
        D = derivative(derivative(D, x), y3) - derivative(derivative(D, y1), y2)
    end
    F = evaluate(D, [1,s,t,s*t])    

    for k ∈ 1:2j+1
        m = k-j-1
        for k̃ ∈ 1:2j+1
            m̃ = k̃-j-1
            B[k, k̃] = Q̄(factorial(QQ(2j)) / (QQ(2)^hn * factorial(QQ(n))))
            B[k, k̃] *= Q̄(coeff(F, [j+m, j+m̃]))
            B[k, k̃] /= sqrt(Q̄(number_of_combinations(2j, j+m) * number_of_combinations(2j, j+m̃)))
        end
    end
    return B
end

function checknonnegativity(G)
    for j ∈ 0:hn
        println("spin sector j= ", j, "\n")
        B = BMatrix(j, G)
        if iszero(B)
            println("Bⱼ is zero")
        else
            eigs = eigenvalues_with_multiplicities(B)
            println("Eigenvalues of Bⱼ with multiplicity:")
            println(eigs)
            if any(isnegative(e[1]) for e ∈ eigs)
                println("ALERT: negative eigenvalues at j=$(j)!")
                break
            else
                println("All eigevalues are nonnegative")
            end
        end
        println("\n\n")
    end
end

#G = cssweightenumeratorsystem()
#checknonnegativity(G)