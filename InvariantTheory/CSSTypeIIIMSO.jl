using Oscar
using LinearAlgebra

include("covariants.jl")

function reducedcliffordweilgroup()
    K, ω = cyclotomic_field(3)

    M5 = K(1//3) * matrix(K, [
        [1,  2,  2,  2,  2],
        [1, -1,  2, -1, -1],
        [1,  2, -1, -1, -1],
        [1, -1, -1, -1,  2],
        [1, -1, -1,  2, -1]
    ])

    DX3 = diagonal_matrix(K, K.([1,ω,1,ω,ω]))
    DZ3 = diagonal_matrix(K, K.([1,1,ω,ω,ω]))

    SA = matrix(K, [
        [1,0,0,0,0],
        [0,1,0,0,0],
        [0,0,0,1,0],
        [0,0,0,0,1],
        [0,0,1,0,0]
    ])

    SB = matrix(K, [
        [1,0,0,0,0],
        [0,0,1,0,0],
        [0,1,0,0,0],
        [0,0,0,0,1],
        [0,0,0,1,0]
    ])

    gens = [M5,DX3,DZ3,SA,SB]
    
    G = matrix_group(gens)
    return G
end

function simplifiedreducedinvariants()
    R, (x, y1, y2, y3, y4) = polynomial_ring(QQ, [:x, :y1, :y2, :y3, :y4])

    # Monomial symmetric polynomial associated with a partition λ
    function monomial_symmetric(ys, λ::Int...)
        @assert length(λ) <= 4

        # Pad the partition with zeros
        p = (λ..., ntuple(_ -> 0, 4 - length(λ))...)

        # Generate all distinct permutations of the exponents
        exps = Set{NTuple{4,Int}}()

        for i in 1:4, j in 1:4, k in 1:4
            (i == j || i == k || j == k) && continue
            l = 10 - i - j - k
            push!(exps, (p[i], p[j], p[k], p[l]))
        end

        return sum(
           ys[1]^a * ys[2]^b * ys[3]^c * ys[4]^d
            for (a, b, c, d) in exps
        )
    end

    m(λ::Int...) = monomial_symmetric((y1, y2, y3, y4), λ...)

    H4 = x^4 + 8*x*m(3) + 48*m(1,1,1,1)
    H6 = x^6 - 20*x^3*m(3) + 360*x^2*m(1,1,1,1) + 80*m(3,3) - 8*m(6)
    H10 = x^6*m(1,1,1,1) - x^4*m(3,3) + x^3*m(4,1,1,1) + 9*x^2*m(2,2,2,2) - 6*x*m(3,3,3) + x*m(6,3) + 2*m(4,4,1,1) - 2*m(7,1,1,1)
    H12 = 3*x^8*m(1,1,1,1) + 5*x^6*m(3,3) - 33*x^5*m(4,1,1,1) + 243*x^4*m(2,2,2,2) - 102*x^3*m(3,3,3) - x^3*m(6,3) + 78*x^2*m(4,4,1,1) + 30*x^2*m(7,1,1,1) - 108*x*m(5,2,2,2) + 168*m(3,3,3,3) - 8*m(6,3,3) + 16*m(6,6) - 4*m(9,3)
    H18 = 3*x^10*m(2,2,2,2) - 4*x^9*m(3,3,3) + 6*x^8*m(4,4,1,1) - 18*x^7*m(5,2,2,2) + 96*x^6*m(3,3,3,3) + 10*x^6*m(6,3,3) - x^6*m(6,6) - 90*x^5*m(4,4,4,1) - 12*x^5*m(7,4,1,1) + 108*x^4*m(5,5,2,2) + 27*x^4*m(8,2,2,2) - 168*x^3*m(6,3,3,3) + 4*x^3*m(6,6,3) - 8*x^3*m(9,3,3) + 2*x^3*m(9,6) + 315*x^2*m(4,4,4,4) + 12*x^2*m(7,4,4,1) - 24*x^2*m(7,7,1,1) + 6*x^2*m(10,4,1,1) - 72*x*m(5,5,5,2) + 18*x*m(8,5,2,2) - 12*x*m(11,2,2,2) + 8*m(6,6,3,3) + 6*m(6,6,6) - 8*m(9,3,3,3) - 2*m(9,6,3) + 2*m(9,9) + 2*m(12,3,3) - m(12,6)
    
    Hs = Dict(
        "H4" => H4,
        "H6" => H6,
        "H10" => H10,
        "H12" => H12,
        "H18" => H18
    )
    return Hs, Dict("1" => one(R))
end

function reducedcovariants(G)
    BPIs, BSIs = simplifiedreducedinvariants()
    R = parent(BPIs["H4"])
    xs = gens(R)
    H4 = BPIs["H4"]
    H6 = BPIs["H6"]

    # Untwisted covariants: Solomon's differentials of the basic invariants.
    Cs = Dict(
        "dH4" => [derivative(BPIs["H4"], i) for i ∈ 1:5],
        "dH6" => [derivative(BPIs["H6"], i) for i ∈ 1:5],
        "dH10" => [derivative(BPIs["H10"], i) for i ∈ 1:5],
        "dH12" => [derivative(BPIs["H12"], i) for i ∈ 1:5],
        "dH18" => [derivative(BPIs["H18"], i) for i ∈ 1:5]
    )

    # The group preserves the Hermitian form diag(1,2,2,2,2).
    # Raising all four indices of the conjugate fourth derivative of H4
    # gives an invariant contravariant tensor. H4 has rational coefficients,
    # so conjugation does not change that tensor.
    weights = [1,2,2,2,2]
    K = base_ring(G)
    conjugate = complex_conjugation(K)
    metric = diagonal_matrix(K, K.(weights))
    for g ∈ gens(G)
        A = matrix(g)
        @assert transpose(map_entries(conjugate, A))*metric*A == metric
    end

    dH4 = Cs["dH4"]
    dH6 = Cs["dH6"]
    ddH6 = [derivative(dH6[i], j) for i ∈ 1:5, j ∈ 1:5]
    V7 = [zero(R) for _ ∈ 1:5]
    V9 = [zero(R) for _ ∈ 1:5]
    V13 = [zero(R) for _ ∈ 1:5]
    V15 = [zero(R) for _ ∈ 1:5]

    for i ∈ 1:5, j ∈ 1:5, k ∈ 1:5, l ∈ 1:5
        tensor = derivative(derivative(derivative(derivative(H4, i), j), k), l)
        iszero(tensor) && continue
        tensor *= QQ(1//(weights[i]*weights[j]*weights[k]*weights[l]))
        V7[i] += tensor*ddH6[j,k]*dH4[l]
        V9[i] += tensor*dH4[j]*dH4[k]*dH4[l]
        V13[i] += tensor*dH4[j]*dH6[k]*dH6[l]
        V15[i] += tensor*dH6[j]*dH6[k]*dH6[l]
    end

    # Multiplication by the metric converts equivariant vectors to the
    # coefficient vectors of W(gx;conj(g)z)=W(x;z). Normalize their content.
    TCs = Dict(
        "C1" => [weights[i]*xs[i] for i ∈ 1:5],
        "C7" => [QQ(1//2880)*weights[i]*V7[i] for i ∈ 1:5],
        "C9" => [QQ(1//1536)*weights[i]*V9[i] for i ∈ 1:5],
        "C13" => [QQ(1//3456)*weights[i]*V13[i] for i ∈ 1:5],
        "C15" => [QQ(1//5184)*weights[i]*V15[i] for i ∈ 1:5]
    )

    return BPIs, Cs, TCs
end

function physicalhilbertseries(M, residue::Int)
    @assert residue ∈ (1, 3)
    a = numerator(M)
    b = denominator(M)
    R = parent(a)
    t = gen(R)
    L = parent(M)
    @assert all(iszero(coeff(a, j)) for j ∈ 0:2:degree(a))
    @assert all(iszero(coeff(b, j)) for j ∈ 1:2:degree(b))

    # For an odd series t*A(t^2), replace A(t^2) by A(-t^2).
    # This separates n=1 and n=3 modulo 4 without extending QQ.
    aa = zero(R)
    bb = zero(R)
    for j ∈ 1:2:degree(a)
        aa += (-1)^div(j-1, 2)*coeff(a, j)*t^j
    end
    for j ∈ 0:2:degree(b)
        bb += (-1)^div(j, 2)*coeff(b, j)*t^j
    end
    alternate = L(aa)/L(bb)
    return QQ(1//2)*(M + (residue == 1 ? alternate : -alternate))
end

function main()
    G = reducedcliffordweilgroup()
    println("The reduced Clifford-Weil group has order: ", order(G))
    @assert order(G) == 51840

    M, C, TC = markedmolienseries(G)
    t = gen(parent(numerator(M)))
    L = parent(M)
    Δ = (1-t^4)*(1-t^6)*(1-t^10)*(1-t^12)*(1-t^18)
    @assert M == L(1)/L(Δ)
    @assert C == L(t^3+t^5+t^9+t^11+t^17)/L(Δ)
    @assert TC == L(t+t^7+t^9+t^13+t^15)/L(Δ)

    println("The Molien series is: ", M)
    println("The untwisted covariant series is: ", C)
    println("The twisted covariant series is: ", TC)

    BPIs, Cs, TCs = reducedcovariants(G)
    pnames = ["H4", "H6", "H10", "H12", "H18"]
    cnames = ["dH4", "dH6", "dH10", "dH12", "dH18"]
    tcnames = ["C1", "C7", "C9", "C13", "C15"]
    @assert [total_degree(BPIs[k]) for k ∈ pnames] == [4,6,10,12,18]
    @assert prod(total_degree(BPIs[k]) for k ∈ pnames) == order(G)

    for k ∈ pnames
        @assert checkinvariant(G, BPIs[k])
    end
    for (k, d) ∈ zip(cnames, [3,5,9,11,17])
        @assert all(iszero(f) || total_degree(f) == d for f ∈ Cs[k])
        @assert checkcovariant(G, Cs[k])
    end
    for (k, d) ∈ zip(tcnames, [1,7,9,13,15])
        @assert all(iszero(f) || total_degree(f) == d for f ∈ TCs[k])
        @assert checkcovariant(G, TCs[k]; twisted=true)
    end

    # A nonzero determinant at one exact point proves independence over
    # QQ(x,y1,y2,y3,y4), hence over the invariant ring. Together with the
    # exact Hilbert series above, this proves both free-module decompositions.
    point = QQ.([1,2,3,4,5])
    J = matrix(QQ, [[evaluate(Cs[k][i], point) for k ∈ cnames] for i ∈ 1:5])
    TJ = matrix(QQ, [[evaluate(TCs[k][i], point) for k ∈ tcnames] for i ∈ 1:5])
    @assert !iszero(det(J))
    @assert det(TJ) == QQ(ZZ("23932769306820161490779630745022793515008"))
    println("The five untwisted and five twisted generators form free bases.")

    println("The untwisted covariant generators, as coefficient vectors in z, are: ")
    for k ∈ cnames
        println("$k = ", Cs[k], '\n')
    end
    println("The twisted covariant generators, as coefficient vectors in z, are: ")
    for k ∈ tcnames
        println("$k = ", TCs[k], '\n')
    end

    # The reflection group alone allows both odd residue classes. Actual
    # untwisted codes have n=3 (mod 4), and twisted codes n=1 (mod 4).
    PC = physicalhilbertseries(C, 3)
    PTC = physicalhilbertseries(TC, 1)
    cs = hilbertcoefficients(C, 60)
    tcs = hilbertcoefficients(TC, 60)
    pcs = hilbertcoefficients(PC, 60)
    ptcs = hilbertcoefficients(PTC, 60)
    @assert all(pcs[n+1] == (mod(n,4) == 3 ? cs[n+1] : 0) for n ∈ 0:60)
    @assert all(ptcs[n+1] == (mod(n,4) == 1 ? tcs[n+1] : 0) for n ∈ 0:60)
    println("For actual codes, retain n=3 mod 4 in the untwisted series and n=1 mod 4 in the twisted series.")
    println("The corresponding Hilbert series are: ", PC, " and ", PTC)

    R = parent(BPIs["H4"])
    xs = gens(R)

    # n=1: D={0}. Each nonzero line combines two opposite logical cosets.
    C1 = markedenumerator(zeros(Int, 0, 1), [1], 3, R)
    @assert C1 == TCs["C1"]
    @assert C1 == [xs[1], 2*xs[2], 2*xs[3], 2*xs[4], 2*xs[5]]
    @assert checkcovariant(G, C1; twisted=true)
    @assert checkmacwilliams(C1, 3)

    # n=3: shorten the tetracode. The logical representative has norm -1.
    # For ternary codes it cannot in general be chosen as the all-ones vector.
    D3 = [1 1 1]
    C3 = markedenumerator(D3, [1,-1,0], 3, R)
    @assert C3 == [QQ(1//4)*f for f ∈ Cs["dH4"]]
    @assert checkcovariant(G, C3)
    @assert checkmacwilliams(C3, 3)

    # n=5: the tetracode plus a zero coordinate, with logical norm +1.
    D5 = [1 1 1 0 0; 1 -1 0 1 0]
    C5 = markedenumerator(D5, [0,0,0,0,1], 3, R)
    @assert C5 == [BPIs["H4"]*f for f ∈ C1]
    @assert checkcovariant(G, C5; twisted=true)
    @assert checkmacwilliams(C5, 3)
    println("The n=1, n=3, and n=5 marked code enumerators satisfy the expected covariance laws.")

    println("After reducing to Pauli Hamming weight enumerators at W(x,y,y,y,y;z),")
    for (k, F) ∈ [("n=1", C1), ("n=3", C3), ("n=5", C5)]
        H = hammingrestriction(F)
        println("$k stabilizer enumerator = ", H[1])
        println("$k logical-sector enumerators = ", H[2:end])
        println("$k normalizer enumerator = ", sum(H), '\n')
    end
end

main()
