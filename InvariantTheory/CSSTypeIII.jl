using Oscar
using LinearAlgebra

include("tests.jl")

function genus1cliffordweilgroup()
    K, z = cyclotomic_field(12)
    ω = z^4
    j = z^3
    sqrt3 = -j * (ω - ω^(-1))

    macwilliams = K(1//sqrt3) * matrix(K, [
        [1, 1,   1  ],
        [1, ω,   ω^2],
        [1, ω^2, ω  ]
    ])

    divisibility = diagonal_matrix(K, K.([1, ω, ω]))

    swap = matrix(K, [
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0]
    ])

    gens = [macwilliams, swap, divisibility]
    G = matrix_group(gens)
    return G
end

function genus2cliffordweilgroup()
    K, z = cyclotomic_field(12)
    ω = z^4
    j = z^3
    sqrt3 = -j * (ω - ω^(-1))

    alphabet = [(a,b) for b ∈ [0,1,2] for a ∈ [0,1,2]]
    index(a,b) = 1 + mod(a, 3) + 3*mod(b, 3)

    macwilliams = block_diagonal_matrix(repeat([K(1/sqrt3) * matrix(K, [[1,1,1],[1,ω^2,ω],[1,ω,ω^2]])], 3))

    divisibility = diagonal_matrix(K, K.([1,ω,ω,1,ω,ω,1,ω,ω]))

    H = permutation_matrix(K, [index(b,a) for (a,b) ∈ alphabet])
    F = permutation_matrix(K, [index(a-b,a+b) for (a,b) ∈ alphabet])

    gens = [macwilliams,divisibility,H,F]
    G = matrix_group(gens)
    return G
end

function reducedcliffordweilgroup()
    K, ω = cyclotomic_field(3)
    #K, z = cyclotomic_field(12)
    #ω = z^4
    #j = z^3
    #sqrt3 = -j * (ω - ω^(-1))

    M5 = K(1//3) * matrix(K, [
        [1,  2,  2,  2,  2],
        [1, -1,  2, -1, -1],
        [1,  2, -1, -1, -1],
        [1, -1, -1, -1,  2],
        [1, -1, -1,  2, -1]
    ])

    #F5 = K(1//sqrt3) * matrix(K, [
    #    [1,  2, 0, 0, 0],
    #    [1, -1, 0, 0, 0],
    #    [0,  0, 1, 1, 1],
    #    [0,  0, 1, ω^2, ω],
    #    [0,  0, 1, ω, ω^2]
    #])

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
    #gens = [F5,DX3,DZ3,SA,SB]
    
    G = matrix_group(gens)
    return G
end

function reducedinvariantring(G)
    R, (x,y1,y2,y3,y4) = polynomial_ring(QQ, [:x,:y1,:y2,:y3,:y4])

    IR = invariant_ring(G)
    PIs = primary_invariants(IR)
    SIs = secondary_invariants(IR)

    PIs = [change_base_ring(QQ, f; parent=R) for f ∈ PIs]
    SIs = [change_base_ring(QQ, f; parent=R) for f ∈ SIs]
    return IR, PIs, SIs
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

function main()
    G = reducedcliffordweilgroup()
    println("Clifford-Weil group has order: ", order(G))

    IR, PIs, SIs = reducedinvariantring(G)
    BPIs, BSIs = simplifiedreducedinvariants()

    @assert checkinvariants(G, PIs, SIs, [values(BPIs)...], [values(BSIs)...])

    println("Molien series is: ", molien_series(IR))

    println("Primary invariants are: ")
    for k ∈ keys(BPIs)
        println("$k = ", BPIs[k], '\n')
    end

    println("Secondary invariants are: ")
    for k ∈ keys(BSIs)
        println("$k = ", BSIs[k], '\n')
    end

    RH, (x,y) = polynomial_ring(QQ, [:x,:y])
    HPIs = Dict( k => evaluate(BPIs[k], [x,y,y,y,y]) for k ∈ keys(BPIs) )
    HSIs = Dict( k => evaluate(BSIs[k], [x,y,y,y,y]) for k ∈ keys(BSIs) )

    println("After reducing to Hamming weight enumerators by evaluating at W(x,y,y,y,y),")
    println("the primary invariants become: ")
    for k ∈ keys(HPIs)
        println("$k = ", HPIs[k], '\n')
    end

    println("and the secondary invariants become: ")
    for k ∈ keys(HSIs)
        println("$k=", HSIs[k], '\n')
    end

    independent, relations = is_algebraically_independent_with_relations(
        [HPIs["H10"], HPIs["H12"], HPIs["H18"], HPIs["H6"], HPIs["H4"]]
    )
    @assert !independent
    @assert is_algebraically_independent([HPIs["H4"], HPIs["H6"]])

    T = base_ring(relations)
    t1, t2, t3, t4, t5 = gens(T)
    ordering = wdegrevlex(T, [5,6,9,3,2])
    leadingideal = leading_ideal(relations; ordering=ordering)

    expected = ideal(T, [
        t1^3, t1^2*t2, t1*t3,
        t2^2, t2*t3,
        t3^2
    ])

    @assert leadingideal == expected

    print("The result is ℚ[h₄,h₆] ⊕ h₁₀ℚ[h₄,h₆] ⊕ h₁₂ℚ[h₄,h₆] ⊕ h₁₈ℚ[h₄,h₆] ⊕ h₁₀²ℚ[h₄,h₆] ⊕ h₁₀h₁₂ℚ[h₄,h₆].")
end

main()

