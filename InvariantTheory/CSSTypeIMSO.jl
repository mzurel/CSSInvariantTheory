using Oscar
using LinearAlgebra

include("covariants.jl")

function genus2cliffordweilgroup()
    K, z = cyclotomic_field(8, "z")
    j = z^2
    sqrt2 = z + inv(z)

    binarymacwilliams = K(1//sqrt2) * matrix(K, [
        [ 1, 1, 0, 0],
        [ 1,-1, 0, 0],
        [ 0, 0, 1, 1],
        [ 0, 0, 1,-1]
    ])

    evenweights = diagonal_matrix(K, K.([1,-1,1,-1]))

    facegate = matrix(K, [
        [1,0,0,0],
        [0,0,1,0],
        [0,0,0,1],
        [0,1,0,0]
    ])

    hadamardgate = matrix(K, [
        [1,0,0,0],
        [0,0,1,0],
        [0,1,0,0],
        [0,0,0,1]
    ])

    gens = [binarymacwilliams, evenweights, facegate, hadamardgate]
    G = matrix_group(gens)
    return G
end

function genus2covariants(G)
    # The marked degree counts only the physical coordinates, not the marker.
    M0, M1, M1twisted = markedmolienseries(G)
    return M0, M1, M1twisted
end

function paperhilbertseries(t)
    Δ = (1-t^2)*(1-t^8)*(1-t^12)*(1-t^24)

    M0 = (1+t^18)//Δ
    M1 = (t+t^7+t^11+2*t^17+t^19+t^23+t^25)//Δ
    return M0, M1, M1
end

function paperexamples()
    R, (x,y1,y2,y3) = polynomial_ring(QQ, [:x,:y1,:y2,:y3])

    i2 = x^2 + y1^2 + y2^2 + y3^2
    e8 = x^8 + 14*x^4*y1^4 + 14*x^4*y2^4 + 14*x^4*y3^4 + 168*x^2*y1^2*y2^2*y3^2 + y1^8 + 14*y1^4*y2^4 + 14*y1^4*y3^4 + y2^8 + 14*y2^4*y3^4 + y3^8

    # Coefficient vectors: W(x;z) = z0*F[1] + ... + z3*F[4].
    Fs = Dict(
        "n1" => [x,y1,y2,y3],
        "n3" => [i2*v for v ∈ gens(R)],
        "n7" => [1//8 * derivative(e8, j) for j ∈ 1:4]
    )
    return Fs
end

function codeexamples()
    R, (x,y1,y2,y3) = polynomial_ring(QQ, [:x,:y1,:y2,:y3])

    D1 = zeros(Int, 0, 1)
    D3 = [1 1 0]
    D7 = [
        1 0 1 0 1 0 1;
        0 1 1 0 0 1 1;
        0 0 0 1 1 1 1
    ]

    Fs = Dict(
        "n1" => markedenumerator(D1, ones(Int, 1), 2, R),
        "n3" => markedenumerator(D3, ones(Int, 3), 2, R),
        "n7" => markedenumerator(D7, ones(Int, 7), 2, R)
    )
    return Fs
end

function main()
    G = genus2cliffordweilgroup()
    @assert order(G) == 2304
    println("The genus-2 Clifford-Weil group has order: ", order(G))

    M0, M1, M1twisted = genus2covariants(G)
    t = gen(base_ring(parent(M0)))
    B0, B1, B1twisted = paperhilbertseries(t)

    @assert M0 == B0
    @assert M1 == B1
    @assert M1twisted == B1twisted

    println("The invariant Molien series is: ", M0)
    println("The marked Molien series is: ", M1)
    println("The twisted marked series is the same because the group is real.")
    # These are degrees from the Hilbert numerator, not an explicit basis.
    println("The covariant degrees over primaries of degrees [2,8,12,24] are [1,7,11,17,17,19,23,25].")

    Fs = codeexamples()
    BFs = paperexamples()

    # Compare direct code enumeration with the marked formulas in the paper.
    for k ∈ ["n1", "n3", "n7"]
        @assert Fs[k] == BFs[k]
        @assert checkcovariant(G, Fs[k])
        @assert checkcovariant(G, Fs[k]; twisted=true)
        @assert checkmacwilliams(Fs[k], 2)
    end

    println("The marked enumerators are: ")
    for k ∈ ["n1", "n3", "n7"]
        println("$k = ", Fs[k], '\n')
    end

    HFs = Dict(k => hammingrestriction(Fs[k]) for k ∈ keys(Fs))
    RH = parent(first(HFs["n1"]))
    x, y = gens(RH)
    @assert HFs["n1"] == [x,y,y,y]
    @assert HFs["n3"] == [(x^2+3*y^2)*v for v ∈ [x,y,y,y]]
    @assert HFs["n7"][1] == x^7 + 21*x^3*y^4 + 42*x*y^6
    @assert all(f == 7*x^4*y^3 + 42*x^2*y^5 + 15*y^7 for f ∈ HFs["n7"][2:4])

    println("After reducing the physical variables to Hamming weight enumerators,")
    println("the marked sectors become: ")
    for k ∈ ["n1", "n3", "n7"]
        println("$k = ", HFs[k], '\n')
    end

    println("All Type I maximal self-orthogonal checks passed.")
end

main()
