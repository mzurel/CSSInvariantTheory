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

    doublyevenweights = diagonal_matrix(K, K.([1,j,1,j]))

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

    gens = [binarymacwilliams, doublyevenweights, facegate, hadamardgate]
    G = matrix_group(gens)
    return G
end

function genus2covariants(G)
    # The same group acts differently on the distinguished coordinate.
    M0, M1, M1twisted = markedmolienseries(G)
    return M0, M1, M1twisted
end

function paperhilbertseries(t)
    Δ = (1-t^8)*(1-t^24)^2*(1-t^40)

    M0 = (1+t^32)//Δ
    M1 = (t^7+2*t^23+2*t^31+2*t^39+t^55)//Δ
    M1twisted = (t+t^17+t^25+2*t^33+t^41+2*t^49)//Δ
    return M0, M1, M1twisted
end

function paperexamples()
    R, (x,y1,y2,y3) = polynomial_ring(QQ, [:x,:y1,:y2,:y3])

    e8 = x^8 + 14*x^4*y1^4 + 14*x^4*y2^4 + 14*x^4*y3^4 + 168*x^2*y1^2*y2^2*y3^2 + y1^8 + 14*y1^4*y2^4 + 14*y1^4*y3^4 + y2^8 + 14*y2^4*y3^4 + y3^8

    # For the Steane code the self-dual extension is coordinate transitive.
    Fs = Dict("n7" => [1//8 * derivative(e8, j) for j ∈ 1:4])
    Fstwisted = Dict(
        "n1" => [x,y1,y2,y3],
        "n9" => [e8*v for v ∈ gens(R)]
    )
    return Fs, Fstwisted
end

function codeexamples()
    R, (x,y1,y2,y3) = polynomial_ring(QQ, [:x,:y1,:y2,:y3])

    D7 = [
        1 0 1 0 1 0 1;
        0 1 1 0 0 1 1;
        0 0 0 1 1 1 1
    ]
    E8 = vcat(hcat(D7, zeros(Int, 3, 1)), ones(Int, 1, 8))
    D9 = hcat(E8, zeros(Int, 4, 1))

    Fs = Dict("n7" => markedenumerator(D7, ones(Int, 7), 2, R))
    Fstwisted = Dict(
        "n1" => markedenumerator(zeros(Int, 0, 1), ones(Int, 1), 2, R),
        "n9" => markedenumerator(D9, ones(Int, 9), 2, R)
    )
    return Fs, Fstwisted
end

function main()
    G = genus2cliffordweilgroup()
    @assert order(G) == 92160
    println("The genus-2 Clifford-Weil group has order: ", order(G))

    M0, M1, M1twisted = genus2covariants(G)
    t = gen(base_ring(parent(M0)))
    B0, B1, B1twisted = paperhilbertseries(t)

    @assert M0 == B0
    @assert M1 == B1
    @assert M1twisted == B1twisted

    println("The invariant Molien series is: ", M0)
    println("The untwisted marked Molien series (n ≡ 7 mod 8) is: ", M1)
    println("The twisted marked Molien series (n ≡ 1 mod 8) is: ", M1twisted)
    # These are degrees from the Hilbert numerator, not an explicit basis.
    println("Over primaries of degrees [8,24,24,40], the covariant degrees are:")
    println("untwisted: [7,23,23,31,31,39,39,55]")
    println("twisted: [1,17,25,33,33,41,49,49]")

    Fs, Fstwisted = codeexamples()
    BFs, BFstwisted = paperexamples()

    # Compare direct code enumeration with the marked formulas in the paper.
    @assert Fs["n7"] == BFs["n7"]
    @assert checkcovariant(G, Fs["n7"])
    @assert !checkcovariant(G, Fs["n7"]; twisted=true)
    @assert checkmacwilliams(Fs["n7"], 2)

    for k ∈ ["n1", "n9"]
        @assert Fstwisted[k] == BFstwisted[k]
        @assert checkcovariant(G, Fstwisted[k]; twisted=true)
        @assert !checkcovariant(G, Fstwisted[k])
        @assert checkmacwilliams(Fstwisted[k], 2)
    end

    println("The untwisted marked enumerator is: ")
    println("n7 = ", Fs["n7"], '\n')
    println("The twisted marked enumerators are: ")
    for k ∈ ["n1", "n9"]
        println("$k = ", Fstwisted[k], '\n')
    end

    HF7 = hammingrestriction(Fs["n7"])
    HF9 = hammingrestriction(Fstwisted["n9"])
    RH = parent(first(HF7))
    x, y = gens(RH)
    he8 = x^8 + 42*x^4*y^4 + 168*x^2*y^6 + 45*y^8

    @assert HF7[1] == x^7 + 21*x^3*y^4 + 42*x*y^6
    @assert all(f == 7*x^4*y^3 + 42*x^2*y^5 + 15*y^7 for f ∈ HF7[2:4])
    @assert HF9 == [he8*v for v ∈ [x,y,y,y]]

    println("After reducing the physical variables to Hamming weight enumerators,")
    println("the marked sectors become: ")
    println("n7 = ", HF7, '\n')
    println("n9 = ", HF9, '\n')

    println("All Type II maximal self-orthogonal checks passed.")
end

main()
