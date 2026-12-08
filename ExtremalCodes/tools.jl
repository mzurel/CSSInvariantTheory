function homogeneousexponentvectors(
    degrees::Vector{Int64},
    target_degree::Int64,
)
    return Channel{Vector{Int}}(0) do channel
        exponents = zeros(Int, length(degrees))

        function enumerate!(i::Int, remaining::Int)
            if i > length(degrees)
                remaining == 0 && put!(channel, copy(exponents))
                return
            end

            for aᵢ in 0:div(remaining, degrees[i])
                exponents[i] = aᵢ
                enumerate!(i + 1, remaining - aᵢ * degrees[i])
            end

            exponents[i] = 0
        end

        enumerate!(1, Int(target_degree))
    end
end

function degreeninvariants(primaries, secondaries, n::Integer)
    primarydegrees = Int[total_degree(p) for p in primaries]
    basispolynomials = typeof(first(primaries))[]
    for s ∈ secondaries
        for exponents ∈ homogeneousexponentvectors(primarydegrees, n-total_degree(s))
            f = s
            for i ∈ eachindex(primaries)
                exponents[i] == 0 || (f *= primaries[i]^exponents[i])
            end
            push!(basispolynomials, f)
        end
    end

    println("Dimension of degree-$n invariant space: ", length(basispolynomials))
    return basispolynomials
end

function lowweightexponentvectors(n::Integer, d::Integer)
    n >= 0 || throw(ArgumentError("n must be nonnegative"))
    1 <= d <= n + 1 || throw(ArgumentError(
        "minimum distance must lie between 1 and n+1"
    ))

    exponents = Vector{Int}[[Int(n),0,0,0]]
    for a ∈ 0:n
        for b ∈ 0:n-a
            for c ∈ 0:n-a-b
                if (0 < a+b < d) || (0 < a+c < d) || (0 < b+c < d)
                    push!(exponents, [Int(n)-a-b-c,a,b,c])
                end
            end
        end
    end

    return exponents
end