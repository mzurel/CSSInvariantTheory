# A marked enumerator is represented by its coefficient vector F:
# W(x;z) = sum(z[i]*F[i] for i in eachindex(F)).
# Its degree is the degree in x, so the marked coordinate is not counted.

function markedmolienseries(G)
    K = base_ring(G)
    conjugate = complex_conjugation(K)
    S, t = polynomial_ring(K, "t")
    L = fraction_field(S)

    ordinary = zero(L)
    untwisted = zero(L)
    twisted = zero(L)
    classsize = ZZ(0)

    # Sum over conjugacy classes, retaining the trace of this representation.
    for C ∈ conjugacy_classes(G)
        A = matrix(representative(C))
        m = nrows(A)
        c = charpoly(S, A)
        detfactor = sum(coeff(c, m-j)*t^j for j ∈ 0:m)
        size = ZZ(length(C))
        term = L(S(K(size))) / L(detfactor)

        ordinary += term
        untwisted += tr(A)*term
        twisted += conjugate(tr(A))*term
        classsize += size
    end

    @assert classsize == order(G)
    ordinary /= K(classsize)
    untwisted /= K(classsize)
    twisted /= K(classsize)

    # These representations have rational Hilbert series. Normalize before
    # changing coefficient fields; no floating-point reconstruction is used.
    T, u = polynomial_ring(QQ, "t")
    Q = fraction_field(T)

    function rationalseries(f)
        iszero(f) && return zero(Q)
        a = numerator(f)
        b = denominator(f)
        scale = inv(leading_coefficient(b))
        a *= scale
        b *= scale
        aa = T([QQ(coeff(a, i)) for i ∈ 0:degree(a)])
        bb = T([QQ(coeff(b, i)) for i ∈ 0:degree(b)])
        return Q(aa) / Q(bb)
    end

    return rationalseries(ordinary), rationalseries(untwisted), rationalseries(twisted)
end

function checkinvariant(G, f)
    R = parent(f)
    K = base_ring(G)
    S, xs = polynomial_ring(K, [Symbol(string(x)) for x ∈ gens(R)])
    fK = change_base_ring(K, f; parent=S)

    for g ∈ gens(G)
        A = matrix(g)
        @assert nrows(A) == length(xs)
        images = [sum(A[i,j]*xs[j] for j ∈ eachindex(xs)) for i ∈ eachindex(xs)]
        evaluate(fK, images) == fK || return false
    end

    return true
end

function checkcovariant(G, F; twisted=false)
    R = parent(first(F))
    @assert all(parent(f) == R for f ∈ F)
    K = base_ring(G)
    conjugate = complex_conjugation(K)
    S, xs = polynomial_ring(K, [Symbol(string(x)) for x ∈ gens(R)])
    @assert length(F) == length(xs)
    FK = [change_base_ring(K, f; parent=S) for f ∈ F]

    for g ∈ gens(G)
        A = matrix(g)
        @assert nrows(A) == length(F)
        B = twisted ? map_entries(conjugate, A) : A
        images = [sum(A[i,j]*xs[j] for j ∈ eachindex(xs)) for i ∈ eachindex(xs)]
        transformed = [evaluate(f, images) for f ∈ FK]

        # W(Ax;Bz) = z^T B^T F(Ax), so the transpose belongs here.
        for i ∈ eachindex(FK)
            sum(B[j,i]*transformed[j] for j ∈ eachindex(FK)) == FK[i] || return false
        end
    end

    return true
end

function codelabel(a::Int, b::Int, p::Int)
    if p == 2
        return 1 + a + 2*b
    elseif p == 3
        a == 0 && b == 0 && return 1
        b == 0 && return 2
        a == 0 && return 3
        a == b && return 4
        return 5
    end

    throw(ArgumentError("The scripts use p=2 or p=3."))
end

function classicalcodewords(D, p::Int)
    k, n = size(D)
    words = Vector{Int}[]

    for a ∈ Iterators.product(ntuple(_ -> 0:p-1, k)...)
        word = [mod(sum((a[i]*Int(D[i,j]) for i ∈ 1:k); init=0), p) for j ∈ 1:n]
        push!(words, word)
    end

    return words
end

function markedenumerator(D, v, p::Int, R)
    k, n = size(D)
    xs = gens(R)
    m = p == 2 ? 4 : 5
    @assert p ∈ (2, 3)
    @assert length(xs) == m
    @assert isodd(n) && k == div(n-1, 2)
    @assert length(v) == n

    # Check the classical code and the chosen logical representative first.
    Fp = GF(p)
    A = zero_matrix(Fp, k, n)
    for i ∈ 1:k, j ∈ 1:n
        A[i,j] = Fp(D[i,j])
    end
    @assert rank(A) == k
    @assert iszero(A*transpose(A))
    @assert all(mod(sum(Int(D[i,j])*Int(v[j]) for j ∈ 1:n), p) == 0 for i ∈ 1:k)
    norm = mod(sum(Int(v[j])^2 for j ∈ 1:n), p)
    @assert norm != 0
    if p == 3
        @assert norm == (mod(n, 4) == 3 ? 2 : 1)
    end

    words = classicalcodewords(D, p)
    F = [zero(R) for _ ∈ 1:m]

    # Appended coordinates a,b specify the two cosets D+a*v and D+b*v.
    # In the ternary case the opposite pairs are BOTH counted: F[2:5]
    # are sums of two logical-coset enumerators, not their averages.
    for a ∈ 0:p-1, b ∈ 0:p-1
        ell = codelabel(a, b, p)
        counts = Dict{Tuple,Int}()

        for u ∈ words, w ∈ words
            exponents = zeros(Int, m)
            for j ∈ 1:n
                uj = mod(u[j] + a*Int(v[j]), p)
                wj = mod(w[j] + b*Int(v[j]), p)
                exponents[codelabel(uj, wj, p)] += 1
            end
            e = Tuple(exponents)
            counts[e] = get(counts, e, 0) + 1
        end

        for (e, c) ∈ counts
            F[ell] += c*prod(xs[j]^e[j] for j ∈ 1:m)
        end
    end

    @assert all(total_degree(f) == n for f ∈ F)
    @assert evaluate(F[1], fill(QQ(1), m)) == ZZ(p)^(n-1)
    @assert all(evaluate(F[j], fill(QQ(1), m)) == (p-1)*ZZ(p)^(n-1) for j ∈ 2:m)
    @assert sum(evaluate(f, fill(QQ(1), m)) for f ∈ F) == ZZ(p)^(n+1)
    return F
end

function hammingrestriction(F)
    R, (x,y) = polynomial_ring(QQ, [:x,:y])
    images = [x, fill(y, length(F)-1)...]
    return [evaluate(f, images) for f ∈ F]
end

function checkmacwilliams(F, p::Int)
    H = hammingrestriction(F)
    R = parent(first(H))
    x, y = gens(R)
    n = Int(total_degree(H[1]))
    transform = evaluate(H[1], [x + (p^2-1)*y, x-y])
    return ZZ(p)^(n-1)*sum(H) == transform
end

function hilbertcoefficients(f, n::Int)
    @assert n >= 0
    a = numerator(f)
    b = denominator(f)
    @assert !iszero(coeff(b, 0))
    cs = [QQ(0) for _ ∈ 0:n]

    for d ∈ 0:n
        value = coeff(a, d)
        for j ∈ 1:min(d, degree(b))
            value -= coeff(b, j)*cs[d-j+1]
        end
        cs[d+1] = QQ(value/coeff(b, 0))
        @assert denominator(cs[d+1]) == 1 && cs[d+1] >= 0
    end

    return cs
end
