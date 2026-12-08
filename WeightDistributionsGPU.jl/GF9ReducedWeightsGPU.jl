module GF9WeightsGPU

using StaticArrays
using CUDA
using Oscar

export partialfivevariableweightenumerator

const q = 9
const nclasses = 4                  # nonzero classes modulo sign
const nvars = nclasses + 1
const F, a = finite_field(q, "a")
const MAXN = 128


## ---------------------------------- ##
## Encode GF(9) elements as 0x00:0x08 ##
## ---------------------------------- ##

const fqtou8 = Dict{FqFieldElem,UInt8}(
    e => UInt8(i-1) for (i,e) in enumerate(collect(F))
)
const u8tofq = Dict{UInt8,FqFieldElem}(
    fqtou8[k] => k for k in keys(fqtou8)
)

# The kernel uses byte zero for field zero. The fixed coefficient 0x01
# only needs to represent a nonzero field element, not necessarily one(F).
@assert fqtou8[zero(F)] == 0x00 "The field encoding must put zero first"

"""
    encodematrixu8(G::FqMatrix)

Take a Nemo matrix over GF9WeightsGPU.F and encode it as a UInt8 matrix.
"""
function encodematrixu8(G::FqMatrix)::Matrix{UInt8}
    k, n = size(G)
    M = Matrix{UInt8}(undef, k, n)
    for i in 1:k, j in 1:n
        M[i,j] = fqtou8[G[i,j]]
    end
    return M
end

function buildgfqtblsu8()::Tuple{Matrix{UInt8},Matrix{UInt8}}
    addtbl = Matrix{UInt8}(undef, q, q)
    multbl = Matrix{UInt8}(undef, q, q)
    @inbounds for i in 1:q, j in 1:q
        x = u8tofq[UInt8(i-1)]
        y = u8tofq[UInt8(j-1)]
        addtbl[i,j] = fqtou8[x + y]
        multbl[i,j] = fqtou8[x * y]
    end
    return addtbl, multbl
end

"""
    buildclasstblsu8()

Use the paper's identification u + a*w <-> (u,w). The five classes,
in variable order (x,y1,y2,y3,y4), are

    0, {+/-1}, {+/-a}, {+/-(1+a)}, {+/-(1-a)}.

Return a byte-to-class table (class zero for field zero), and the four
class permutations induced by scalar representatives 1,a,1+a,1-a.
Neither table assumes any particular byte ordering or polynomial for a.
"""
function buildclasstblsu8()::Tuple{Vector{UInt8},Matrix{UInt8}}
    representatives = [one(F), a, one(F)+a, one(F)-a]
    classtbl = zeros(UInt8, q)
    for i in 1:nclasses
        for e in (representatives[i], -representatives[i])
            classtbl[Int(fqtou8[e])+1] = UInt8(i)
        end
    end
    @assert all(x -> !iszero(x), classtbl[2:end]) "The four sign classes must partition the nonzeros"

    # classperms[source_class, scalar_class] = destination_class.
    classperms = Matrix{UInt8}(undef, nclasses, nclasses)
    for scalarclass in 1:nclasses, source in 1:nclasses
        product = representatives[scalarclass] * representatives[source]
        classperms[source, scalarclass] = classtbl[Int(fqtou8[product])+1]
    end
    return classtbl, classperms
end

@inline function gfqadd(x::UInt8, y::UInt8, addtbl)::UInt8
    return @inbounds addtbl[Int(x)+1, Int(y)+1]
end

@inline function gfqmul(x::UInt8, y::UInt8, multbl)::UInt8
    return @inbounds multbl[Int(x)+1, Int(y)+1]
end


## --------------------- ##
## Binomial coefficients ##
## --------------------- ##

"""
    buildbintbl(n, m=n)

Build binomial(i,j), for 0 <= i <= n and 0 <= j <= m.
The optional second argument permits a narrow composition-ranking table.
BigInt intermediates prevent signed-Int overflow before conversion.
"""
function buildbintbl(n, m=n)::Matrix{UInt64}
    bintbl = Matrix{UInt64}(undef, n+1, m+1)
    @inbounds for i in 0:n, j in 0:m
        bintbl[i+1,j+1] = UInt64(binomial(big(i), j))
    end
    return bintbl
end


## ----- ##
## Tools ##
## ----- ##

function unrankcombinations(n, k, r)
    mask = 0
    rem = k
    for pos = n-1:-1:0
        if rem == 0
            break
        end
        c = binomial(pos, rem)
        if r >= c
            mask |= 1 << pos
            r -= c
            rem -= 1
        end
    end
    return mask
end

"""
    complementarygenerators(G::FqMatrix)

Return G1=[I|A1] and G2=[A2|I] for a [2k,k] code whose first
and last k columns are information sets. This includes self-dual codes
when the first k columns form an information set.
"""
function complementarygenerators(G::FqMatrix)::Tuple{FqMatrix,FqMatrix}
    k, n = size(G)
    @assert n % 2 == 0 "Code length is not even"
    @assert k == div(n, 2) "The algorithm requires a [2k,k] generator matrix"
    @assert rank(G) == k "Generator matrix is not full rank"
    @assert rank(G[:,1:k]) == k "First k columns are not an information set"
    @assert rank(G[:,k+1:end]) == k "Last k columns are not an information set"
    G1 = rref(G)[2]
    G2 = hcat(G1[:, k+1:end], G1[:, 1:k])
    G2 = rref(G2)[2]
    G2 = hcat(G2[:, k+1:end], G2[:, 1:k])
    return G1, G2
end

@inline function fmttime(secs::Real)
    s = max(0.0, float(secs))
    h = floor(Int, s / 3600)
    s -= 3600h
    m = floor(Int, s / 60)
    s -= 60m
    if h > 0
        return string(h, "h ", lpad(m, 2, '0'), "m ", lpad(round(Int, s), 2, '0'), "s")
    elseif m > 0
        return string(m, "m ", lpad(round(Int, s), 2, '0'), "s")
    else
        return string(round(Int, s), "s")
    end
end


## ----------------------------------------- ##
## Dense indexing of low-weight compositions ##
## ----------------------------------------- ##

# counts[i] is the multiplicity of NONZERO SIGN CLASS i, i=1,...,4.
# For s_i = counts[1] + ... + counts[i], the zero-based rank is
# sum_i binomial(s_i+i-1, i). With total weight <= ub this takes exactly
# binomial(ub+4,4) values. Return the one-based Julia array index.
@inline function compositionindex(counts, comptbl)::Int
    s = 0
    r = UInt64(0)
    @inbounds for i in 1:nclasses
        s += Int(counts[i])
        r += comptbl[s+i, i+1]
    end
    return Int(r) + 1
end

# Inverse of compositionindex, used only on the CPU. The input r is
# zero-based. The returned tuple includes the ACTUAL number of zeros,
# n-w, rather than the auxiliary stars-and-bars slack ub-w.
function compositionfromindex(r::UInt64, n::Int, ub::Int,
                              comptbl)::NTuple{nvars,Int}
    bars = MVector{nclasses,Int}(undef)
    rem = nclasses
    @inbounds for pos in ub+nclasses-1:-1:0
        if rem == 0
            break
        end
        c = comptbl[pos+1, rem+1]
        if r >= c
            bars[rem] = pos
            r -= c
            rem -= 1
        end
    end

    counts = MVector{nvars,Int}(undef)
    counts[2] = bars[1]
    w = counts[2]
    @inbounds for i in 2:nclasses
        counts[i+1] = bars[i] - bars[i-1] - 1
        w += counts[i+1]
    end
    counts[1] = n-w
    return Tuple(counts)
end


## --------------------------------------------------------- ##
## GPU kernel for computing compositions of low-weight words ##
## --------------------------------------------------------- ##

function partialweightskernel(Gt::CuDeviceMatrix{UInt8},
                              addtbl::CuDeviceMatrix{UInt8},
                              multbl::CuDeviceMatrix{UInt8},
                              classtbl::CuDeviceVector{UInt8},
                              classperms::CuDeviceMatrix{UInt8},
                              bintbl::CuDeviceMatrix{UInt64},
                              comptbl::CuDeviceMatrix{UInt64},
                              hist::CuDeviceVector{UInt64},
                              k::Int, n::Int,
                              t::Int, ttotal::Int, ub::Int,
                              batchstart::UInt64, batchcount::UInt64,
                              strict::Bool)
    tid    = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

    idx   = batchstart + UInt64(tid - 1)
    final = batchstart + batchcount
    step  = UInt64(stride)

    cw = MVector{MAXN,UInt8}(undef)
    counts = MVector{nclasses,UInt8}(undef)
    scaled = MVector{nclasses,UInt8}(undef)
    @inbounds for j in 1:MAXN
        cw[j] = UInt8(0)
    end

    while idx < final
        @inbounds for j in 1:n
            cw[j] = UInt8(0)
        end
        @inbounds for j in 1:nclasses
            counts[j] = UInt8(0)
        end

        comb = div(idx, UInt64(q-1)^(t-1))
        coeffs = (idx % UInt64(q-1)^(t-1)) << 3

        rem = t
        @inbounds for pos in k-1:-1:0
            if rem == 0
                break
            end
            c = bintbl[pos+1,rem+1]
            if comb >= c
                i = pos + 1
                coeff = UInt8(coeffs & 0x07) + 0x01

                # Count the information-half symbols as well as the
                # computed half. Information-half zeros are implicit.
                counts[Int(classtbl[Int(coeff)+1])] += UInt8(1)

                for j in 1:k
                    prod = gfqmul(coeff, Gt[j,i], multbl)
                    old = cw[j]
                    new = gfqadd(old, prod, addtbl)
                    cw[j] = new
                end

                comb -= c
                rem -= 1
                coeffs = coeffs >>> 3
            end
        end

        w = t
        @inbounds for col in 1:k
            if cw[col] != 0
                w += 1
            end
        end

        if w <= ub && ((!strict && w >= 2t) || (strict && w > 2t))
            @inbounds for col in 1:k
                if cw[col] != 0
                    counts[Int(classtbl[Int(cw[col])+1])] += UInt8(1)
                end
            end

            # Expand all eight scalar multiples through four sign-class
            # representatives. lambda*c and -lambda*c have the same
            # composition, so each permutation contributes two words.
            @inbounds for scalarclass in 1:nclasses
                for source in 1:nclasses
                    dest = Int(classperms[source, scalarclass])
                    scaled[dest] = counts[source]
                end
                h = compositionindex(scaled, comptbl)
                CUDA.@atomic hist[h] += UInt64(2)
            end
        end

        idx += step
    end

    return
end


## ------------- ##
## Main function ##
## ------------- ##

"""
    partialfivevariableweightenumerator(G::FqMatrix, ub::Int64,
                                       batchsize::Int=10_000_000_000)

Compute all five-variable weight enumerator coefficients of G having Hamming
weight at most ub, by the Gaborit-Nedeloaia-Wassermann algorithm.
G must be over GF9WeightsGPU.F, have length n=2k <= MAXN, and
have its first and last k columns as information sets.

Return Dict{NTuple{5,Int},UInt64}. A key (m0,m1,m2,m3,m4) gives the
coefficient of x^m0*y1^m1*y2^m2*y3^m3*y4^m4, with symbol classes

    x: 0, y1: +/-1, y2: +/-a, y3: +/-(1+a), y4: +/-(1-a).

Missing keys have coefficient zero. The all-zero word is counted once.

The GPU histogram uses binomial(ub+4,4) UInt64 entries, and the final CPU
copy uses the same amount of memory, before conversion to the dictionary.
Only weights <= ub are stored, unlike the original weight-only routine.

Candidate totals are planned with BigInt. A conservative total-update
bound is checked against UInt64 to prevent histogram overflow, and each
per-half candidate count is checked against Int for safe kernel indexing.

Reference: https://doi.org/10.1109/TIT.2004.839522
"""
function partialfivevariableweightenumerator(G::FqMatrix, ub::Int64,
                                            batchsize::Int=10_000_000_000)
    k, n = size(G)
    ub >= 0 || throw(ArgumentError("ub must be nonnegative"))
    batchsize > 0 || throw(ArgumentError("batchsize must be positive"))
    n <= MAXN || throw(ArgumentError("Code length exceeds MAXN=$MAXN"))
    base_ring(G) === F || throw(ArgumentError("G must be over GF9WeightsGPU.F"))
    ub = min(n, 2k, ub)
    G1, G2 = complementarygenerators(G)

    zero_key = ntuple(i -> i == 1 ? n : 0, nvars)
    # Two complementary information sets exclude nonzero weight-one words.
    if ub < 2
        return Dict{NTuple{nvars,Int},UInt64}(zero_key => UInt64(1))
    end

    ttotals = BigInt[
        binomial(big(k), t) * big(q-1)^(t-1) for t in 1:fld(ub, 2)
    ]
    any(x -> x > typemax(Int), ttotals) &&
        throw(OverflowError("Per-half candidate count exceeds Int indexing"))
    total = 2 * big(q-1) * sum(ttotals)
    total <= typemax(UInt64) ||
        throw(OverflowError("Conservative update bound exceeds UInt64; reduce ub"))

    # The Int-sized candidate bound also makes the original packed
    # coefficient shift safe: any feasible t has 3t <= 63.
    nhist_big = binomial(big(ub+nclasses), nclasses)
    nhist_big <= typemax(Int) ||
        throw(OverflowError("Composition histogram exceeds Int indexing"))
    nhist = Int(nhist_big)
    println("Composition histogram: $nhist UInt64 bins (",
            round(8 * Float64(nhist) / 2.0^20; digits=2), " MiB)")

    A1u8 = encodematrixu8(G1[:, (k+1):end])
    A2u8 = encodematrixu8(G2[:, 1:k])

    addtbl, multbl = buildgfqtblsu8()
    classtbl, classperms = buildclasstblsu8()
    bintbl = buildbintbl(div(MAXN, 2))
    # Only columns 0:4 are needed. A full square table at this larger
    # row bound would contain unused binomial coefficients that overflow.
    comptbl = buildbintbl(ub+nclasses-1, nclasses)

    dA1tu8 = CuMatrix(permutedims(A1u8))
    dA2tu8 = CuMatrix(permutedims(A2u8))
    daddtbl = CuMatrix(addtbl)
    dmultbl = CuMatrix(multbl)
    dclasstbl = CuVector(classtbl)
    dclassperms = CuMatrix(classperms)
    dbintbl = CuMatrix(bintbl)
    dcomptbl = CuMatrix(comptbl)
    dhist = CUDA.zeros(UInt64, nhist)
    threads = 256

    for t in 1:fld(ub, 2)
        ttotal = Int(ttotals[t])
        ttotalcodewords = 2 * big(q-1) * ttotal

        println("t=$t start: idx-per-half=$ttotal, codewords-this-t=$ttotalcodewords, batchsize=$batchsize")
        tstart = time()
        processedidx = UInt64(0)

        batchstart = UInt64(0)
        while batchstart < UInt64(ttotal)
            batchcount = UInt64(min(batchsize, Int(UInt64(ttotal) - batchstart)))
            blocks = Int(min(UInt64(65535), cld(batchcount, UInt64(threads))))

            # First half (non-strict).
            @cuda threads=threads blocks=blocks partialweightskernel(
                dA1tu8, daddtbl, dmultbl, dclasstbl, dclassperms,
                dbintbl, dcomptbl, dhist,
                k, n, t, ttotal, ub,
                batchstart, batchcount,
                false
            )
            synchronize()

            # Second half (strict).
            @cuda threads=threads blocks=blocks partialweightskernel(
                dA2tu8, daddtbl, dmultbl, dclasstbl, dclassperms,
                dbintbl, dcomptbl, dhist,
                k, n, t, ttotal, ub,
                batchstart, batchcount,
                true
            )
            synchronize()

            processedidx += batchcount
            elapsed = time() - tstart
            frac = processedidx / UInt64(ttotal)
            eta = (frac > 0) ? elapsed * (1 / frac - 1) : Inf

            tcheckedcodewords = 2 * big(q-1) * processedidx
            println("t=$t progress: $(round(100*frac; digits=1))%  idx=$(processedidx)/$(ttotal)  codewords=$(tcheckedcodewords)/$(ttotalcodewords)  elapsed=$(fmttime(elapsed))  eta=$(fmttime(eta))")
            batchstart += batchcount
        end

        completed = 2 * big(q-1) * sum(ttotals[1:t])
        println("t=$t done. Overall checked: $completed / $total codewords ($(round(100 * completed / total))%)")
        println("Coefficients are now exact through weight $(min(ub, 2t+1)).")
    end

    # Transfer and decode once; copying this larger histogram after each
    # t would add unnecessary transfers. No GPU scalar indexing is used.
    hist = Array(dhist)
    hist[1] = UInt64(1)
    result = Dict{NTuple{nvars,Int},UInt64}()
    @inbounds for i in eachindex(hist)
        if hist[i] != 0
            key = compositionfromindex(UInt64(i-1), n, ub, comptbl)
            result[key] = hist[i]
        end
    end
    return result
end

end  # module
