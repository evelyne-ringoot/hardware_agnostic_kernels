using KernelAbstractions,CUDA, LinearAlgebra, Printf, BenchmarkTools, GPUArrays
using KernelAbstractions.Extras: @unroll
backend=KernelAbstractions.get_backend(CUDA.zeros(2))
elty=Float32


using StaticArrays
using Test
using Random
const TILE_DIM = 16

@kernel unsafe_indices = true function coalesced_matmul_kernel!(
        output, @Const(input1), @Const(input2), N, R, M,
        ::Val{BANK} = Val(1),
    ) where {BANK}
    gi, gj = @index(Group, NTuple)
    i, j = @index(Local, NTuple)

    TILE_DIM = @uniform @groupsize()[1]

    # +1 to avoid bank conflicts on shared memory
    tile1 = @localmem eltype(output) (TILE_DIM + BANK, TILE_DIM)
    tile2 = @localmem eltype(output) (TILE_DIM + BANK, TILE_DIM)

    # private variable for tile output
    outval = @private eltype(output) 1
    @inbounds outval[1] = -zero(eltype(output))

    @uniform N = size(output, 1)
    # number of tiles depends on inner dimension
    @uniform NUM_TILES = div(R + TILE_DIM - 1, TILE_DIM)

    # loop over all tiles needed for this calculation
    for t in 0:(NUM_TILES - 1)
        # Can't use @index(Global), because we use a smaller ndrange
        I = (gi - 1) * TILE_DIM + i
        J = (gj - 1) * TILE_DIM + j

        # load inputs into tiles, with bounds checking for non-square matrices
        if I <= N && t * TILE_DIM + j <= R
            @inbounds tile1[i, j] = input1[I, t * TILE_DIM + j]
        else
            @inbounds tile1[i, j] = 0.0
        end
        if t * TILE_DIM + i <= R && J <= M
            @inbounds tile2[i, j] = input2[t * TILE_DIM + i, J]
        else
            @inbounds tile2[i, j] = 0.0
        end

        # wait for all tiles to be loaded
        @synchronize

        # get global values again
        I = (gi - 1) * TILE_DIM + i
        J = (gj - 1) * TILE_DIM + j

        # calculate value of spot in output, use temporary value to allow for vectorization
        out = zero(eltype(output))
        @simd for k in 1:TILE_DIM
            @inbounds out += tile1[i, k] * tile2[k, j]
        end
        outval[1] += out

        @synchronize
    end

    # get global indices again
    I = (gi - 1) * TILE_DIM + i
    J = (gj - 1) * TILE_DIM + j

    # save if inbounds
    if I <= N && J <= M
        @inbounds output[I, J] = outval[1]
    end
end

N = 2048
R = 2048
M = 2048
A = rand!(allocate(backend, Float32, N, R))
B = rand!(allocate(backend, Float32, R, M))
C = KernelAbstractions.zeros(backend, Float32, N, M)

kern = coalesced_matmul_kernel!(backend, (TILE_DIM, TILE_DIM))

kern(C, A, B, N, R, M, ndrange = size(C))
KernelAbstractions.synchronize(backend)

const NUMPARY = 8
const NUMPARX = 8
function cunaivematmulkernel!(size_i, inputa,inputb,output) 
    g = ( ((blockIdx().x) - Int32(1)) *Int32(NUMPARX)+ (threadIdx().x-Int32(1)) ) 
    h = ( ((blockIdx().y) - Int32(1)) *Int32(NUMPARY)+ (threadIdx().y -Int32(1)) ) 
    if (g<size_i && h<size_i)
        res=zero(eltype(output))
        k=0
        while k<size_i
            @inbounds res = res + inputa[g+1,k+1] * inputb[k+1,h+1]
            k+=1
        end
        @inbounds output[g+1,h+1]=res
    end
    return
end


cunaivematmul!(size_in, inputa,inputb,output)  =  @cuda threads=(NUMPARX,NUMPARY) blocks=(cld(size_in, NUMPARX),cld(size_in, NUMPARY) )  cunaivematmulkernel!(size_in, inputa,inputb,output) 
a=CUDA.randn(N,N)
b=CUDA.randn(N,N)
cout = CUDA.zeros(N,N)
CUDA.@sync cunaivematmul!(N,a,b,cout)