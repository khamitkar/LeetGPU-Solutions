// LeetGPU #4: Reduction (FP32) | N = 4,194,304 (16.78 MB), L2 flushed each run
// B200 Runtime: 0.0127 ms (platform best; within ~10-20% of ~9-11 us physical floor)

// Why this is practically optimal:
// - Launch-overhead dominated on B200: Reading 16.78 MB at ~8 TB/s peak takes ~2.1 us
//   of pure DRAM time; the remaining ~10 us (~80%) is fixed kernel launch, sync, and
//   cold-L2 overhead, leaving minimal room for compute or memory micro-optimizations.
// - Coalesced loads + thread coarsening: STRIDE=32 gives each thread 32 coalesced loads
//   (8,192 floats/block), hiding HBM latency and capping the grid at 512 blocks.
// - Register-first reduction: Warp shuffles (__shfl_xor_sync) collapse 256 -> 8 values
//   with zero SMEM traffic, needing only 32 floats of SMEM and one __syncthreads().
// - Single-pass grid reduction: 512 final atomicAdds avoid a second kernel launch
//   (which would cost another ~5-8 us of launch overhead).

// Caveat: Scalar loads, per-iteration bounds checks, and 512 atomics leave ~1-2 us
// (~10-20%) on the table vs. float4 vectorization and fewer blocks, but fixed launch
// tax dominates at this input size on B200.

#include <cuda_runtime.h>

#define STRIDE 32

__device__ __forceinline__ float warpReduce(float a)
{
    unsigned int m = __activemask();
    a += __shfl_xor_sync(m, a, 16);
    a += __shfl_xor_sync(m, a, 8);
    a += __shfl_xor_sync(m, a, 4);
    a += __shfl_xor_sync(m, a, 2);
    a += __shfl_xor_sync(m, a, 1);
    return a;
}

__global__ void blockReduce(const float *input, float *output, int N)
{

    int idx = threadIdx.x + STRIDE * blockDim.x * blockIdx.x;
    int tidx = threadIdx.x;
    int warpIdx = tidx >> 5;

    float sum = 0.0f;
    for (int i = 0; i < STRIDE; ++i)
    {
        if (i * blockDim.x + idx < N)
            sum += input[i * blockDim.x + idx];
    }
    sum = warpReduce(sum); // summed up at warp level

    __shared__ float data[32];
    if ((tidx & 31) == 0)
    {
        data[warpIdx] = sum;
    }
    __syncthreads();
    int warpNum = (blockDim.x + 31) >> 5; // 8 in this case
    if (tidx < 32)
    {
        sum = tidx < warpNum ? data[tidx] : 0.0f;
        sum = warpReduce(sum); // summed up at block level
    }
    if (tidx == 0)
        atomicAdd(output, sum); // summed up at grid level
}

extern "C" void solve(const float *input, float *output, int N)
{
    int blockSize = 256;
    int gridSize = (N + blockSize * STRIDE - 1) / (blockSize * STRIDE);

    blockReduce<<<gridSize, blockSize>>>(input, output, N);
}
