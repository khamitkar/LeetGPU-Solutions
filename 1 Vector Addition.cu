// LeetGPU #1: Vector Addition (FP32) | N = 25,000,000 (L2 flushed each run)
// B200 Runtime: 0.0492 ms (~6,100 GB/s effective, ~76% of ~8,000 GB/s peak)

// Why this is practically optimal:
// - Strictly HBM-bandwidth bound: 300 MB moved (A+B read, C write) at 0.083 FLOP/B.
// Ideal floor: 0.3 GB / 8 TB/s = 0.0375 ms. Realistic floor (~85-92% DRAM
// efficiency + ~3-5 us launch/sync overhead): ~0.044-0.049 ms.
// - Vectorized I/O: 128-bit float4 loads/stores + __restrict__ saturate HBM
// transactions while cutting instruction and addressing overhead 4x.
// - Tuned grid-stride loop: 148*22 blocks x 256 threads keeps B200's 148 SMs
// saturated with minimal block-scheduling overhead.
// - Branch-free hot path: N % 4 tail is split out (skipped when N = 25M),
// and solve() omits redundant syncs (handled by the benchmark harness).

// Caveat: Assumes 16-byte aligned device pointers (guaranteed by cudaMalloc). 

#include <cuda_runtime.h>

__global__ void vecadd4_kernel(const float4 *__restrict__ A4,
                               const float4 *__restrict__ B4,
                               float4 *__restrict__ C4,
                               int N4)
{
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N4; i += stride)
    {
        float4 a = A4[i];
        float4 b = B4[i];
        C4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void tail_kernel(const float *__restrict__ A,
                            const float *__restrict__ B,
                            float *__restrict__ C,
                            int start, int N)
{
    int i = start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}

extern "C" void solve(const float *A, const float *B, float *C, int N)
{
    int N4 = N >> 2;
    int tail = N & 3;

    if (N4)
    {
        const float4 *A4 = reinterpret_cast<const float4 *>(A);
        const float4 *B4 = reinterpret_cast<const float4 *>(B);
        float4 *C4 = reinterpret_cast<float4 *>(C);

        vecadd4_kernel<<<min(148 * 22, N4), 256>>>(A4, B4, C4, N4);
    }

    if (tail)
    {
        int start = N & ~3;
        tail_kernel<<<1, 32>>>(A, B, C, start, N);
    }
}