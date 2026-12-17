// LeetGPU #3: Matrix Transpose (FP32) | Row-major, L2 flushed each run
// B200 Runtime: 0.0646 ms (within ~1.4% of 0.0637 ms platform best; near HBM3e ceiling)

// Why this is practically optimal:
// - Strictly HBM-bandwidth bound (0 FLOP/B): Reads input once, writes output once.
//   At 64.6 us on B200 (~8 TB/s peak), ~10-15 us (~15-25%) is fixed kernel launch,
//   sync, and cold-L2 overhead; the rest sits near the ~75-85% sustained DRAM limit
//   for non-contiguous out-of-place transpose, leaving minimal headroom.
// - Fully coalesced global I/O: Staging 32x32 tiles in shared memory turns strided
//   transposed writes into contiguous 128-byte (32-float) warp transactions on both
//   global loads and global stores.
// - Bank-conflict-free SMEM: tile[32][33] (+1 column pad) shifts consecutive rows
//   by 1 bank so transposed column reads hit all 32 banks in a single cycle.
// - High ILP, cheap sync: 32x2 blocks (64 threads / 2 warps, ~4.1 KB SMEM) give
//   each thread 16 rows of work to hide HBM latency while keeping __syncthreads()
//   overhead tiny and block residency high.
// - Lean launch path: __restrict__ aids compiler optimization; solve() skips a
//   redundant cudaDeviceSynchronize() (handled by the benchmark harness).

// Caveat: Scalar 32-bit I/O already saturates 128B cache lines per warp; 
// float4/TMA would only shave a few us.

#include <cuda_runtime.h>

#define TILE_DIM 32
#define BLOCK_ROWS 2

__global__ void matrix_transpose_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    int rows, int cols)
{
    // +1 column padding avoids 32-way shared memory bank conflicts on transposed reads
    __shared__ float tile[TILE_DIM][TILE_DIM + 1];

    // Coalesced read from global memory into shared memory
    int in_x = blockIdx.x * TILE_DIM + threadIdx.x;
    int in_y = blockIdx.y * TILE_DIM + threadIdx.y;

#pragma unroll
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS)
    {
        int y = in_y + i;
        if (y < rows && in_x < cols)
        {
            tile[threadIdx.y + i][threadIdx.x] = input[y * cols + in_x];
        }
    }

    __syncthreads();

    // Coalesced write from shared memory to transposed global memory coordinates
    int out_x = blockIdx.y * TILE_DIM + threadIdx.x;
    int out_y = blockIdx.x * TILE_DIM + threadIdx.y;

#pragma unroll
    for (int i = 0; i < TILE_DIM; i += BLOCK_ROWS)
    {
        int y = out_y + i;
        if (y < cols && out_x < rows)
        {
            output[y * rows + out_x] = tile[threadIdx.x][threadIdx.y + i];
        }
    }
}

extern "C" void solve(const float *input, float *output, int rows, int cols)
{
    dim3 threads(TILE_DIM, BLOCK_ROWS);
    dim3 grid((cols + TILE_DIM - 1) / TILE_DIM,
              (rows + TILE_DIM - 1) / TILE_DIM);

    matrix_transpose_kernel<<<grid, threads>>>(input, output, rows, cols);
}