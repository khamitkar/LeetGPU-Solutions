# LeetGPU-Solutions

High-performance CUDA solutions for [LeetGPU](https://leetgpu.com/) problems, optimized and benchmarked on **NVIDIA B200**. Each `.cu` file includes a header comment breaking down the roofline math, memory/compute bottlenecks, key optimizations, and caveats so the performance can be evaluated from first principles.

## Solutions

| # | Problem | File | B200 Runtime | Effective BW / Notes |
|---:|---|---|---:|---|
| 1 | Vector Addition | [`1 Vector Addition.cu`](./1%20Vector%20Addition.cu) | `0.0492 ms` | ~6,100 GB/s (~76% peak) · `float4` I/O, grid-stride loop (`148×22` blocks), split tail |
| 2 | ReLU | [`2 ReLU.cu`](./2%20ReLU.cu) | `0.0416 ms` | ~4,808 GB/s (~60% peak) · `float4` I/O, 1D launch, split tail |
| 3 | Matrix Transpose | [`3 Matrix Transpose.cu`](./3%20Matrix%20Transpose.cu) | `0.0646 ms` | Near HBM3e ceiling · `32×32` padded SMEM (`[32][33]`), `32×2` blocks (high ILP) |
| 4 | Reduction | [`4 Reduction.cu`](./4%20Reduction.cu) | `0.0127 ms` | Launch-bound (~80% fixed overhead) · `STRIDE=32`, warp shuffles (`__shfl_xor_sync`), single-pass `atomicAdd` |

## Hardware & Benchmarking Context

* **Target GPU:** NVIDIA B200 (~8,000 GB/s peak HBM3e bandwidth, 148 SMs).
* **Timing methodology (LeetGPU runner):**
  * Reported time is the **median of 15 timed calls** to `solve()`.
  * **L2 cache is flushed** with fresh inputs on every timed iteration.
  * Includes kernel launch overhead, any host-side work inside `solve()`, and the final device synchronization (so `solve()` intentionally omits redundant `cudaDeviceSynchronize()` calls).
  * Excludes CUDA compilation time (compiled ahead of time on the server).
* **Variance:** Run-to-run variance on shared GPUs is a few percent; memory-bound kernels under ~0.07 ms are noticeably influenced by fixed launch, sync, and cold-burst overhead (~5–15 µs).

## Structure

Every solution implements LeetGPU's `extern "C" void solve(...)` entry point and is self-contained in a single `.cu` file with top-of-file performance analysis.
