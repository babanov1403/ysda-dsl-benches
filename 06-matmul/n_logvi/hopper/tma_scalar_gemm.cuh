// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a. 2026-11-05. Lesson 23e.3: two TMA loads + ordinary FP32
// FMA GEMM. Hopper sm_90; no CuTe/CUTLASS, WGMMA or overlapping stages.
// Used GEMM paths compiled and numerically checked on H100, 2026-12-16.
#pragma once
#include "tma_matrix_map.cuh"
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <limits>
#include <string>

namespace tma_scalar_lesson {

// A[M,K], B[K,N], C[M,N]: row-major FP32. C=AB, no output aliasing.
// Output tile dimensions are blockDim.y (rows), blockDim.x (columns).
// bk is the runtime width of one K tile. Maps and launch use matching shapes.
__global__ void gemm(const __grid_constant__ CUtensorMap map_a,
                     const __grid_constant__ CUtensorMap map_b,
                     float *__restrict__ C, int M, int N, int K, unsigned bk) {
  constexpr size_t TmaAlignment = 128;
  constexpr unsigned IssuerArrivals = 1;
  extern __shared__ __align__(128) unsigned char storage[];
  __shared__ __align__(8) unsigned long long ready;

  const unsigned bm = blockDim.y;
  const unsigned bn = blockDim.x;
  const unsigned a_bytes = bm * bk * sizeof(float);
  const unsigned b_bytes = bk * bn * sizeof(float);
  // Each TMA destination must start on a 128-byte boundary.
  const size_t b_offset =
      (size_t(a_bytes) + TmaAlignment - 1) / TmaAlignment * TmaAlignment;
  float *As = reinterpret_cast<float *>(storage);
  float *Bs = reinterpret_cast<float *>(storage + b_offset);
  const unsigned aa = static_cast<unsigned>(__cvta_generic_to_shared(As));
  const unsigned ba = static_cast<unsigned>(__cvta_generic_to_shared(Bs));
  const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&ready));
  const bool issuer = threadIdx.x == 0 && threadIdx.y == 0;
  if (issuer) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar),
                 "r"(IssuerArrivals)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  const int row0 = int(blockIdx.y * bm);
  const int col0 = int(blockIdx.x * bn);
  const size_t row = size_t(row0) + threadIdx.y;
  const size_t col = size_t(col0) + threadIdx.x;
  float sum = 0.0f;
  unsigned phase = 0;

  for (size_t k0 = 0; k0 < size_t(K); k0 += bk) {
    const int k_coord = int(k0);
    if (issuer) {
      // Expected PAYLOAD bytes; the alignment gap before Bs is excluded.
      asm volatile(
          "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
          "r"(a_bytes + b_bytes)
          : "memory");
      // A box: columns [k0,k0+bk), rows [row0,row0+bm).
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::"
                   "complete_tx::bytes "
                   "[%0], [%1, {%2, %3}], [%4];" ::"r"(aa),
                   "l"(&map_a), "r"(k_coord), "r"(row0), "r"(bar)
                   : "memory");
      // B box: columns [col0,col0+bn), rows [k0,k0+bk).
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::"
                   "complete_tx::bytes "
                   "[%0], [%1, {%2, %3}], [%4];" ::"r"(ba),
                   "l"(&map_b), "r"(col0), "r"(k_coord), "r"(bar)
                   : "memory");
    }
    // Every reader observes completion of BOTH transfers in this phase.
    asm volatile("{\n .reg .pred done;\n wait_pair:\n"
                 "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_pair;\n }" ::"r"(bar),
                 "r"(phase)
                 : "memory");
    phase ^= 1;

    if (row < size_t(M) && col < size_t(N)) {
      for (unsigned k = 0; k < bk; ++k)
        sum = fmaf(As[size_t(threadIdx.y) * bk + k],
                   Bs[size_t(k) * bn + threadIdx.x], sum);
    }
    // Mandatory for this SINGLE-buffer schedule: no overwrite while a
    // slower warp is still consuming the current As/Bs or waiting on phase.
    __syncthreads();
  }
  if (row < size_t(M) && col < size_t(N))
    C[row * size_t(N) + col] = sum;
}

inline void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

// Caller owns sufficiently large device allocations, stream ordering/lifetimes,
// and guarantees C does not overlap A/B. Wrapper submits work without CPU wait.
inline void launch(float *A, float *B, float *C, int M, int N, int K,
                   unsigned bm, unsigned bn, unsigned bk, cudaStream_t stream) {
  if (M < 0 || N < 0 || K < 0)
    throw std::invalid_argument("negative matrix extent");
  if (!M || !N)
    return;
  if (!C || reinterpret_cast<uintptr_t>(C) % alignof(float))
    throw std::invalid_argument("C pointer/alignment");
  const size_t limit = std::numeric_limits<size_t>::max();
  if (size_t(M) > limit / size_t(N) / sizeof(float))
    throw std::overflow_error("C bytes");
  if (!K) {
    check(cudaMemsetAsync(C, 0, size_t(M) * N * sizeof(float), stream),
          "clear C");
    return;
  }
  if (size_t(M) > limit / size_t(K) / sizeof(float) ||
      size_t(K) > limit / size_t(N) / sizeof(float))
    throw std::overflow_error("input bytes");
  // Previous helper validates dims/row strides/box dimensions and alignments.
  // It enforces K%4==0 for A and N%4==0 for B in this contiguous FP32 version.
  auto map_a = tma_lesson::make_matrix_map(A, unsigned(M), unsigned(K), bm, bk);
  auto map_b = tma_lesson::make_matrix_map(B, unsigned(K), unsigned(N), bk, bn);
  constexpr size_t Align = 128;
  const size_t a_bytes = size_t(bm) * bk * sizeof(float);
  const size_t b_offset = (a_bytes + Align - 1) / Align * Align;
  const size_t shared_bytes = b_offset + size_t(bk) * bn * sizeof(float);
  int device;
  cudaDeviceProp p{};
  cudaFuncAttributes a{};
  check(cudaGetDevice(&device), "cudaGetDevice");
  check(cudaGetDeviceProperties(&p, device), "cudaGetDeviceProperties");
  check(cudaFuncGetAttributes(&a, gemm), "cudaFuncGetAttributes");
  if (p.major != 9 || p.minor != 0)
    throw std::runtime_error("build sm_90 and run on Hopper CC9.0");
  if (bm > unsigned(p.maxThreadsDim[1]) || bn > unsigned(p.maxThreadsDim[0]) ||
      bm * bn > unsigned(p.maxThreadsPerBlock) ||
      bm * bn > unsigned(a.maxThreadsPerBlock))
    throw std::invalid_argument("block exceeds device/kernel limits");
  if (shared_bytes + a.sharedSizeBytes > size_t(p.sharedMemPerBlockOptin))
    throw std::invalid_argument("shared memory limit");
  dim3 grid(unsigned((size_t(N) + bn - 1) / bn),
            unsigned((size_t(M) + bm - 1) / bm));
  if (grid.x > unsigned(p.maxGridSize[0]) ||
      grid.y > unsigned(p.maxGridSize[1]))
    throw std::invalid_argument("grid limit");
  check(cudaFuncSetAttribute(gemm, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(shared_bytes)),
        "cudaFuncSetAttribute");
  gemm<<<grid, dim3(bn, bm), shared_bytes, stream>>>(map_a, map_b, C, M, N, K,
                                                     bk);
  check(cudaGetLastError(), "TMA scalar GEMM launch");
}
} // namespace tma_scalar_lesson
