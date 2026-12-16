// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a. 2026-11-05. Lesson23e.8: full-grid, full-K raw TMA +
// WGMMA GEMM. FP16 A/B, FP32 C; GPU-validated on H100, 2026-12-16.
#pragma once
#include "tma_wgmma_core_load.cuh"
#include <limits>

namespace tma_wgmma_gemm_lesson {
using namespace wgmma_plain_lesson;
using tma_wgmma_core_lesson::load_core;
constexpr unsigned Buffers = 2; // Algorithmic double buffering.

// Same core-copy loops as23e.7, now offset by the CTA and the current K tile.
__device__ __forceinline__ void
load_pair(ATile &a, BTile &b, const CUtensorMap *map_a,
          const CUtensorMap *map_b, unsigned bar, int row0, int col0, int k0) {
  constexpr unsigned PayloadBytes = sizeof(ATile) + sizeof(BTile);
  asm volatile(
      "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
      "r"(PayloadBytes)
      : "memory");
  for (unsigned mg = 0; mg < MatrixRows / CoreSide; ++mg)
    for (unsigned kg = 0; kg < InstructionK / CoreSide; ++kg)
      load_core(&a[mg][kg][0][0], map_a, k0 + int(kg * CoreSide),
                row0 + int(mg * CoreSide), bar);
  for (unsigned ng = 0; ng < MatrixCols / CoreSide; ++ng)
    for (unsigned kg = 0; kg < InstructionK / CoreSide; ++kg)
      load_core(&b[ng][kg][0][0], map_b, col0 + int(ng * CoreSide),
                k0 + int(kg * CoreSide), bar);
}

__device__ __forceinline__ void wait_ready(unsigned bar, unsigned phase) {
  asm volatile("{\n .reg .pred done;\n wait_tile:\n"
               "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\n"
               "@!done bra wait_tile;\n }" ::"r"(bar),
               "r"(phase)
               : "memory");
}

// Exactly128threads/CTA, one64x64 output tile perCTA, instruction Kstep16.
// Maps have logical A[M,K]/B[K,N] bounds and padded source row strides.
__global__ void gemm(const __grid_constant__ CUtensorMap map_a,
                     const __grid_constant__ CUtensorMap map_b,
                     float *__restrict__ C, int M, int N, int K, size_t ldc) {
  assert(blockDim.x == GroupThreads && blockDim.y == 1 && blockDim.z == 1);
  __shared__ __align__(128) ATile a[Buffers];
  __shared__ __align__(128) BTile b[Buffers];
  __shared__ __align__(8) unsigned long long ready[Buffers];
  unsigned bar[Buffers], phase[Buffers] = {};
  uint64_t desc_a[Buffers], desc_b[Buffers];
  constexpr unsigned IssuerArrivals = 1;
  for (unsigned s = 0; s < Buffers; ++s) {
    bar[s] = static_cast<unsigned>(__cvta_generic_to_shared(&ready[s]));
    desc_a[s] =
        make_descriptor(&a[s][0][0][0][0], sizeof(a[s][0][0]), sizeof(a[s][0]));
    desc_b[s] =
        make_descriptor(&b[s][0][0][0][0], sizeof(b[s][0][0]), sizeof(b[s][0]));
    if (threadIdx.x == 0)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar[s]),
                   "r"(IssuerArrivals)
                   : "memory");
  }
  if (threadIdx.x == 0)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();

  const int row0 = int(blockIdx.y * MatrixRows);
  const int col0 = int(blockIdx.x * MatrixCols);
  float acc[AccumulatorCount] = {};
  unsigned current = 0;
  // Host handles K==0 separately, so tile0 always exists here.
  if (threadIdx.x == 0)
    load_pair(a[current], b[current], &map_a, &map_b, bar[current], row0, col0,
              0);

  for (size_t k0 = 0; k0 < size_t(K); k0 += InstructionK) {
    wait_ready(bar[current], phase[current]);
    phase[current] ^= 1;
    // Every thread has finished the previous WGMMA/wait and phase wait.
    // Therefore the other shared buffer may now be overwritten safely.
    __syncthreads();
    const unsigned next = current ^ 1;
    const size_t next_k = k0 + InstructionK;
    if (threadIdx.x == 0 && next_k < size_t(K))
      load_pair(a[next], b[next], &map_a, &map_b, bar[next], row0, col0,
                int(next_k));
    // ALL128threads issue the collective operation. TMA(next) may overlap
    // WGMMA(current). Helper includes fence+issue+commit+wait in one asm.
    mma_and_wait(desc_a[current], desc_b[current], acc);
    current = next;
    // The next iteration's CTAbarrier protects reuse; no end barrier here.
  }

  // Same ISA register mapping, now translated by the CTA output origin.
  const unsigned warp = threadIdx.x / WarpThreads;
  const unsigned lane = threadIdx.x % WarpThreads;
  constexpr unsigned LaneGroup = 4;
  constexpr unsigned RowsPerWarp = MatrixRows / WarpsPerGroup;
  constexpr unsigned RowHalves = 2, ColPair = 2;
  constexpr unsigned RegistersPerColumnBlock = RowHalves * ColPair;
  for (unsigned reg = 0; reg < AccumulatorCount; ++reg) {
    const size_t row = size_t(row0) + warp * RowsPerWarp + lane / LaneGroup +
                       CoreSide * ((reg / ColPair) % RowHalves);
    const size_t col = size_t(col0) + ColPair * (lane % LaneGroup) +
                       reg % ColPair +
                       CoreSide * (reg / RegistersPerColumnBlock);
    if (row < size_t(M) && col < size_t(N))
      C[row * ldc + col] = acc[reg];
  }
}

// Logical sizes differ from physical leading dimensions: no manual global
// zero-padding is required for OOB elements, but row pitches must be aligned.
inline CUtensorMap make_map(__half *matrix, int rows, int cols, size_t ld) {
  constexpr size_t Alignment = 16;
  constexpr size_t MaxStrideBytes = size_t(1) << 40;
  if (!matrix || uintptr_t(matrix) % Alignment || rows <= 0 || cols <= 0 ||
      ld < size_t(cols) || ld % CoreSide ||
      ld >= MaxStrideBytes / sizeof(__half))
    throw std::invalid_argument(
        "FP16 tensor base/dimensions/leading dimension");
  constexpr unsigned Rank = 2;
  const cuuint64_t dims[Rank] = {cuuint64_t(cols), cuuint64_t(rows)};
  const cuuint64_t strides[Rank - 1] = {cuuint64_t(ld) * sizeof(__half)};
  const cuuint32_t box[Rank] = {CoreSide, CoreSide}, elem[Rank] = {1, 1};
  alignas(128) CUtensorMap map{};
  const CUresult status = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Rank, matrix, dims, strides, box,
      elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "tensor map encoding failed");
  }
  return map;
}

// C=AB, no betaC. Allocations: A>=M*lda half, B>=K*ldb half, C>=M*ldc float.
// Caller: same current device, disjoint C/input allocations, valid stream order
// and lifetimes. lda/ldb/ldc are element counts, not bytes. This call doesn't
// wait.
inline void launch(__half *A, __half *B, float *C, int M, int N, int K,
                   size_t lda, size_t ldb, size_t ldc, cudaStream_t stream) {
  if (M < 0 || N < 0 || K < 0)
    throw std::invalid_argument("negative matrix extent");
  if (!M || !N)
    return;
  if (!C || uintptr_t(C) % alignof(float) || ldc < size_t(N))
    throw std::invalid_argument("C pointer/leading dimension");
  auto check_extent = [](size_t rows, size_t ld, size_t elem) {
    if (!ld || rows > std::numeric_limits<size_t>::max() / ld / elem)
      throw std::overflow_error("matrix allocation byte count");
  };
  check_extent(size_t(M), ldc, sizeof(float));
  if (!K) {
    check_one_tile(cudaMemset2DAsync(C, ldc * sizeof(float), 0,
                                     size_t(N) * sizeof(float), size_t(M),
                                     stream),
                   "clear C");
    return;
  }
  check_extent(size_t(M), lda, sizeof(__half));
  check_extent(size_t(K), ldb, sizeof(__half));
  int device;
  cudaDeviceProp p{};
  cudaFuncAttributes attr{};
  check_one_tile(cudaGetDevice(&device), "cudaGetDevice");
  check_one_tile(cudaGetDeviceProperties(&p, device),
                 "cudaGetDeviceProperties");
  if (p.major != 9 || p.minor != 0)
    throw std::runtime_error("requires Hopper; build sm_90a");
  check_one_tile(cudaFuncGetAttributes(&attr, gemm), "cudaFuncGetAttributes");
  if (GroupThreads > unsigned(p.maxThreadsPerBlock) ||
      GroupThreads > unsigned(p.maxThreadsDim[0]) ||
      GroupThreads > unsigned(attr.maxThreadsPerBlock) ||
      attr.sharedSizeBytes > p.sharedMemPerBlock)
    throw std::runtime_error("kernel resource limit");
  const dim3 grid(unsigned((size_t(N) + MatrixCols - 1) / MatrixCols),
                  unsigned((size_t(M) + MatrixRows - 1) / MatrixRows));
  if (grid.x > unsigned(p.maxGridSize[0]) ||
      grid.y > unsigned(p.maxGridSize[1]))
    throw std::invalid_argument("grid limit");
  const CUtensorMap map_a = make_map(A, M, K, lda);
  const CUtensorMap map_b = make_map(B, K, N, ldb);
  gemm<<<grid, GroupThreads, 0, stream>>>(map_a, map_b, C, M, N, K, ldc);
  check_one_tile(cudaGetLastError(), "TMA/WGMMA double buffer GEMM launch");
}
} // namespace tma_wgmma_gemm_lesson
