// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a. 2026-11-05. Lesson23e.9: separate raw TMA producer/WGMMA
// consumer groups. Hopper sm_90a, FP16 A/B -> FP32 C; GPU-validated 2026-12-16.
#pragma once
#include "tma_wgmma_double_buffer.cuh"

namespace tma_wgmma_specialized_lesson {
using namespace wgmma_plain_lesson;
using tma_wgmma_gemm_lesson::Buffers;
using tma_wgmma_gemm_lesson::load_pair;
using tma_wgmma_gemm_lesson::make_map;
using tma_wgmma_gemm_lesson::wait_ready;
constexpr unsigned ProducerThreads = GroupThreads;
constexpr unsigned ConsumerThreads = GroupThreads;
constexpr unsigned BlockThreads = ProducerThreads + ConsumerThreads;

// Exactly256threads, producergroup0..127 (onlythread0 issues),
// consumergroup128..255.
__global__ void gemm(const __grid_constant__ CUtensorMap map_a,
                     const __grid_constant__ CUtensorMap map_b,
                     float *__restrict__ C, int M, int N, int K, size_t ldc) {
  assert(blockDim.x == BlockThreads && blockDim.y == 1 && blockDim.z == 1);
  __shared__ __align__(128) ATile a[Buffers];
  __shared__ __align__(128) BTile b[Buffers];
  __shared__ __align__(8) unsigned long long full[Buffers];
  __shared__ __align__(8) unsigned long long empty[Buffers];
  unsigned full_bar[Buffers], empty_bar[Buffers];
  constexpr unsigned LoadArrivals = 1;
  for (unsigned s = 0; s < Buffers; ++s) {
    full_bar[s] = static_cast<unsigned>(__cvta_generic_to_shared(&full[s]));
    empty_bar[s] = static_cast<unsigned>(__cvta_generic_to_shared(&empty[s]));
    if (threadIdx.x == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(full_bar[s]),
                   "r"(LoadArrivals)
                   : "memory");
      asm volatile(
          "mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(empty_bar[s]),
          "r"(ConsumerThreads)
          : "memory");
    }
  }
  if (threadIdx.x == 0)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads(); // All256threads publish init BEFORE role separation.

  const int row0 = int(blockIdx.y * MatrixRows);
  const int col0 = int(blockIdx.x * MatrixCols);
  if (threadIdx.x < ProducerThreads) {
    if (threadIdx.x == 0) {
      unsigned phase[Buffers];
      // empty barriers start at phase0. Waiting for parity1 immediately
      // succeeds, representing initially available buffers.
      for (unsigned s = 0; s < Buffers; ++s)
        phase[s] = 1;
      unsigned current = 0;
      for (size_t k0 = 0; k0 < size_t(K); k0 += InstructionK) {
        wait_ready(empty_bar[current], phase[current]);
        phase[current] ^= 1;
        load_pair(a[current], b[current], &map_a, &map_b, full_bar[current],
                  row0, col0, int(k0));
        current ^= 1;
      }
    }
    // Other producer threads do no work in this basic version.
    // CTAshared remains live while consumer threads are still executing.
    return;
  }

  // All128members of consumer warpgroup participate in WGMMA and empty
  // arrivals.
  const unsigned consumer_tid = threadIdx.x - ProducerThreads;
  unsigned phase[Buffers] = {};
  uint64_t desc_a[Buffers], desc_b[Buffers];
  for (unsigned s = 0; s < Buffers; ++s) {
    desc_a[s] =
        make_descriptor(&a[s][0][0][0][0], sizeof(a[s][0][0]), sizeof(a[s][0]));
    desc_b[s] =
        make_descriptor(&b[s][0][0][0][0], sizeof(b[s][0][0]), sizeof(b[s][0]));
  }
  float acc[AccumulatorCount] = {};
  unsigned current = 0;
  for (size_t k0 = 0; k0 < size_t(K); k0 += InstructionK) {
    wait_ready(full_bar[current], phase[current]);
    phase[current] ^= 1;
    mma_and_wait(desc_a[current], desc_b[current], acc);
    // Only after WGMMA completion does EACH consumer thread return its arrival.
    // The128th arrival flips EMPTY and permits producer overwrite.
    asm volatile(
        "mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(empty_bar[current])
        : "memory");
    current ^= 1;
  }

  // Local IDs within the second warpgroup, not original CTAthread IDs.
  const unsigned warp = consumer_tid / WarpThreads;
  const unsigned lane = consumer_tid % WarpThreads;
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

// Same allocations, logical dimensions, aligned input leading dimensions,
// tails/K0/launch checks and stream ownership contract as the previous lesson.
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
  if (BlockThreads > unsigned(p.maxThreadsPerBlock) ||
      BlockThreads > unsigned(p.maxThreadsDim[0]) ||
      BlockThreads > unsigned(attr.maxThreadsPerBlock) ||
      attr.sharedSizeBytes > p.sharedMemPerBlock)
    throw std::runtime_error("kernel resource limit");
  const dim3 grid(unsigned((size_t(N) + MatrixCols - 1) / MatrixCols),
                  unsigned((size_t(M) + MatrixRows - 1) / MatrixRows));
  if (grid.x > unsigned(p.maxGridSize[0]) ||
      grid.y > unsigned(p.maxGridSize[1]))
    throw std::invalid_argument("grid limit");
  const CUtensorMap map_a = make_map(A, M, K, lda);
  const CUtensorMap map_b = make_map(B, K, N, ldb);
  gemm<<<grid, BlockThreads, 0, stream>>>(map_a, map_b, C, M, N, K, ldc);
  check_one_tile(cudaGetLastError(), "warp-specialized TMA/WGMMA GEMM launch");
}
} // namespace tma_wgmma_specialized_lesson
