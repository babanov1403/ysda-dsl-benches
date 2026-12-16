// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a. 2026-11-05. Lesson23e.7: TMA writes the exact no-swizzle
// WGMMA core layout. One A64x16/B16x64 FP16 tile -> C64x64 FP32. Hopper sm_90a.
// No CuTe/CUTLASS dependency. GEMM paths GPU-validated on H100, 2026-12-16.
#pragma once
#include "wgmma_one_tile.cuh"
#include <cuda.h>

namespace tma_wgmma_core_lesson {
using wgmma_plain_lesson::AccumulatorCount;
using wgmma_plain_lesson::ATile;
using wgmma_plain_lesson::BTile;
using wgmma_plain_lesson::check_one_tile;
using wgmma_plain_lesson::CoreSide;
using wgmma_plain_lesson::GroupThreads;
using wgmma_plain_lesson::InstructionK;
using wgmma_plain_lesson::make_descriptor;
using wgmma_plain_lesson::MatrixCols;
using wgmma_plain_lesson::MatrixRows;
using wgmma_plain_lesson::mma_and_wait;
using wgmma_plain_lesson::WarpsPerGroup;
using wgmma_plain_lesson::WarpThreads;

// Host: ordinary row-major FP16 source, one 8x8 core per TMA instruction.
// Descriptor does not encode the position of an individual core; issue does.
inline CUtensorMap make_core_map(__half *matrix, unsigned rows, unsigned cols) {
  if (!matrix || uintptr_t(matrix) % 16 || !rows || !cols || cols % CoreSide)
    throw std::invalid_argument("FP16 matrix base/row-stride alignment");
  constexpr unsigned Rank = 2;
  const cuuint64_t dims[Rank] = {cols, rows};
  const cuuint64_t strides[Rank - 1] = {cuuint64_t(cols) * sizeof(__half)};
  const cuuint32_t box[Rank] = {CoreSide, CoreSide};
  const cuuint32_t elem[Rank] = {1, 1};
  alignas(128) CUtensorMap map{};
  const CUresult status = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, Rank, matrix, dims, strides, box,
      elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message : "FP16 core tensor map failed");
  }
  return map;
}

// Exactly the same 2D TMA instruction as before; now its descriptor box is 8x8.
__device__ __forceinline__ void load_core(__half *shared_dst,
                                          const CUtensorMap *map, int col,
                                          int row, unsigned bar) {
  const unsigned dst =
      static_cast<unsigned>(__cvta_generic_to_shared(shared_dst));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::"
               "complete_tx::bytes "
               "[%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
               "l"(map), "r"(col), "r"(row), "r"(bar)
               : "memory");
}

// Fixed one-tile probe, exactly 1 CTA of 128 threads, maps have the above box.
__global__ void one_tile(const __grid_constant__ CUtensorMap map_a,
                         const __grid_constant__ CUtensorMap map_b,
                         float *__restrict__ C) {
  assert(blockDim.x == GroupThreads && blockDim.y == 1 && blockDim.z == 1);
  // WGMMA alone needed 16B. TMA destination starts need 128B.
  __shared__ __align__(128) ATile a;
  __shared__ __align__(128) BTile b;
  __shared__ __align__(8) unsigned long long ready;
  const unsigned bar = static_cast<unsigned>(__cvta_generic_to_shared(&ready));
  constexpr unsigned IssuerArrivals = 1;
  constexpr unsigned FirstPhase = 0;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar),
                 "r"(IssuerArrivals)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    constexpr unsigned Bytes = sizeof(a) + sizeof(b);
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
        "r"(Bytes)
        : "memory");
    for (unsigned mg = 0; mg < MatrixRows / CoreSide; ++mg)
      for (unsigned kg = 0; kg < InstructionK / CoreSide; ++kg)
        load_core(&a[mg][kg][0][0], &map_a, int(kg * CoreSide),
                  int(mg * CoreSide), bar);
    for (unsigned ng = 0; ng < MatrixCols / CoreSide; ++ng)
      for (unsigned kg = 0; kg < InstructionK / CoreSide; ++kg)
        load_core(&b[ng][kg][0][0], &map_b, int(ng * CoreSide),
                  int(kg * CoreSide), bar);
  }
  // All 128 consumers observe all 32 core loads before WGMMA issue.
  asm volatile("{\n .reg .pred done;\n wait_cores:\n"
               "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\n"
               "@!done bra wait_cores;\n }" ::"r"(bar),
               "r"(FirstPhase)
               : "memory");
  const uint64_t desc_a =
      make_descriptor(&a[0][0][0][0], sizeof(a[0][0]), sizeof(a[0]));
  const uint64_t desc_b =
      make_descriptor(&b[0][0][0][0], sizeof(b[0][0]), sizeof(b[0]));
  float acc[AccumulatorCount] = {};
  // TMA completion+wait supplied data readiness. No ordinary shared payload
  // stores here; do not copy the generic-store proxy fence from the last probe.
  mma_and_wait(desc_a, desc_b, acc);
  const unsigned warp = threadIdx.x / WarpThreads;
  const unsigned lane = threadIdx.x % WarpThreads;
  constexpr unsigned LaneGroup = 4;
  constexpr unsigned RowsPerWarp = MatrixRows / WarpsPerGroup;
  constexpr unsigned RowHalves = 2, ColPair = 2;
  constexpr unsigned RegistersPerColumnBlock = RowHalves * ColPair;
  for (unsigned reg = 0; reg < AccumulatorCount; ++reg) {
    const unsigned row = warp * RowsPerWarp + lane / LaneGroup +
                         CoreSide * ((reg / ColPair) % RowHalves);
    const unsigned col = ColPair * (lane % LaneGroup) + reg % ColPair +
                         CoreSide * (reg / RegistersPerColumnBlock);
    C[size_t(row) * MatrixCols + col] = acc[reg];
  }
}

// Caller owns adequately sized device FP16 A/B and FP32 C, with no C input
// alias; device/stream order and lifetimes must cover submitted work. No CPU
// wait here.
inline void launch(__half *A, __half *B, float *C, cudaStream_t stream) {
  if (!C || uintptr_t(C) % alignof(float))
    throw std::invalid_argument("C pointer/alignment");
  int device;
  cudaDeviceProp p{};
  cudaFuncAttributes attr{};
  check_one_tile(cudaGetDevice(&device), "cudaGetDevice");
  check_one_tile(cudaGetDeviceProperties(&p, device),
                 "cudaGetDeviceProperties");
  if (p.major != 9 || p.minor != 0)
    throw std::runtime_error("requires Hopper; build sm_90a");
  check_one_tile(cudaFuncGetAttributes(&attr, one_tile),
                 "cudaFuncGetAttributes");
  if (GroupThreads > unsigned(p.maxThreadsPerBlock) ||
      GroupThreads > unsigned(p.maxThreadsDim[0]) ||
      GroupThreads > unsigned(attr.maxThreadsPerBlock) ||
      attr.sharedSizeBytes > p.sharedMemPerBlock)
    throw std::runtime_error("kernel resource limit");
  const CUtensorMap map_a = make_core_map(A, MatrixRows, InstructionK);
  const CUtensorMap map_b = make_core_map(B, InstructionK, MatrixCols);
  one_tile<<<1, GroupThreads, 0, stream>>>(map_a, map_b, C);
  check_one_tile(cudaGetLastError(), "TMA/WGMMA core load launch");
}
} // namespace tma_wgmma_core_lesson
