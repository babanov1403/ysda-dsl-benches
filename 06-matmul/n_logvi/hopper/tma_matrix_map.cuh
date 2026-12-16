// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a. 2026-11-04. Lesson 23e.1: host-side 2D TMA descriptor,
// without CuTe/CUTLASS. API reviewed 2026-11-05 against CUDA Driver/Programming
// Guide; the GEMM paths were subsequently compiled and GPU-validated on 2026-12-16.
#pragma once
#include <cstdint>
#include <cuda.h>
#include <stdexcept>

namespace tma_lesson {

// d_A: existing cudaMalloc allocation containing row-major FP32 A[M][K].
// A remains alive while any submitted TMA operation can read it.
// Tile shape is chosen by the caller and must match the later shared buffer.
inline CUtensorMap make_matrix_map(float *d_A, unsigned M, unsigned K,
                                   unsigned tile_rows, unsigned tile_cols) {
  if (!d_A || reinterpret_cast<uintptr_t>(d_A) % 16 != 0)
    throw std::invalid_argument("TMA global base requires 16-byte alignment");
  if (M == 0 || K == 0 || K % 4 != 0)
    throw std::invalid_argument(
        "positive M/K and FP32 row stride divisible by 16 bytes required");
  if (tile_rows == 0 || tile_rows > 256 || tile_cols == 0 || tile_cols > 256 ||
      tile_cols % 4 != 0)
    throw std::invalid_argument(
        "tile extents 1..256; contiguous FP32 extent multiple of 4");

  constexpr unsigned Rank = 2; // Matrix, hence two coordinates.
  // TMA lists the fastest-changing (contiguous) dimension first: columns, rows.
  const cuuint64_t global_dim[Rank] = {K, M};
  // Only Rank-1 strides: contiguous dimension stride follows from the dtype.
  // This array uses BYTES; multiply in 64 bits before overflow could occur.
  const cuuint64_t global_stride[Rank - 1] = {cuuint64_t(K) * sizeof(float)};
  const cuuint32_t box_dim[Rank] = {tile_cols, tile_rows};
  const cuuint32_t element_stride[Rank] = {1, 1}; // No subsampling/dilation.

  alignas(128) CUtensorMap map{}; // Opaque descriptor, constructed by CUDA API.
  const CUresult status = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, Rank, d_A, global_dim,
      global_stride, box_dim, element_stride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,   // Ordinary global layout; no special
                                       // interleaving.
      CU_TENSOR_MAP_SWIZZLE_NONE,      // No shared bank swizzle; ordinary tile
                                       // indexing.
      CU_TENSOR_MAP_L2_PROMOTION_NONE, // No explicit widening of L2 fetch
                                       // granularity.
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE); // Global->shared out-of-bounds
                                          // elements become ZERO.
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(message ? message
                                     : "cuTensorMapEncodeTiled failed");
  }
  return map;
}
} // namespace tma_lesson
