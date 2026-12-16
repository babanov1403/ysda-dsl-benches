// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a. 2026-11-05. Lesson23e.5: a raw, no-swizzle Hopper WGMMA
// shared descriptor. No CuTe/CUTLASS dependency. This is not a full GEMM or
// publication protocol. WGMMA use requires Hopper sm_90a. Used descriptor
// paths compiled and GPU-validated through cuda_gemm.cu, 2026-12-16.
#pragma once
#include <cassert>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace wgmma_plain_lesson {

// Only no-swizzle encoding, base_offset=0; remaining/reserved fields stay zero.
// The caller must choose a WGMMA-compatible physical shared layout and offsets.
// Valid bit fields do NOT prove layout compatibility or data readiness.
__device__ __forceinline__ uint64_t make_descriptor(const void *shared_start,
                                                    unsigned leading_bytes,
                                                    unsigned stride_bytes) {
  constexpr unsigned AddressShift = 4; // Address/offset unit: 16 bytes.
  constexpr unsigned FieldBits = 14;
  constexpr unsigned LeadingPosition = 16;
  constexpr unsigned StridePosition = 32;
  constexpr unsigned ByteRange = 1u << (FieldBits + AddressShift);
  constexpr unsigned AddressAlignment = 1u << AddressShift;
  const unsigned address =
      static_cast<unsigned>(__cvta_generic_to_shared(shared_start));
  // Debug assertions express preconditions; they disappear with NDEBUG.
  assert(address % AddressAlignment == 0 && address < ByteRange);
  assert(leading_bytes % AddressAlignment == 0 && leading_bytes < ByteRange);
  assert(stride_bytes % AddressAlignment == 0 && stride_bytes < ByteRange);
  return (uint64_t(address) >> AddressShift) |
         ((uint64_t(leading_bytes) >> AddressShift) << LeadingPosition) |
         ((uint64_t(stride_bytes) >> AddressShift) << StridePosition);
}

// Concrete A operand for a later wgmma.m64n64k16 FP16/FP32 instruction.
// The logical tile is A[64][16]. Physical storage groups it into 8x8 FP16
// cores. Constants below describe this chosen ISA shape/layout, not arbitrary
// tuning.
constexpr unsigned MatrixRows = 64;
constexpr unsigned InstructionK = 16;
constexpr unsigned CoreSide = 8;
using ATile =
    __half[MatrixRows / CoreSide][InstructionK / CoreSide][CoreSide][CoreSide];

// Example within a kernel, after declaring alignas(16) shared ATile a:
// logical A[m][k] lives at a[m/8][k/8][m%8][k%8].
// LBO = sizeof(a[0][0]) = one core = 128 bytes (advance k by 8).
// SBO = sizeof(a[0]) = two cores = 256 bytes (advance m by 8).
// auto desc_a = make_descriptor(&a[0][0][0][0], sizeof(a[0][0]), sizeof(a[0]));
// Shared data publication, all-128-thread WGMMA issue, commit/wait and output
// mapping belong to later pieces. Constructing a descriptor performs no load.

} // namespace wgmma_plain_lesson
