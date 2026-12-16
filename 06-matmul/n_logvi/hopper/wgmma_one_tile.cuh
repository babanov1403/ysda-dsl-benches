// H100 study 2026-12-16: adapted from earlier tutorial; used GEMM paths
// validated on SM90a.
/***************************************************************************************************
 * Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights
 *reserved. SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

// 2026-11-05. Instruction wrapper adapted from NVIDIA CUTLASS v4.3.5.
// One-tile kernel/packing below are our instructional code, without library
// use. Hopper sm_90a, FP16 inputs / FP32 output; not
// CUDA-compiled/GPU-executed.
#pragma once
#include "wgmma_plain_descriptor.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace wgmma_plain_lesson {
constexpr unsigned MatrixCols = 64;
constexpr unsigned WarpThreads = 32;
constexpr unsigned WarpsPerGroup = 4;
constexpr unsigned GroupThreads = WarpThreads * WarpsPerGroup;
constexpr unsigned AccumulatorCount = MatrixRows * MatrixCols / GroupThreads;
using BTile =
    __half[MatrixCols / CoreSide][InstructionK / CoreSide][CoreSide][CoreSide];

// ALL 128 threads execute this with matching descriptors. It completes one
// acc += A*B and waits, allowing ordinary C++ access to acc afterwards.
// Keeping fence/issue/commit/wait inside ONE asm block gives the compiler an
// explicit operand interval: no acc access may be moved into the async window.
__device__ __forceinline__ void mma_and_wait(uint64_t desc_a, uint64_t desc_b,
                                             float (&acc)[AccumulatorCount]) {
  static_assert(AccumulatorCount == 32,
                "Wrapper is specifically m64n64k16.f32.f16.f16");
  constexpr int Accumulate = 1;
  constexpr int ScaleA = 1, ScaleB = 1;
  constexpr int TransposeA = 0; // K-major core layout of A.
  constexpr int TransposeB = 1; // N-major core layout of logical B(n,k).
  asm volatile(
      "wgmma.fence.sync.aligned;\n"
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, "
      "%30, %31}, %32, %33, p, %35, %36, %37, %38;\n }\n"
      "wgmma.commit_group.sync.aligned;\n"
      "wgmma.wait_group.sync.aligned 0;\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]),
        "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]),
        "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]),
        "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]),
        "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]),
        "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]),
        "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]),
        "+f"(acc[30]), "+f"(acc[31])
      : "l"(desc_a), "l"(desc_b), "r"(Accumulate), "n"(ScaleA), "n"(ScaleB),
        "n"(TransposeA), "n"(TransposeB)
      : "memory");
}

// Exactly one 1D CTA of 128 threads. Inputs: contiguous A[64][16] and B[16][64]
// FP16. Output: contiguous C[64][64] FP32, disjoint from inputs. No tails here.
__global__ void one_tile(const __half *__restrict__ A,
                         const __half *__restrict__ B, float *__restrict__ C) {
  assert(blockDim.x == GroupThreads && blockDim.y == 1 && blockDim.z == 1);
  __shared__ __align__(16) ATile a;
  __shared__ __align__(16) BTile b;
  const unsigned tid = threadIdx.x;
  for (unsigned i = tid; i < MatrixRows * InstructionK; i += blockDim.x) {
    const unsigned m = i / InstructionK, k = i % InstructionK;
    a[m / CoreSide][k / CoreSide][m % CoreSide][k % CoreSide] = A[i];
  }
  for (unsigned i = tid; i < InstructionK * MatrixCols; i += blockDim.x) {
    const unsigned k = i / MatrixCols, n = i % MatrixCols;
    b[n / CoreSide][k / CoreSide][k % CoreSide][n % CoreSide] = B[i];
  }
  // These are ordinary shared stores. EACH writer publishes them to async
  // proxy, then CTA synchronization joins all writers before WGMMA issue.
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  const uint64_t desc_a =
      make_descriptor(&a[0][0][0][0], sizeof(a[0][0]), sizeof(a[0]));
  const uint64_t desc_b =
      make_descriptor(&b[0][0][0][0], sizeof(b[0][0]), sizeof(b[0]));
  float acc[AccumulatorCount] = {};
  mma_and_wait(desc_a, desc_b, acc);

  // Fixed register-to-coordinate mapping for THIS instruction, not a WMMA
  // opaque fragment mapping. Source: PTX and vendor CLayout_64xN.
  constexpr unsigned LaneGroup = 4;
  constexpr unsigned RowsPerWarp = MatrixRows / WarpsPerGroup; // 16.
  constexpr unsigned RowHalves = 2;
  constexpr unsigned ColPair = 2;
  constexpr unsigned RegistersPerColumnBlock = RowHalves * ColPair; // 4.
  const unsigned warp = tid / WarpThreads;
  const unsigned lane = tid % WarpThreads;
  for (unsigned reg = 0; reg < AccumulatorCount; ++reg) {
    const unsigned row = warp * RowsPerWarp + lane / LaneGroup +
                         CoreSide * ((reg / ColPair) % RowHalves);
    const unsigned col = ColPair * (lane % LaneGroup) + reg % ColPair +
                         CoreSide * (reg / RegistersPerColumnBlock);
    C[size_t(row) * MatrixCols + col] = acc[reg];
  }
}

inline void check_one_tile(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}
// Caller supplies adequate device allocations, same device/stream, no output
// aliasing, proper lifetime/order. CPU waits only if the caller synchronizes.
inline void launch_one_tile(const __half *A, const __half *B, float *C,
                            cudaStream_t stream) {
  if (!A || !B || !C || uintptr_t(A) % alignof(__half) ||
      uintptr_t(B) % alignof(__half) || uintptr_t(C) % alignof(float))
    throw std::invalid_argument("input/output pointer/alignment");
  int device;
  cudaDeviceProp p{};
  cudaFuncAttributes attr{};
  check_one_tile(cudaGetDevice(&device), "cudaGetDevice");
  check_one_tile(cudaGetDeviceProperties(&p, device),
                 "cudaGetDeviceProperties");
  if (p.major != 9 || p.minor != 0)
    throw std::runtime_error("requires Hopper; compile sm_90a");
  check_one_tile(cudaFuncGetAttributes(&attr, one_tile),
                 "cudaFuncGetAttributes");
  if (GroupThreads > unsigned(p.maxThreadsPerBlock) ||
      GroupThreads > unsigned(p.maxThreadsDim[0]) ||
      GroupThreads > unsigned(attr.maxThreadsPerBlock) ||
      attr.sharedSizeBytes > p.sharedMemPerBlock)
    throw std::runtime_error("kernel resource limit");
  one_tile<<<1, GroupThreads, 0, stream>>>(A, B, C);
  check_one_tile(cudaGetLastError(), "WGMMA one tile launch");
}
} // namespace wgmma_plain_lesson
