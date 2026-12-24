// Matched FP32 SIMT GEMM baselines for the controlled CUDA/CuTe/Gluon study.
//
// Contract deliberately kept narrow:
//   C[M,N] = A[M,K] @ B[K,N], all contiguous row-major float32;
//   M, N and K are runtime int32 values; output is supplied by the caller;
//   grid.x tiles N and grid.y tiles M; no TF32 or --use_fast_math.
//
// The three stages differ only in the explicitly named data-reuse strategy.
// This file intentionally does not auto-vectorise loads, use cp.async, pad or
// swizzle shared memory.  Those are separate experimental stages.

#include <torch/extension.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <climits>
#include <string>

namespace {

constexpr int kDirectBM = 16;
constexpr int kDirectBN = 16;
constexpr int kDirectTX = 16;
constexpr int kDirectTY = 16;

constexpr int kSharedBM = 16;
constexpr int kSharedBN = 16;
constexpr int kSharedBK = 16;
constexpr int kSharedTX = 16;
constexpr int kSharedTY = 16;

constexpr int kRegisterBM = 64;
constexpr int kRegisterBN = 64;
constexpr int kRegisterBK = 32;
constexpr int kRegisterTX = 32;
constexpr int kRegisterTY = 4;
constexpr int kRegisterTM = 16;
constexpr int kRegisterTN = 2;

static_assert(kRegisterTY * kRegisterTM == kRegisterBM);
static_assert(kRegisterTX * kRegisterTN == kRegisterBN);

void check_matrix(const torch::Tensor &tensor, const char *name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == at::kFloat, name,
              " must have dtype float32");
  TORCH_CHECK(tensor.dim() == 2, name, " must be two-dimensional");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous row-major");
}

void check_inputs(const torch::Tensor &a, const torch::Tensor &b,
                  const torch::Tensor &out) {
  check_matrix(a, "a");
  check_matrix(b, "b");
  check_matrix(out, "out");
  TORCH_CHECK(a.device() == b.device() && a.device() == out.device(),
              "a, b and out must be on the same CUDA device");
  TORCH_CHECK(a.size(1) == b.size(0), "expected a[M,K] and b[K,N]");
  TORCH_CHECK(out.size(0) == a.size(0) && out.size(1) == b.size(1),
              "out must have shape [M,N]");
  TORCH_CHECK(a.size(0) <= INT_MAX && a.size(1) <= INT_MAX &&
                  b.size(1) <= INT_MAX,
              "M, N and K must fit in signed int32");
  // The controlled CuTe/Gluon baselines form flat offsets in Int32 too.  Keep
  // this CUDA path identical rather than accidentally paying for 64-bit index
  // arithmetic on only one backend.
  TORCH_CHECK(a.numel() <= INT_MAX && b.numel() <= INT_MAX &&
                  out.numel() <= INT_MAX,
              "all contiguous matrix storage sizes must fit in signed int32");
}

template <int BM, int BN, int TX, int TY>
__global__ void direct_kernel(const float *__restrict__ a,
                              const float *__restrict__ b,
                              float *__restrict__ c, int m, int n, int k) {
  const int local_col = threadIdx.x;
  const int local_row = threadIdx.y;
  const int row = static_cast<int>(blockIdx.y) * BM + local_row;
  const int col = static_cast<int>(blockIdx.x) * BN + local_col;

  // No CTA communication here: this is the one-output-per-thread baseline.
  if (row >= m || col >= n)
    return;

  float acc = 0.0f;
  for (int kk = 0; kk < k; ++kk)
    acc = fmaf(a[row * k + kk], b[kk * n + col], acc);
  c[row * n + col] = acc;
}

template <int BM, int BN, int BK, int TX, int TY>
__global__ void shared_kernel(const float *__restrict__ a,
                              const float *__restrict__ b,
                              float *__restrict__ c, int m, int n, int k) {
  static_assert(BM * BK == TX * TY);
  static_assert(BK * BN == TX * TY);
  __shared__ float a_tile[BM][BK];
  __shared__ float b_tile[BK][BN];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * TX + tx;
  const int row0 = static_cast<int>(blockIdx.y) * BM;
  const int col0 = static_cast<int>(blockIdx.x) * BN;
  const int row = row0 + ty;
  const int col = col0 + tx;
  float acc = 0.0f;

  for (int k0 = 0; k0 < k; k0 += BK) {
    // This is written as a cooperative flat copy even though this 16x16 case
    // happens to give one element of A and B to each thread.
    constexpr int kThreads = TX * TY;
    constexpr int kACopies = (BM * BK + kThreads - 1) / kThreads;
    constexpr int kBCopies = (BK * BN + kThreads - 1) / kThreads;
#pragma unroll
    for (int q = 0; q < kACopies; ++q) {
      const int p = tid + q * kThreads;
      if (p < BM * BK) {
        const int ar = p / BK;
        const int ak = p - ar * BK;
        const int global_row = row0 + ar;
        const int global_k = k0 + ak;
        a_tile[ar][ak] = (global_row < m && global_k < k)
                             ? a[global_row * k + global_k]
                             : 0.0f;
      }
    }
#pragma unroll
    for (int q = 0; q < kBCopies; ++q) {
      const int p = tid + q * kThreads;
      if (p < BK * BN) {
        const int bk = p / BN;
        const int bc = p - bk * BN;
        const int global_k = k0 + bk;
        const int global_col = col0 + bc;
        b_tile[bk][bc] = (global_k < k && global_col < n)
                             ? b[global_k * n + global_col]
                             : 0.0f;
      }
    }

    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk)
      acc = fmaf(a_tile[ty][kk], b_tile[kk][tx], acc);
    // Protect the current tile until every reader has finished before reuse.
    __syncthreads();
  }

  if (row < m && col < n)
    c[row * n + col] = acc;
}

template <int BM, int BN, int BK, int TX, int TY, int TM, int TN>
__global__ void register_kernel(const float *__restrict__ a,
                                const float *__restrict__ b,
                                float *__restrict__ c, int m, int n, int k) {
  static_assert(TY * TM == BM);
  static_assert(TX * TN == BN);
  constexpr int kThreads = TX * TY;
  constexpr int kACopies = (BM * BK + kThreads - 1) / kThreads;
  constexpr int kBCopies = (BK * BN + kThreads - 1) / kThreads;

  __shared__ float a_tile[BM][BK];
  __shared__ float b_tile[BK][BN];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * TX + tx;
  const int row0 = static_cast<int>(blockIdx.y) * BM;
  const int col0 = static_cast<int>(blockIdx.x) * BN;
  float acc[TM][TN] = {};

  for (int k0 = 0; k0 < k; k0 += BK) {
    // All threads use the identical flat p = tid + q*threads assignment.
#pragma unroll
    for (int q = 0; q < kACopies; ++q) {
      const int p = tid + q * kThreads;
      if (p < BM * BK) {
        const int ar = p / BK;
        const int ak = p - ar * BK;
        const int global_row = row0 + ar;
        const int global_k = k0 + ak;
        a_tile[ar][ak] = (global_row < m && global_k < k)
                             ? a[global_row * k + global_k]
                             : 0.0f;
      }
    }
#pragma unroll
    for (int q = 0; q < kBCopies; ++q) {
      const int p = tid + q * kThreads;
      if (p < BK * BN) {
        const int bk = p / BN;
        const int bc = p - bk * BN;
        const int global_k = k0 + bk;
        const int global_col = col0 + bc;
        b_tile[bk][bc] = (global_k < k && global_col < n)
                             ? b[global_k * n + global_col]
                             : 0.0f;
      }
    }

    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a_reg[TM];
      float b_reg[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i)
        a_reg[i] = a_tile[ty + i * TY][kk];
#pragma unroll
      for (int j = 0; j < TN; ++j)
        b_reg[j] = b_tile[kk][tx + j * TX];
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j)
          acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = row0 + ty + i * TY;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = col0 + tx + j * TX;
      if (row < m && col < n)
        c[row * n + col] = acc[i][j];
    }
  }
}

__device__ __forceinline__ void cp_async_4(float *dst, const float *src,
                                           bool valid) {
  const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  const int bytes = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
               :
               : "r"(smem), "l"(src), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void cp_async_16(float *dst, const float *src,
                                         bool valid) {
  const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :
               : "r"(smem), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template <int BM, int BN, int BK, int TX, int TY>
__device__ __forceinline__ void
issue_async4(const float *a, const float *b, int m, int n, int k, int row0,
             int col0, int k0, float *a_tile, float *b_tile) {
  constexpr int kThreads = TX * TY;
  constexpr int kACopies = (BM * BK + kThreads - 1) / kThreads;
  constexpr int kBCopies = (BK * BN + kThreads - 1) / kThreads;
  const int tid = threadIdx.y * TX + threadIdx.x;

#pragma unroll
  for (int q = 0; q < kACopies; ++q) {
    const int p = tid + q * kThreads;
    if (p < BM * BK) {
      const int ar = p / BK;
      const int ak = p - ar * BK;
      const int global_row = row0 + ar;
      const int global_k = k0 + ak;
      const bool valid = global_row < m && global_k < k;
      cp_async_4(a_tile + p, valid ? a + global_row * k + global_k : a, valid);
    }
  }
#pragma unroll
  for (int q = 0; q < kBCopies; ++q) {
    const int p = tid + q * kThreads;
    if (p < BK * BN) {
      const int bk = p / BN;
      const int bc = p - bk * BN;
      const int global_k = k0 + bk;
      const int global_col = col0 + bc;
      const bool valid = global_k < k && global_col < n;
      cp_async_4(b_tile + p, valid ? b + global_k * n + global_col : b, valid);
    }
  }
  cp_async_commit();
}

template <int BM, int BN, int BK, int TX, int TY>
__device__ __forceinline__ void
issue_async16(const float *a, const float *b, int m, int n, int k, int row0,
              int col0, int k0, float *a_tile, float *b_tile) {
  static_assert(BK % 4 == 0);
  static_assert((BM * BK) % 4 == 0);
  static_assert((BK * BN) % 4 == 0);
  constexpr int kThreads = TX * TY;
  constexpr int kAPacks = (BM * BK / 4 + kThreads - 1) / kThreads;
  constexpr int kBPacks = (BK * BN / 4 + kThreads - 1) / kThreads;
  const int tid = threadIdx.y * TX + threadIdx.x;

  // A 16 B global address stays aligned for all rows only if K is a multiple
  // of four FP32 values.  Otherwise the same four scalars use cp.async 4 B.
#pragma unroll
  for (int q = 0; q < kAPacks; ++q) {
    const int pack = tid + q * kThreads;
    if (pack < BM * BK / 4) {
      const int p = pack * 4;
      const int ar = p / BK;
      const int ak = p - ar * BK;
      const int global_row = row0 + ar;
      const int global_k = k0 + ak;
      if ((k & 3) == 0) {
        const bool valid = global_row < m && global_k + 3 < k;
        cp_async_16(a_tile + p,
                    valid ? a + global_row * k + global_k : a, valid);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const bool valid = global_row < m && global_k + i < k;
          cp_async_4(a_tile + p + i,
                     valid ? a + global_row * k + global_k + i : a, valid);
        }
      }
    }
  }

  // The equivalent condition for B is N % 4 == 0 because B is row-major.
#pragma unroll
  for (int q = 0; q < kBPacks; ++q) {
    const int pack = tid + q * kThreads;
    if (pack < BK * BN / 4) {
      const int p = pack * 4;
      const int bk = p / BN;
      const int bc = p - bk * BN;
      const int global_k = k0 + bk;
      const int global_col = col0 + bc;
      if ((n & 3) == 0) {
        const bool valid = global_k < k && global_col + 3 < n;
        cp_async_16(b_tile + p,
                    valid ? b + global_k * n + global_col : b, valid);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const bool valid = global_k < k && global_col + i < n;
          cp_async_4(b_tile + p + i,
                     valid ? b + global_k * n + global_col + i : b, valid);
        }
      }
    }
  }
  cp_async_commit();
}

template <int BM, int BN, int BK, int TX, int TY, int TM, int TN>
__device__ __forceinline__ void compute_register_tile(const float *a_tile,
                                                      const float *b_tile,
                                                      float (&acc)[TM][TN]) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
#pragma unroll
  for (int kk = 0; kk < BK; ++kk) {
    float a_reg[TM];
    float b_reg[TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
      a_reg[i] = a_tile[(ty + i * TY) * BK + kk];
#pragma unroll
    for (int j = 0; j < TN; ++j)
      b_reg[j] = b_tile[kk * BN + tx + j * TX];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
      for (int j = 0; j < TN; ++j)
        acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
    }
  }
}

template <int BM, int BN, int BK, int TX, int TY, int TM, int TN, bool Vector16>
__global__ void register_async_wait_kernel(const float *__restrict__ a,
                                           const float *__restrict__ b,
                                           float *__restrict__ c, int m, int n,
                                           int k) {
  __shared__ __align__(16) float a_tile[BM][BK];
  __shared__ __align__(16) float b_tile[BK][BN];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row0 = static_cast<int>(blockIdx.y) * BM;
  const int col0 = static_cast<int>(blockIdx.x) * BN;
  float acc[TM][TN] = {};

  for (int k0 = 0; k0 < k; k0 += BK) {
    if constexpr (Vector16)
      issue_async16<BM, BN, BK, TX, TY>(a, b, m, n, k, row0, col0, k0,
                                        &a_tile[0][0], &b_tile[0][0]);
    else
      issue_async4<BM, BN, BK, TX, TY>(a, b, m, n, k, row0, col0, k0,
                                       &a_tile[0][0], &b_tile[0][0]);
    cp_async_wait_all();
    __syncthreads();
    compute_register_tile<BM, BN, BK, TX, TY, TM, TN>(&a_tile[0][0],
                                                      &b_tile[0][0], acc);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = row0 + ty + i * TY;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = col0 + tx + j * TX;
      if (row < m && col < n)
        c[row * n + col] = acc[i][j];
    }
  }
}

template <int BM, int BN, int BK, int TX, int TY, int TM, int TN, bool Vector16>
__global__ void register_async_pipeline_kernel(const float *__restrict__ a,
                                               const float *__restrict__ b,
                                               float *__restrict__ c, int m,
                                               int n, int k) {
  __shared__ __align__(16) float a_tiles[2][BM][BK];
  __shared__ __align__(16) float b_tiles[2][BK][BN];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row0 = static_cast<int>(blockIdx.y) * BM;
  const int col0 = static_cast<int>(blockIdx.x) * BN;
  const int tiles = (k + BK - 1) / BK;
  float acc[TM][TN] = {};

  if (tiles != 0) {
    if constexpr (Vector16)
      issue_async16<BM, BN, BK, TX, TY>(a, b, m, n, k, row0, col0, 0,
                                        &a_tiles[0][0][0], &b_tiles[0][0][0]);
    else
      issue_async4<BM, BN, BK, TX, TY>(a, b, m, n, k, row0, col0, 0,
                                       &a_tiles[0][0][0], &b_tiles[0][0][0]);
  }

  for (int tile = 0; tile < tiles; ++tile) {
    const int current = tile & 1;
    cp_async_wait_all();
    __syncthreads();

    // The following group writes the other buffer.  It progresses while the
    // current buffer is consumed below.  The closing CTA barrier makes an
    // eventual reuse of current safe on the next iteration.
    if (tile + 1 < tiles) {
      const int next = current ^ 1;
      const int next_k0 = (tile + 1) * BK;
      if constexpr (Vector16)
        issue_async16<BM, BN, BK, TX, TY>(a, b, m, n, k, row0, col0, next_k0,
                                          &a_tiles[next][0][0],
                                          &b_tiles[next][0][0]);
      else
        issue_async4<BM, BN, BK, TX, TY>(a, b, m, n, k, row0, col0, next_k0,
                                         &a_tiles[next][0][0],
                                         &b_tiles[next][0][0]);
    }

    compute_register_tile<BM, BN, BK, TX, TY, TM, TN>(
        &a_tiles[current][0][0], &b_tiles[current][0][0], acc);
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = row0 + ty + i * TY;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int col = col0 + tx + j * TX;
      if (row < m && col < n)
        c[row * n + col] = acc[i][j];
    }
  }
}

} // namespace

// Mutates a caller-preallocated out tensor.  Keeping allocation outside this
// function is essential: timed calls measure the kernel, not PyTorch caching.
void launch(torch::Tensor a, torch::Tensor b, torch::Tensor out,
            const std::string &stage) {
  check_inputs(a, b, out);
  c10::cuda::CUDAGuard guard(a.device());

  const int m = static_cast<int>(a.size(0));
  const int k = static_cast<int>(a.size(1));
  const int n = static_cast<int>(b.size(1));
  if (m == 0 || n == 0)
    return;

  const float *a_ptr = a.data_ptr<float>();
  const float *b_ptr = b.data_ptr<float>();
  float *out_ptr = out.data_ptr<float>();
  const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device());

  if (stage == "direct") {
    const dim3 block(kDirectTX, kDirectTY);
    const dim3 grid((n + kDirectBN - 1) / kDirectBN,
                    (m + kDirectBM - 1) / kDirectBM);
    direct_kernel<kDirectBM, kDirectBN, kDirectTX, kDirectTY>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else if (stage == "shared") {
    const dim3 block(kSharedTX, kSharedTY);
    const dim3 grid((n + kSharedBN - 1) / kSharedBN,
                    (m + kSharedBM - 1) / kSharedBM);
    shared_kernel<kSharedBM, kSharedBN, kSharedBK, kSharedTX, kSharedTY>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else if (stage == "register") {
    const dim3 block(kRegisterTX, kRegisterTY);
    const dim3 grid((n + kRegisterBN - 1) / kRegisterBN,
                    (m + kRegisterBM - 1) / kRegisterBM);
    register_kernel<kRegisterBM, kRegisterBN, kRegisterBK, kRegisterTX,
                    kRegisterTY, kRegisterTM, kRegisterTN>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else if (stage == "async4_wait") {
    const dim3 block(kRegisterTX, kRegisterTY);
    const dim3 grid((n + kRegisterBN - 1) / kRegisterBN,
                    (m + kRegisterBM - 1) / kRegisterBM);
    register_async_wait_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                               kRegisterTX, kRegisterTY, kRegisterTM,
                               kRegisterTN, false>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else if (stage == "async4_pipeline") {
    const dim3 block(kRegisterTX, kRegisterTY);
    const dim3 grid((n + kRegisterBN - 1) / kRegisterBN,
                    (m + kRegisterBM - 1) / kRegisterBM);
    register_async_pipeline_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                                   kRegisterTX, kRegisterTY, kRegisterTM,
                                   kRegisterTN, false>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else if (stage == "async16_wait") {
    const dim3 block(kRegisterTX, kRegisterTY);
    const dim3 grid((n + kRegisterBN - 1) / kRegisterBN,
                    (m + kRegisterBM - 1) / kRegisterBM);
    register_async_wait_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                               kRegisterTX, kRegisterTY, kRegisterTM,
                               kRegisterTN, true>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else if (stage == "async16_pipeline") {
    const dim3 block(kRegisterTX, kRegisterTY);
    const dim3 grid((n + kRegisterBN - 1) / kRegisterBN,
                    (m + kRegisterBM - 1) / kRegisterBM);
    register_async_pipeline_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                                   kRegisterTX, kRegisterTY, kRegisterTM,
                                   kRegisterTN, true>
        <<<grid, block, 0, stream>>>(a_ptr, b_ptr, out_ptr, m, n, k);
  } else {
    TORCH_CHECK(false,
                "stage must be one of: direct, shared, register, async4_wait, "
                "async4_pipeline, async16_wait, async16_pipeline");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Device-code resource facts are part of the measurement record.  These are
// queried for the exact template instantiation launched above, not inferred
// from source-level arrays or virtual PTX register declarations.
pybind11::dict resources(const std::string &stage) {
  cudaFuncAttributes attributes{};
  int bm = 0, bn = 0, bk = 0, tx = 0, ty = 0, tm = 0, tn = 0;
  int async_copy_bytes = 0;
  int shared_buffers = 0;
  int tail_fallback_copy_bytes = 0;
  if (stage == "direct") {
    bm = kDirectBM;
    bn = kDirectBN;
    bk = 1;
    tx = kDirectTX;
    ty = kDirectTY;
    tm = 1;
    tn = 1;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        direct_kernel<kDirectBM, kDirectBN, kDirectTX, kDirectTY>));
  } else if (stage == "shared") {
    bm = kSharedBM;
    bn = kSharedBN;
    bk = kSharedBK;
    tx = kSharedTX;
    ty = kSharedTY;
    tm = 1;
    tn = 1;
    shared_buffers = 1;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        shared_kernel<kSharedBM, kSharedBN, kSharedBK, kSharedTX, kSharedTY>));
  } else if (stage == "register") {
    bm = kRegisterBM;
    bn = kRegisterBN;
    bk = kRegisterBK;
    tx = kRegisterTX;
    ty = kRegisterTY;
    tm = kRegisterTM;
    tn = kRegisterTN;
    shared_buffers = 1;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        register_kernel<kRegisterBM, kRegisterBN, kRegisterBK, kRegisterTX,
                        kRegisterTY, kRegisterTM, kRegisterTN>));
  } else if (stage == "async4_wait") {
    bm = kRegisterBM;
    bn = kRegisterBN;
    bk = kRegisterBK;
    tx = kRegisterTX;
    ty = kRegisterTY;
    tm = kRegisterTM;
    tn = kRegisterTN;
    async_copy_bytes = 4;
    shared_buffers = 1;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        register_async_wait_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                                   kRegisterTX, kRegisterTY, kRegisterTM,
                                   kRegisterTN, false>));
  } else if (stage == "async4_pipeline") {
    bm = kRegisterBM;
    bn = kRegisterBN;
    bk = kRegisterBK;
    tx = kRegisterTX;
    ty = kRegisterTY;
    tm = kRegisterTM;
    tn = kRegisterTN;
    async_copy_bytes = 4;
    shared_buffers = 2;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        register_async_pipeline_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                                       kRegisterTX, kRegisterTY, kRegisterTM,
                                       kRegisterTN, false>));
  } else if (stage == "async16_wait") {
    bm = kRegisterBM;
    bn = kRegisterBN;
    bk = kRegisterBK;
    tx = kRegisterTX;
    ty = kRegisterTY;
    tm = kRegisterTM;
    tn = kRegisterTN;
    async_copy_bytes = 16;
    shared_buffers = 1;
    tail_fallback_copy_bytes = 4;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        register_async_wait_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                                   kRegisterTX, kRegisterTY, kRegisterTM,
                                   kRegisterTN, true>));
  } else if (stage == "async16_pipeline") {
    bm = kRegisterBM;
    bn = kRegisterBN;
    bk = kRegisterBK;
    tx = kRegisterTX;
    ty = kRegisterTY;
    tm = kRegisterTM;
    tn = kRegisterTN;
    async_copy_bytes = 16;
    shared_buffers = 2;
    tail_fallback_copy_bytes = 4;
    C10_CUDA_CHECK(cudaFuncGetAttributes(
        &attributes,
        register_async_pipeline_kernel<kRegisterBM, kRegisterBN, kRegisterBK,
                                       kRegisterTX, kRegisterTY, kRegisterTM,
                                       kRegisterTN, true>));
  } else {
    TORCH_CHECK(false,
                "stage must be one of: direct, shared, register, async4_wait, "
                "async4_pipeline, async16_wait, async16_pipeline");
  }

  pybind11::dict result;
  result["num_regs"] = attributes.numRegs;
  result["shared_bytes"] = attributes.sharedSizeBytes;
  result["local_bytes"] = attributes.localSizeBytes;
  result["max_threads_per_block"] = attributes.maxThreadsPerBlock;
  result["bm"] = bm;
  result["bn"] = bn;
  result["bk"] = bk;
  result["tx"] = tx;
  result["ty"] = ty;
  result["tm"] = tm;
  result["tn"] = tn;
  result["input_dtype"] = "float32";
  result["accumulator_dtype"] = "float32";
  result["output_dtype"] = "float32";
  result["async_copy_bytes"] = async_copy_bytes;
  result["shared_buffers"] = shared_buffers;
  result["tail_fallback_copy_bytes"] = tail_fallback_copy_bytes;
  return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"), pybind11::arg("stage"));
  m.def("resources", &resources, pybind11::arg("stage"));
}
