// Match controlled/cuda.cu's tile, copies, cache policy and C ownership.
// U controls inner-K grouping. The separate KnownThreads variant supplies
// the valid linear-thread bound guaranteed by the fixed 32x4 launch.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <torch/extension.h>
namespace {
constexpr int BM = 64, BN = 64, BK = 32, TX = 32, TY = 4, TM = 16, TN = 2;
void check(const torch::Tensor &a, const torch::Tensor &b,
           const torch::Tensor &c) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda(),
              "CUDA tensors required");
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat &&
                  c.scalar_type() == at::kFloat,
              "FP32 required");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2 &&
                  a.is_contiguous() && b.is_contiguous() && c.is_contiguous(),
              "contiguous rank-2 required");
  TORCH_CHECK(a.device() == b.device() && a.device() == c.device() &&
                  a.size(1) == b.size(0) && c.size(0) == a.size(0) &&
                  c.size(1) == b.size(1),
              "expected A[M,K], B[K,N], preallocated C[M,N]");
  TORCH_CHECK(a.numel() <= INT_MAX && b.numel() <= INT_MAX &&
                  c.numel() <= INT_MAX,
              "Int32 offsets required");
  TORCH_CHECK(!c.is_alias_of(a) && !c.is_alias_of(b),
              "C must not overlap A or B");
}
template <int U, bool KnownThreads>
__global__ void kernel(const float *__restrict__ a, const float *__restrict__ b,
                       float *__restrict__ c, int m, int n, int k) {
  static_assert(TY * TM == BM);
  static_assert(TX * TN == BN);
  static_assert(BK % U == 0, "U must divide BK");
  constexpr int kThreads = TX * TY;
  constexpr int kACopies = (BM * BK + kThreads - 1) / kThreads;
  constexpr int kBCopies = (BK * BN + kThreads - 1) / kThreads;

  __shared__ float a_tile[BM][BK];
  __shared__ float b_tile[BK][BN];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * TX + tx;
  // launch_u always uses dim3(TX, TY), so 0 <= tid < TX*TY.
  if constexpr (KnownThreads)
    __builtin_assume(tid < kThreads);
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
    // The U-group wrapper is the sole intentional difference from
    // controlled/cuda.cu's register_kernel inner-K loop.
#pragma unroll 1
    for (int kk0 = 0; kk0 < BK; kk0 += U) {
#pragma unroll
      for (int q = 0; q < U; ++q) {
        const int kk = kk0 + q;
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
template <int U, bool KnownThreads>
void launch_u(const torch::Tensor &a, const torch::Tensor &b,
              const torch::Tensor &c) {
  int m = a.size(0), k = a.size(1), n = b.size(1);
  if (!m || !n)
    return;
  auto s = c10::cuda::getCurrentCUDAStream(a.get_device());
  kernel<U, KnownThreads>
      <<<dim3((n + BN - 1) / BN, (m + BM - 1) / BM), dim3(TX, TY), 0, s>>>(
          a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, n,
          k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int U, bool KnownThreads> void attr(cudaFuncAttributes *x) {
  C10_CUDA_CHECK(cudaFuncGetAttributes(x, kernel<U, KnownThreads>));
}
} // namespace
void launch(torch::Tensor a, torch::Tensor b, torch::Tensor c, int u,
            bool known_threads) {
  check(a, b, c);
  c10::cuda::CUDAGuard g(a.device());
  if (u == 1)
    known_threads ? launch_u<1, true>(a, b, c) : launch_u<1, false>(a, b, c);
  else if (u == 4)
    known_threads ? launch_u<4, true>(a, b, c) : launch_u<4, false>(a, b, c);
  else if (u == 8)
    known_threads ? launch_u<8, true>(a, b, c) : launch_u<8, false>(a, b, c);
  else if (u == 32)
    known_threads ? launch_u<32, true>(a, b, c) : launch_u<32, false>(a, b, c);
  else
    TORCH_CHECK(false, "U must be 1,4,8,32");
}
pybind11::dict resources(int u, bool known_threads) {
  cudaFuncAttributes x{};
  if (u == 1)
    known_threads ? attr<1, true>(&x) : attr<1, false>(&x);
  else if (u == 4)
    known_threads ? attr<4, true>(&x) : attr<4, false>(&x);
  else if (u == 8)
    known_threads ? attr<8, true>(&x) : attr<8, false>(&x);
  else if (u == 32)
    known_threads ? attr<32, true>(&x) : attr<32, false>(&x);
  else
    TORCH_CHECK(false, "U must be 1,4,8,32");
  pybind11::dict r;
  r["requested_unroll"] = u;
  r["known_threads"] = known_threads;
  r["proven_fact"] =
      known_threads ? "tid < 128 from fixed dim3(32,4,1) launch" : "none";
  r["num_regs"] = x.numRegs;
  r["shared_bytes"] = x.sharedSizeBytes;
  r["local_bytes"] = x.localSizeBytes;
  r["block"] = pybind11::make_tuple(TX, TY, 1);
  r["tile"] = pybind11::make_tuple(BM, BN, BK);
  return r;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch);
  m.def("resources", &resources);
}
