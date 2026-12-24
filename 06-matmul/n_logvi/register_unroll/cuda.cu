// Only U changes: this is controlled/cuda.cu's 64x64x32 register kernel
// mapping, cooperative scalar copies, cache choice, and C ownership.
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
template <int U>
__global__ void kernel(const float *__restrict__ a, const float *__restrict__ b,
                       float *__restrict__ c, int m, int n, int k) {
  __shared__ float at[BM][BK];
  __shared__ float bt[BK][BN];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * TX + tx,
            row0 = (int)blockIdx.y * BM, col0 = (int)blockIdx.x * BN;
  float acc[TM][TN] = {};
  for (int k0 = 0; k0 < k; k0 += BK) {
#pragma unroll
    for (int q = 0; q < (BM * BK) / (TX * TY); ++q) {
      int p = tid + q * TX * TY, ar = p / BK, ak = p - ar * BK, gr = row0 + ar,
          gk = k0 + ak;
      at[ar][ak] = (gr < m && gk < k) ? a[gr * k + gk] : 0.f;
    }
#pragma unroll
    for (int q = 0; q < (BK * BN) / (TX * TY); ++q) {
      int p = tid + q * TX * TY, br = p / BN, bc = p - br * BN, gk = k0 + br,
          gc = col0 + bc;
      bt[br][bc] = (gk < k && gc < n) ? b[gk * n + gc] : 0.f;
    }
    __syncthreads();
    // Deliberately inhibit outer-loop unrolling; U is the only requested
    // factor.
#pragma unroll 1
    for (int kk0 = 0; kk0 < BK; kk0 += U) {
#pragma unroll
      for (int q = 0; q < U; ++q) {
        float ar[TM], br[TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
          ar[i] = at[ty + i * TY][kk0 + q];
#pragma unroll
        for (int j = 0; j < TN; ++j)
          br[j] = bt[kk0 + q][tx + j * TX];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
          for (int j = 0; j < TN; ++j)
            acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    int row = row0 + ty + i * TY;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      int col = col0 + tx + j * TX;
      if (row < m && col < n)
        c[row * n + col] = acc[i][j];
    }
  }
}
template <int U>
void launch_u(const torch::Tensor &a, const torch::Tensor &b,
              const torch::Tensor &c) {
  int m = a.size(0), k = a.size(1), n = b.size(1);
  if (!m || !n)
    return;
  auto s = c10::cuda::getCurrentCUDAStream(a.get_device());
  kernel<U><<<dim3((n + BN - 1) / BN, (m + BM - 1) / BM), dim3(TX, TY), 0, s>>>(
      a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <int U> void attr(cudaFuncAttributes *x) {
  C10_CUDA_CHECK(cudaFuncGetAttributes(x, kernel<U>));
}
} // namespace
void launch(torch::Tensor a, torch::Tensor b, torch::Tensor c, int u) {
  check(a, b, c);
  c10::cuda::CUDAGuard g(a.device());
  if (u == 1)
    launch_u<1>(a, b, c);
  else if (u == 4)
    launch_u<4>(a, b, c);
  else if (u == 8)
    launch_u<8>(a, b, c);
  else if (u == 32)
    launch_u<32>(a, b, c);
  else
    TORCH_CHECK(false, "U must be 1,4,8,32");
}
pybind11::dict resources(int u) {
  cudaFuncAttributes x{};
  if (u == 1)
    attr<1>(&x);
  else if (u == 4)
    attr<4>(&x);
  else if (u == 8)
    attr<8>(&x);
  else if (u == 32)
    attr<32>(&x);
  else
    TORCH_CHECK(false, "U must be 1,4,8,32");
  pybind11::dict r;
  r["requested_unroll"] = u;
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
