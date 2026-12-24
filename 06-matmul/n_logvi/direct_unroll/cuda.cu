// Matched direct-GEMM unroll control.  The template constant U is the only
// intended algorithmic difference between entries: 16x16 CTA, one C/thread,
// row-major FP32 A/B/C and scalar global loads are otherwise identical.
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <climits>

namespace {
constexpr int kTileM = 16;
constexpr int kTileN = 16;
constexpr int kThreadsX = 16;
constexpr int kThreadsY = 16;

void check(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& c) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && c.is_cuda(), "A, B and C must be CUDA tensors");
  TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat &&
                  c.scalar_type() == at::kFloat,
              "A, B and C must have dtype float32");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && c.dim() == 2 && a.is_contiguous() &&
                  b.is_contiguous() && c.is_contiguous(),
              "A, B and C must be contiguous rank-2 tensors");
  TORCH_CHECK(a.device() == b.device() && a.device() == c.device(), "device mismatch");
  TORCH_CHECK(a.size(1) == b.size(0) && c.size(0) == a.size(0) && c.size(1) == b.size(1),
              "expected A[M,K], B[K,N], preallocated C[M,N]");
  TORCH_CHECK(a.numel() <= INT_MAX && b.numel() <= INT_MAX && c.numel() <= INT_MAX,
              "flat offsets must fit int32");
  TORCH_CHECK(c.data_ptr() != a.data_ptr() && c.data_ptr() != b.data_ptr(), "C aliases an input");
}

template <int U>
__global__ void direct_unroll(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ c, int m, int n, int k) {
  const int row = static_cast<int>(blockIdx.y) * kTileM + threadIdx.y;
  const int col = static_cast<int>(blockIdx.x) * kTileN + threadIdx.x;
  if (row >= m || col >= n) return;
  float acc = 0.0f;
  int kk = 0;
  // ``U`` is a template argument and this inner loop is explicitly unrolled.
  // The scalar remainder retains correctness for every runtime K.
  for (; kk + U <= k; kk += U) {
#pragma unroll
    for (int q = 0; q < U; ++q) {
      acc = fmaf(a[row * k + kk + q], b[(kk + q) * n + col], acc);
    }
  }
  for (; kk < k; ++kk) {
    acc = fmaf(a[row * k + kk], b[kk * n + col], acc);
  }
  c[row * n + col] = acc;
}

template <int U>
void launch_u(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& c) {
  const int m = static_cast<int>(a.size(0));
  const int k = static_cast<int>(a.size(1));
  const int n = static_cast<int>(b.size(1));
  if (!m || !n) return;
  const auto stream = c10::cuda::getCurrentCUDAStream(a.get_device());
  direct_unroll<U><<<dim3((n + kTileN - 1) / kTileN, (m + kTileM - 1) / kTileM),
                     dim3(kThreadsX, kThreadsY), 0, stream>>>(
      a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), m, n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int U>
void attributes(cudaFuncAttributes* attr) {
  C10_CUDA_CHECK(cudaFuncGetAttributes(attr, direct_unroll<U>));
}
}  // namespace

void launch(torch::Tensor a, torch::Tensor b, torch::Tensor c, int unroll) {
  check(a, b, c);
  c10::cuda::CUDAGuard guard(a.device());
  if (unroll == 1) return launch_u<1>(a, b, c);
  if (unroll == 4) return launch_u<4>(a, b, c);
  if (unroll == 16) return launch_u<16>(a, b, c);
  TORCH_CHECK(false, "unroll must be one of 1, 4, 16");
}

pybind11::dict resources(int unroll) {
  cudaFuncAttributes attr{};
  if (unroll == 1) attributes<1>(&attr);
  else if (unroll == 4) attributes<4>(&attr);
  else if (unroll == 16) attributes<16>(&attr);
  else TORCH_CHECK(false, "unroll must be one of 1, 4, 16");
  pybind11::dict r;
  r["requested_unroll"] = unroll;
  r["num_regs"] = attr.numRegs;
  r["shared_bytes"] = attr.sharedSizeBytes;
  r["local_bytes"] = attr.localSizeBytes;
  r["max_threads_per_block"] = attr.maxThreadsPerBlock;
  r["block"] = pybind11::make_tuple(kThreadsX, kThreadsY, 1);
  r["tile"] = pybind11::make_tuple(kTileM, kTileN);
  return r;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch);
  m.def("resources", &resources);
}
