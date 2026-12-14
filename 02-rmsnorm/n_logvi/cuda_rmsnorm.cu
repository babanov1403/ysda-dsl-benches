#include <__clang_cuda_builtin_vars.h>
#include <__clang_cuda_math.h>
#include <__clang_cuda_runtime_wrapper.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

static constexpr unsigned int WARP_SIZE = 32;
static constexpr float EPS = 1e-6f;

__device__ __forceinline__ float shfl_sum(float value) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(0xffffffff, value, offset);
  }

  return value;
}

// One block per row: sum of squares over the row, then scale it in a second
// pass.
__global__ void rmsnorm(const float *__restrict__ x,
                        const float *__restrict__ w, float *__restrict__ out,
                        unsigned int n) {
  extern __shared__ float sum_per_warp[]; // block_size / warp_size

  x += blockIdx.x * n;
  out += blockIdx.x * n;

  float sum_of_squares = 0;
  for (unsigned int col = threadIdx.x; col < n; col += blockDim.x) {
    sum_of_squares += x[col] * x[col];
  }

  float warp_sum =
      shfl_sum(sum_of_squares); // correct value only in the first lane of wapr

  unsigned int warp = threadIdx.x / WARP_SIZE;
  unsigned int lane = threadIdx.x % WARP_SIZE;

  if (lane == 0) {
    sum_per_warp[warp] = warp_sum;
  }
  __syncthreads();

  float total_sum = 0;
  unsigned int num_warps = blockDim.x / WARP_SIZE;
  for (unsigned int warp_i = 0; warp_i < num_warps; ++warp_i) {
    total_sum += sum_per_warp[warp_i];
  }

  const float inv_rms = rsqrtf(total_sum / n + EPS);

  for (unsigned int col = threadIdx.x; col < n; col += blockDim.x) {
    out[col] += x[col] * inv_rms * w[col];
  }
}

torch::Tensor cuda_rmsnorm(torch::Tensor x, torch::Tensor w,
                           const unsigned int block_size = 256) {
  c10::cuda::CUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream();

  auto out = torch::empty_like(x);
  const auto rows = x.size(0);
  const auto n = x.size(1);

  const unsigned int shmem_bytes = block_size / WARP_SIZE * sizeof(float);
  rmsnorm<<<rows, block_size, shmem_bytes, stream>>>(
      x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), n);

  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rmsnorm", &cuda_rmsnorm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("block_size") = 256);
}
