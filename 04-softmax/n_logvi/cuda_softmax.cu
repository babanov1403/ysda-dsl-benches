#include <torch/extension.h>

#include <cfloat>
#include <cmath>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;
constexpr int kOnlineTileWidth = kThreadsPerBlock;

void check_input(const torch::Tensor &x) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat, "x must have dtype float32");
  TORCH_CHECK(x.dim() == 2, "x must be two-dimensional");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
}

__device__ __forceinline__ float warp_max(float value) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
  }
  return value;
}

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

// Все 256 потоков участвуют: сначала редукция внутри warp, затем 8 результатов
// в shared memory. Вызовы допустимы только для полного блока из
// kThreadsPerBlock.
__device__ float block_max(float value, float *warp_values) {
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  value = warp_max(value);
  if (lane == 0)
    warp_values[warp] = value;
  __syncthreads();
  value = (warp == 0) ? (lane < kWarpsPerBlock ? warp_values[lane] : -FLT_MAX)
                      : -FLT_MAX;
  if (warp == 0)
    value = warp_max(value);
  if (threadIdx.x == 0)
    warp_values[0] = value;
  __syncthreads();
  const float result = warp_values[0];
  // Все потоки уже прочитали результат до повторного использования scratch.
  __syncthreads();
  return result;
}

__device__ float block_sum(float value, float *warp_values) {
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  value = warp_sum(value);
  if (lane == 0)
    warp_values[warp] = value;
  __syncthreads();
  value =
      (warp == 0) ? (lane < kWarpsPerBlock ? warp_values[lane] : 0.0f) : 0.0f;
  if (warp == 0)
    value = warp_sum(value);
  if (threadIdx.x == 0)
    warp_values[0] = value;
  __syncthreads();
  const float result = warp_values[0];
  // Барьер предотвращает WAR при следующей редукции или следующем online-тайле.
  __syncthreads();
  return result;
}

// Численная область этого учебного kernel -- строки из конечных FP32 значений.
// NaN и бесконечности не обязуются повторять особую семантику torch.softmax.
__global__ void softmax_wide_kernel(const float *__restrict__ input,
                                    float *__restrict__ output, int64_t cols) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t row_offset = row * cols;
  __shared__ float warp_values[kWarpsPerBlock];

  float local_max = -FLT_MAX;
  for (int64_t col = tid; col < cols; col += blockDim.x) {
    local_max = fmaxf(local_max, input[row_offset + col]);
  }
  const float row_max = block_max(local_max, warp_values);

  float local_sum = 0.0f;
  for (int64_t col = tid; col < cols; col += blockDim.x) {
    local_sum += expf(input[row_offset + col] - row_max);
  }
  const float row_sum = block_sum(local_sum, warp_values);

  for (int64_t col = tid; col < cols; col += blockDim.x) {
    output[row_offset + col] =
        expf(input[row_offset + col] - row_max) / row_sum;
  }
}

// Online-вариант идёт тайлами по строке. После каждого тайла поток 0 объединяет
// его (m_tile, l_tile) с накопленным (m, l); затем второй проход записывает
// ответ.
__global__ void softmax_online_kernel(const float *__restrict__ input,
                                      float *__restrict__ output,
                                      int64_t cols) {
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t row_offset = row * cols;
  __shared__ float warp_values[kWarpsPerBlock];
  __shared__ float running_max;
  __shared__ float running_sum;

  if (tid == 0) {
    running_max = -FLT_MAX;
    running_sum = 0.0f;
  }
  __syncthreads();

  for (int64_t tile_start = 0; tile_start < cols;
       tile_start += kOnlineTileWidth) {
    const int64_t col = tile_start + tid;
    const float value = col < cols ? input[row_offset + col] : -FLT_MAX;
    const float tile_max = block_max(value, warp_values);
    const float tile_sum =
        block_sum(col < cols ? expf(value - tile_max) : 0.0f, warp_values);
    if (tid == 0) {
      const float next_max = fmaxf(running_max, tile_max);
      running_sum = running_sum * expf(running_max - next_max) +
                    tile_sum * expf(tile_max - next_max);
      running_max = next_max;
    }
    __syncthreads();
  }

  const float row_max = running_max;
  const float row_sum = running_sum;
  for (int64_t col = tid; col < cols; col += blockDim.x) {
    output[row_offset + col] =
        expf(input[row_offset + col] - row_max) / row_sum;
  }
}

} // namespace

torch::Tensor softmax_wide(torch::Tensor x) {
  check_input(x);
  c10::cuda::CUDAGuard guard(x.device());
  auto output = torch::empty(x.sizes(), x.options());
  if (x.size(0) == 0 || x.size(1) == 0)
    return output;

  softmax_wide_kernel<<<x.size(0), kThreadsPerBlock, 0,
                        c10::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), output.data_ptr<float>(), x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor softmax_online(torch::Tensor x) {
  check_input(x);
  c10::cuda::CUDAGuard guard(x.device());
  auto output = torch::empty(x.sizes(), x.options());
  if (x.size(0) == 0 || x.size(1) == 0)
    return output;

  softmax_online_kernel<<<x.size(0), kThreadsPerBlock, 0,
                          c10::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), output.data_ptr<float>(), x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softmax_wide", &softmax_wide);
  m.def("softmax_online", &softmax_online);
}
