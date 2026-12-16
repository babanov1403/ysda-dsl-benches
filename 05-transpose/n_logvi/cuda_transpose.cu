#include <torch/extension.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

constexpr int kTileSide = 32;
constexpr int kBlockRows = 8;
constexpr int kNaiveBlockSide = 16;

void check_input(const torch::Tensor &x) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat, "x must have dtype float32");
  TORCH_CHECK(x.dim() == 2, "x must be two-dimensional");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
}

__global__ void transpose_naive_kernel(const float *__restrict__ input,
                                       float *__restrict__ output, int64_t rows,
                                       int64_t cols) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int64_t col =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows && col < cols) {
    output[col * rows + row] = input[row * cols + col];
  }
}

template <int TileSide>
__global__ void transpose_shared_conflicting_kernel(const float *__restrict__ input,
                                                    float *__restrict__ output,
                                                    int64_t rows, int64_t cols) {
  // Deliberately plain 32x32 row-major shared tile.  The transpose read has a
  // stride of 32 floats, so a warp maps all lanes to one 4-byte bank.
  __shared__ float tile[TileSide][TileSide];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t input_col = static_cast<int64_t>(blockIdx.x) * TileSide + tx;
  for (int local_row = ty; local_row < TileSide; local_row += blockDim.y) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * TileSide + local_row;
    if (row < rows && input_col < cols)
      tile[local_row][tx] = input[row * cols + input_col];
  }
  __syncthreads();
  for (int local_col = ty; local_col < TileSide; local_col += blockDim.y) {
    const int64_t output_row = static_cast<int64_t>(blockIdx.x) * TileSide + local_col;
    const int64_t output_col = static_cast<int64_t>(blockIdx.y) * TileSide + tx;
    if (output_row < cols && output_col < rows)
      output[output_row * rows + output_col] = tile[tx][local_col];
  }
}

template <int TileSide>
__global__ void transpose_padding_kernel(const float *__restrict__ input,
                                        float *__restrict__ output,
                                        int64_t rows, int64_t cols) {
  // Дополнительный столбец меняет шаг строк shared memory и убирает bank
  // conflict.
  __shared__ float tile[TileSide][TileSide + 1];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t input_col = static_cast<int64_t>(blockIdx.x) * TileSide + tx;

  // Блок 32x8 покрывает 32x32 тайл: поток обрабатывает четыре локальные строки.
  for (int local_row = ty; local_row < TileSide; local_row += blockDim.y) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * TileSide + local_row;
    if (row < rows && input_col < cols) {
      tile[local_row][tx] = input[row * cols + input_col];
    }
  }
  __syncthreads();

  for (int local_col = ty; local_col < TileSide; local_col += blockDim.y) {
    const int64_t output_row =
        static_cast<int64_t>(blockIdx.x) * TileSide + local_col;
    const int64_t output_col = static_cast<int64_t>(blockIdx.y) * TileSide + tx;
    if (output_row < cols && output_col < rows) {
      output[output_row * rows + output_col] = tile[tx][local_col];
    }
  }
}

template <int TileSide>
__global__ void transpose_swizzled_kernel(const float *__restrict__ input,
                                          float *__restrict__ output,
                                          int64_t rows, int64_t cols) {
  // XOR-раскладка с периодом warpSize: физический столбец зависит от строки.
  // При чтении транспонированного тайла каждый поток обращается к своему банку.
  __shared__ float tile[TileSide][TileSide];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int64_t input_col = static_cast<int64_t>(blockIdx.x) * TileSide + tx;
  for (int local_row = ty; local_row < TileSide; local_row += blockDim.y) {
    const int64_t row = static_cast<int64_t>(blockIdx.y) * TileSide + local_row;
    const int input_slot = tx ^ (local_row & (warpSize - 1));
    if (row < rows && input_col < cols) {
      tile[local_row][input_slot] = input[row * cols + input_col];
    }
  }
  __syncthreads();

  for (int local_col = ty; local_col < TileSide; local_col += blockDim.y) {
    const int64_t output_row =
        static_cast<int64_t>(blockIdx.x) * TileSide + local_col;
    const int64_t output_col = static_cast<int64_t>(blockIdx.y) * TileSide + tx;
    const int output_slot = local_col ^ (tx & (warpSize - 1));
    if (output_row < cols && output_col < rows) {
      output[output_row * rows + output_col] = tile[tx][output_slot];
    }
  }
}

} // namespace

torch::Tensor transpose_naive(torch::Tensor x) {
  check_input(x);
  c10::cuda::CUDAGuard guard(x.device());
  auto output = torch::empty({x.size(1), x.size(0)}, x.options());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0)
    return output;

  const dim3 threads(kNaiveBlockSide, kNaiveBlockSide);
  const dim3 blocks(
      static_cast<unsigned int>((cols + threads.x - 1) / threads.x),
      static_cast<unsigned int>((rows + threads.y - 1) / threads.y));
  transpose_naive_kernel<<<blocks, threads, 0,
                           c10::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), output.data_ptr<float>(), rows, cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor transpose_shared_conflicting(torch::Tensor x) {
  check_input(x);
  c10::cuda::CUDAGuard guard(x.device());
  auto output = torch::empty({x.size(1), x.size(0)}, x.options());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0)
    return output;

  const dim3 threads(kTileSide, kBlockRows);
  const dim3 blocks(
      static_cast<unsigned int>((cols + kTileSide - 1) / kTileSide),
      static_cast<unsigned int>((rows + kTileSide - 1) / kTileSide));
  transpose_shared_conflicting_kernel<kTileSide>
      <<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          x.data_ptr<float>(), output.data_ptr<float>(), rows, cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor transpose_padding(torch::Tensor x) {
  check_input(x);
  c10::cuda::CUDAGuard guard(x.device());
  auto output = torch::empty({x.size(1), x.size(0)}, x.options());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0)
    return output;

  const dim3 threads(kTileSide, kBlockRows);
  const dim3 blocks(
      static_cast<unsigned int>((cols + kTileSide - 1) / kTileSide),
      static_cast<unsigned int>((rows + kTileSide - 1) / kTileSide));
  transpose_padding_kernel<kTileSide>
      <<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          x.data_ptr<float>(), output.data_ptr<float>(), rows, cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor transpose_swizzled(torch::Tensor x) {
  check_input(x);
  c10::cuda::CUDAGuard guard(x.device());
  auto output = torch::empty({x.size(1), x.size(0)}, x.options());
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0)
    return output;

  const dim3 threads(kTileSide, kBlockRows);
  const dim3 blocks(
      static_cast<unsigned int>((cols + kTileSide - 1) / kTileSide),
      static_cast<unsigned int>((rows + kTileSide - 1) / kTileSide));
  transpose_swizzled_kernel<kTileSide>
      <<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          x.data_ptr<float>(), output.data_ptr<float>(), rows, cols);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("transpose_naive", &transpose_naive);
  m.def("transpose_shared_conflicting", &transpose_shared_conflicting);
  m.def("transpose_padding", &transpose_padding);
  m.def("transpose_swizzled", &transpose_swizzled);
}
