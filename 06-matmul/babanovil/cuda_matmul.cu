/*
MIT License

Copyright (c) 2025 GPGPUCourse
Copyright (c) 2025 Agisoft LLC
Copyright (c) 2025 Nikolai Poliarnyi
Copyright (c) 2025 Boris Simiyutin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

// Ported from GPGPUTasks2026/task03: matrix_03_multiply_naive.cu and
// matrix_04_multiply_via_local_memory.cu.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

constexpr int NAIVE_BLOCK = 16;
constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;
constexpr int ROWS_PER_THREAD = TILE / BLOCK_ROWS;

// For very tall matrices, tile rows continue along grid.z after grid.y fills up.
__device__ int64_t block_row() {
    return int64_t(blockIdx.z) * gridDim.y + blockIdx.y;
}

__global__ void matmul_naive_kernel(const float* a, const float* b, float* c,
                                    int64_t m, int64_t n, int64_t k) {
    const int64_t row = block_row() * blockDim.y + threadIdx.y;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int64_t i = 0; i < k; ++i) {
        sum = fmaf(a[row * k + i], b[i * n + col], sum);
    }
    c[row * n + col] = sum;
}

__device__ void load_tile(const float* matrix, float tile[TILE][TILE + 1],
                          int64_t tile_row, int64_t tile_col, int64_t rows, int64_t cols) {
    const int x = threadIdx.x;
    const int y = ROWS_PER_THREAD * threadIdx.y;
    const int64_t col = tile_col * TILE + x;
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        const int64_t row = tile_row * TILE + y + i;
        tile[x][y + i] = (row < rows && col < cols) ? matrix[row * cols + col] : 0.0f;
    }
}

__global__ void matmul_shared_kernel(const float* a, const float* b, float* c,
                                     int64_t m, int64_t n, int64_t k) {
    __shared__ float tile_a[TILE][TILE + 1], tile_b[TILE][TILE + 1];
    const int x = threadIdx.x;
    const int y = ROWS_PER_THREAD * threadIdx.y;
    float result[ROWS_PER_THREAD]{};

    for (int64_t t = 0; t < (k + TILE - 1) / TILE; ++t) {
        load_tile(a, tile_a, block_row(), t, m, k);
        load_tile(b, tile_b, t, blockIdx.x, k, n);
        __syncthreads();
        for (int i = 0; i < ROWS_PER_THREAD; ++i) {
            float sum = 0.0f;
            for (int j = 0; j < TILE; ++j) {
                sum += tile_a[j][y + i] * tile_b[x][j];
            }
            result[i] += sum;
        }
        __syncthreads();
    }

    const int64_t col = int64_t(blockIdx.x) * TILE + x;
    for (int i = 0; i < ROWS_PER_THREAD; ++i) {
        const int64_t row = block_row() * TILE + y + i;
        if (row < m && col < n) c[row * n + col] = result[i];
    }
}

torch::Tensor matmul_output(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.device() == a.device(), "Expected A and B on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "Expected FP32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Expected A[M,K] and B[K,N]");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "Expected contiguous row-major matrices");
    return torch::empty({a.size(0), b.size(1)}, a.options());
}

dim3 matmul_grid(const torch::Tensor& out, int tile) {
    const auto rows = (out.size(0) + tile - 1) / tile;
    const auto cols = (out.size(1) + tile - 1) / tile;
    const auto planes = (rows + 65535 - 1) / 65535;
    return dim3(cols, (rows + planes - 1) / planes, planes);
}

torch::Tensor cuda_naive(torch::Tensor a, torch::Tensor b) {
    auto c = matmul_output(a, b);
    if (c.numel() == 0) return c;
    c10::cuda::CUDAGuard guard(a.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 block(NAIVE_BLOCK, NAIVE_BLOCK);
    matmul_naive_kernel<<<matmul_grid(c, NAIVE_BLOCK), block, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), c.size(0), c.size(1), a.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

torch::Tensor cuda_shared(torch::Tensor a, torch::Tensor b) {
    auto c = matmul_output(a, b);
    if (c.numel() == 0) return c;
    c10::cuda::CUDAGuard guard(a.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 block(TILE, BLOCK_ROWS);
    matmul_shared_kernel<<<matmul_grid(c, TILE), block, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), c.size(0), c.size(1), a.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("naive", &cuda_naive);
    m.def("shared", &cuda_shared);
}
