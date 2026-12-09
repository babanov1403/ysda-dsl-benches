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
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kNaiveBlock = 16;
constexpr int kTile = 32;
constexpr int kBlockRows = 8;
constexpr int kRowsPerThread = kTile / kBlockRows;

__global__ void matrix_multiply_naive(
    const float* a, const float* b, float* c, int64_t w, int64_t h, int64_t k) {
    const int64_t x = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t y = int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    for (int64_t idx = 0; idx < k; ++idx) {
        acc = fmaf(a[idx + y * k], b[idx * w + x], acc);
    }
    c[x + w * y] = acc;
}

__device__ void load_tile(const float* matrix, float tile[kTile][kTile + 1],
                          int64_t tile_x, int64_t tile_y, int64_t h, int64_t w) {
    const int x = threadIdx.x;
    const int y = kRowsPerThread * threadIdx.y;
    const int64_t col = tile_x * kTile + x;
    for (int shift = 0; shift < kRowsPerThread; ++shift) {
        const int64_t row = tile_y * kTile + y + shift;
        tile[x][y + shift] = (col < w && row < h) ? matrix[row * w + col] : 0.0f;
    }
}

__device__ void multiply_tiles(const float a[kTile][kTile + 1],
                               const float b[kTile][kTile + 1],
                               float out[kTile][kTile + 1]) {
    const int x = threadIdx.x;
    const int y = kRowsPerThread * threadIdx.y;
    float ans[kRowsPerThread]{};
    for (int shift = 0; shift < kRowsPerThread; ++shift) {
        for (int k = 0; k < kTile; ++k) {
            ans[shift] += a[k][y + shift] * b[x][k];
        }
    }
    for (int shift = 0; shift < kRowsPerThread; ++shift) {
        out[x][y + shift] += ans[shift];
    }
}

__global__ void matrix_multiply_via_local_memory(
    const float* a, const float* b, float* c, int64_t w, int64_t h, int64_t k) {
    __shared__ float shared_a[kTile][kTile + 1];
    __shared__ float shared_b[kTile][kTile + 1];
    __shared__ float shared_c[kTile][kTile + 1];
    const int x = threadIdx.x;
    const int y = kRowsPerThread * threadIdx.y;
    for (int shift = 0; shift < kRowsPerThread; ++shift) {
        shared_c[x][y + shift] = 0.0f;
    }
    __syncthreads();

    for (int64_t tile = 0; tile < (k + kTile - 1) / kTile; ++tile) {
        load_tile(a, shared_a, tile, blockIdx.y, h, k);
        load_tile(b, shared_b, blockIdx.x, tile, k, w);
        __syncthreads();
        multiply_tiles(shared_a, shared_b, shared_c);
        __syncthreads();
    }

    const int64_t col = int64_t(blockIdx.x) * kTile + x;
    const int64_t first_row = int64_t(blockIdx.y) * kTile + y;
    for (int shift = 0; shift < kRowsPerThread; ++shift) {
        const int64_t row = first_row + shift;
        if (col < w && row < h) {
            c[row * w + col] = shared_c[x][y + shift];
        }
    }
}

template <bool Tiled>
at::Tensor matmul(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.device() == a.device(), "A and B must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat, "Expected FP32 inputs");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Expected A[M,K] and B[K,N]");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "Expected contiguous row-major matrices");
    const c10::cuda::CUDAGuard guard(a.device());
    const auto m = a.size(0), k = a.size(1), n = b.size(1);
    auto c = at::empty({m, n}, a.options());
    if (c.numel() == 0) return c;
    if (k == 0) return c.zero_();

    const auto stream = c10::cuda::getCurrentCUDAStream();
    constexpr int width = Tiled ? kTile : kNaiveBlock;
    const dim3 block(width, Tiled ? kBlockRows : kNaiveBlock);
    // Each launch can address at most 65535 blocks along grid.y.
    constexpr int64_t max_rows = int64_t{65535} * width;
    for (int64_t start = 0; start < m; start += max_rows) {
        const auto rows = std::min(max_rows, m - start);
        const dim3 grid((n + width - 1) / width, (rows + width - 1) / width);
        const auto* ap = a.data_ptr<float>() + start * k;
        const auto* bp = b.data_ptr<float>();
        auto* cp = c.data_ptr<float>() + start * n;
        if constexpr (Tiled) {
            matrix_multiply_via_local_memory<<<grid, block, 0, stream>>>(ap, bp, cp, n, rows, k);
        } else {
            matrix_multiply_naive<<<grid, block, 0, stream>>>(ap, bp, cp, n, rows, k);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return c;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("naive", &matmul<false>);
    m.def("shared", &matmul<true>);
}
