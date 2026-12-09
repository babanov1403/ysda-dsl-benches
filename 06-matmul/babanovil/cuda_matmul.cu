#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>

#define GROUP_SIZE_X_TR 32
#define GROUP_SIZE_Y_TR 8
#define WARP_ROWS (GROUP_SIZE_X_TR / GROUP_SIZE_Y_TR)

__device__ void load_tile(
                       const float* matrix, // h x w
                       float shared_mem[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1],
                       const int tileIdx,
                       const int tileJdx,
                       const int h,
                       const int w
) {
    const auto x = threadIdx.x + tileIdx * blockDim.x;
    const auto y = threadIdx.y + tileJdx * blockDim.y;

    const auto local_x = threadIdx.x;
    const auto local_y = threadIdx.y;

    // 16 x 16 => 32 x 8 => each thread warp computes 4 rows 
    // we process from [4 * local_y; 4 * (local_y + 1) )

    for (int shift = 0; shift < WARP_ROWS; shift++) {
        if (x < w && (WARP_ROWS * y + shift) < h) {
            shared_mem[local_x][WARP_ROWS * local_y + shift] = matrix[x + (WARP_ROWS * y + shift) * w];
        } else {
            shared_mem[local_x][WARP_ROWS * local_y + shift] = 0;
        }
    }

}

__device__ void multiply_tiles(
                const float a[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1],
                const float b[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1],
                float out[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1]
) {
    const auto x = threadIdx.x;
    const auto y = threadIdx.y;

    float ans[WARP_ROWS]{};
    for (int shift = 0; shift < WARP_ROWS; shift++) {
        for (int k = 0; k < GROUP_SIZE_X_TR; k++) {
            ans[shift] += a[k][WARP_ROWS * y + shift] * b[x][k];
        }
    }

    for (int shift = 0; shift < WARP_ROWS; shift++) {
        out[x][WARP_ROWS * y + shift] += ans[shift]; 
    }
}

__global__ void matrix_multiply_via_local_memory(
                       const float* a, // rows=h x cols=k
                       const float* b, // rows=k x cols=w
                             float* c, // rows=h x cols=w
                       unsigned int w,
                       unsigned int h,
                       unsigned int k)
{
    const auto x = threadIdx.x + blockDim.x * blockIdx.x;
    const auto y = threadIdx.y + blockDim.y * blockIdx.y;

    __shared__ float shared_a[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1];
    __shared__ float shared_b[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1];
    __shared__ float shared_c[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + 1];

    for (int shift = 0; shift < WARP_ROWS; shift++) {
        shared_c[threadIdx.x][WARP_ROWS * threadIdx.y + shift] = 0.0f;
    }

    __syncthreads();

    const auto tileX = blockIdx.x;
    const auto tileY = blockIdx.y;

    // tileYth row of tiles in A
    // tileXth column of tiles in B

    const auto tiledA = (k + WARP_ROWS * blockDim.y - 1) / (WARP_ROWS * blockDim.y);
    const auto tiledB = (k + blockDim.x - 1) / blockDim.x;

    for (auto tileIdx = 0; tileIdx < tiledA; tileIdx++) {
        assert(tiledA == tiledB);
        load_tile(a, shared_a, tileIdx, tileY, h, k);
        load_tile(b, shared_b, tileX, tileIdx, k, w);

        __syncthreads();

        multiply_tiles(shared_a, shared_b, shared_c);

        __syncthreads();
    } 

    // __syncthreads();
    // xth column of B
    // yth row of A
    // in y + w * x

    const auto local_x = threadIdx.x;
    const auto local_y = threadIdx.y;

    // 16 x 16 => 32 x 8 => each thread warp computes 4 rows 
    // we process from [4 * local_y; 4 * (local_y + 1) )

    for (int shift = 0; shift < WARP_ROWS; shift++) {
        if (x < w && (WARP_ROWS * y + shift) < h) {
            c[x + (WARP_ROWS * y + shift) * w] = shared_c[local_x][WARP_ROWS * local_y + shift];
        }
    }
}

torch::Tensor matmul_output(const torch::Tensor& a, const torch::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.device() == a.device(), "Expected A and B on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "Expected FP32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Expected A[M,K] and B[K,N]");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "Expected contiguous row-major matrices");
    return torch::empty({a.size(0), b.size(1)}, a.options());
}

torch::Tensor cuda_shared(torch::Tensor a, torch::Tensor b) {
    auto c = matmul_output(a, b);
    if (c.numel() == 0) return c;
    const auto h = a.size(0);
    const auto k = a.size(1);
    const auto w = b.size(1);
    if (k == 0) return c.zero_();
    TORCH_CHECK(w <= INT_MAX && k <= INT_MAX && b.numel() <= UINT32_MAX,
                "Matrix dimensions exceed the CUDA kernel's 32-bit indexing range");

    c10::cuda::CUDAGuard guard(a.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 block(GROUP_SIZE_X_TR, GROUP_SIZE_Y_TR);
    constexpr int tile_h = GROUP_SIZE_Y_TR * WARP_ROWS;
    const int64_t max_rows = std::min<int64_t>(65535 * tile_h, UINT32_MAX / std::max(w, k));
    for (int64_t row = 0; row < h; row += max_rows) {
        const auto rows = std::min(h - row, max_rows);
        dim3 grid((w + block.x - 1) / block.x, (rows + tile_h - 1) / tile_h);
        matrix_multiply_via_local_memory<<<grid, block, 0, stream>>>(
            a.data_ptr<float>() + row * k, b.data_ptr<float>(), c.data_ptr<float>() + row * w, w, rows, k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shared", &cuda_shared);
}
