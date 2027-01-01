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

torch::Tensor cuda_shared(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && a.device() == b.device() && a.is_contiguous() && b.is_contiguous());
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0));

    const auto m = a.size(0), n = b.size(1), k = a.size(1);
    const auto* A = a.data_ptr<float>();
    const auto* B = b.data_ptr<float>();
    constexpr int tile = GROUP_SIZE_X_TR;
    if (!m || !n || !k) return torch::zeros({m, n}, a.options());
    TORCH_CHECK(m <= 65535 * tile && n <= INT_MAX && k <= INT_MAX);
    TORCH_CHECK(std::max({a.numel(), b.numel(), m * n}) <= UINT32_MAX);

    c10::cuda::CUDAGuard guard(a.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto c = torch::empty({m, n}, a.options());
    dim3 block(tile, GROUP_SIZE_Y_TR);
    dim3 grid((n + tile - 1) / tile, (m + tile - 1) / tile);
    matrix_multiply_via_local_memory<<<grid, block, 0, stream>>>(
        A, B, c.data_ptr<float>(), n, m, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("shared", &cuda_shared);
}
