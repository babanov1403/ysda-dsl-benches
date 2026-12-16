#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

// GPGPUTasks2026, task03 (5ab97a7), src/kernels/cu/matrix_0{1,2}_transpose*.cu
#define GROUP_SIZE_X 16
#define GROUP_SIZE_Y 16
#define GROUP_SIZE_X_TR 32
#define GROUP_SIZE_Y_TR 8
#define TILE_SIZE 32
#define WARP_ROWS (GROUP_SIZE_X_TR / GROUP_SIZE_Y_TR)

__global__ void matrix_transpose_naive(
                       const float* matrix,            // w x h
                             float* transposed_matrix, // h x w
                             unsigned int w,
                             unsigned int h)
{
    uint x = threadIdx.x + blockDim.x * blockIdx.x;
    uint y = threadIdx.y + blockDim.y * blockIdx.y;
    
    if (x < w && y < h) {
        transposed_matrix[y + x * h] = matrix[x + y * w];
    }
}

template <int Padding>
__global__ void matrix_transpose_coalesced_via_local_memory(
                       const float* matrix,            // w x h
                             float* transposed_matrix, // h x w
                             unsigned int w,
                             unsigned int h)
{
    const auto x = threadIdx.x + blockDim.x * blockIdx.x;
    const auto y = threadIdx.y + blockDim.y * blockIdx.y;

    const auto local_x = threadIdx.x;
    const auto local_y = threadIdx.y;

    // 16 x 16 => 32 x 8 => each thread warp computes 4 rows 
    // we process from [4 * local_y; 4 * (local_y + 1) )

    __shared__ float shared_submatrix[GROUP_SIZE_X_TR][GROUP_SIZE_X_TR + Padding];

    for (int shift = 0; shift < WARP_ROWS; shift++) {
        if (x + (WARP_ROWS * y + shift) * w < w * h) {
            shared_submatrix[local_x][WARP_ROWS * local_y + shift] = matrix[x + (WARP_ROWS * y + shift) * w];
        }
    }

    __syncthreads();

    const auto out_x = local_x + blockIdx.y * TILE_SIZE; // ok

    for (int shift = 0; shift < WARP_ROWS; ++shift) {
        const auto tile_y = WARP_ROWS * local_y + shift; // ok
        const auto out_y = blockIdx.x * TILE_SIZE + tile_y; // ok

        if (out_x < h && out_y < w) {
            transposed_matrix[out_x + h * out_y] = shared_submatrix[tile_y][local_x];
        }
    }
}

template <bool Shared, int Padding = 1>
torch::Tensor transpose(torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    const auto h = x.size(0);
    const auto w = x.size(1);
    auto out = torch::empty({w, h}, x.options());
    if (x.numel() == 0) {
        return out;
    }

    auto stream = c10::cuda::getCurrentCUDAStream();

    if constexpr (Shared) {
        const dim3 block = dim3(GROUP_SIZE_X_TR, GROUP_SIZE_Y_TR);
        const auto tile_h = TILE_SIZE;
        const dim3 grid((w + block.x - 1) / block.x, (h + tile_h - 1) / tile_h);
        matrix_transpose_coalesced_via_local_memory<Padding><<<grid, block, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), w, h);
    } else {    
        const dim3 block = dim3(GROUP_SIZE_X, GROUP_SIZE_Y);
        const auto tile_h = block.y;
        const dim3 grid((w + block.x - 1) / block.x, (h + tile_h - 1) / tile_h);
        matrix_transpose_naive<<<grid, block, 0, stream>>>(x.data_ptr<float>(), out.data_ptr<float>(), w, h);
    }
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("naive", &transpose<false>);
    m.def("shared", &transpose<true>);
    m.def("shared_no_padding", &transpose<true, 0>);
}
