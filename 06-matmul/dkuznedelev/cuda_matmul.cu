#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <mma.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <type_traits>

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

// One warp computes one output tile. Shared staging keeps WMMA loads aligned
// even for matrices with odd strides or partial tiles.
template <class Input, class MmaType, int BK>
__global__ void tensor_core_matmul(const Input* a, const Input* b, Input* c,
                                   int64_t m, int64_t n, int64_t k) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda::wmma;
    constexpr int BM = 16, BN = 16;
    const int64_t tiles_n = (n + BN - 1) / BN;
    const int64_t mi = blockIdx.x / tiles_n * BM;
    const int64_t ni = blockIdx.x % tiles_n * BN;
    __shared__ __align__(32) Input as[BM * BK], bs[BK * BN];
    __shared__ __align__(32) float cs[BM * BN];
    fragment<matrix_a, BM, BN, BK, MmaType, row_major> af;
    fragment<matrix_b, BM, BN, BK, MmaType, row_major> bf;
    fragment<accumulator, BM, BN, BK, float> cf;
    fill_fragment(cf, 0.0f);
    for (int64_t ki = 0; ki < k; ki += BK) {
        for (int i = threadIdx.x; i < BM * BK; i += warpSize) {
            auto row = mi + i / BK, col = ki + i % BK;
            Input x = row < m && col < k ? a[row * k + col] : Input{};
            if constexpr (BK == 8) x = __float_to_tf32(x);
            as[i] = x;
        }
        for (int i = threadIdx.x; i < BK * BN; i += warpSize) {
            auto row = ki + i / BN, col = ni + i % BN;
            Input x = row < k && col < n ? b[row * n + col] : Input{};
            if constexpr (BK == 8) x = __float_to_tf32(x);
            bs[i] = x;
        }
        __syncwarp();
        load_matrix_sync(af, as, BK);
        load_matrix_sync(bf, bs, BN);
        mma_sync(cf, af, bf, cf);
        __syncwarp();
    }
    store_matrix_sync(cs, cf, BN, mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < BM * BN; i += warpSize) {
        auto row = mi + i / BN, col = ni + i % BN;
        if (row < m && col < n) {
            if constexpr (std::is_same_v<Input, __half>) {
                c[row * n + col] = __float2half_rn(cs[i]);
            } else if constexpr (std::is_same_v<Input, __nv_bfloat16>) {
                c[row * n + col] = __float2bfloat16_rn(cs[i]);
            } else {
                c[row * n + col] = cs[i];
            }
        }
    }
#endif
}

template <class TorchType, class Input, class MmaType, int BK>
void launch_tensor_core(const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& c) {
    const auto m = a.size(0), n = b.size(1), k = a.size(1);
    const auto blocks = ((m + 15) / 16) * ((n + 15) / 16);
    TORCH_CHECK(blocks <= INT_MAX, "Matrix dimensions exceed the CUDA grid size");
    tensor_core_matmul<Input, MmaType, BK><<<blocks, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Input*>(a.data_ptr<TorchType>()),
        reinterpret_cast<const Input*>(b.data_ptr<TorchType>()),
        reinterpret_cast<Input*>(c.data_ptr<TorchType>()), m, n, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cuda_matmul(const torch::Tensor& a, const torch::Tensor& b, bool tf32) {
    TORCH_CHECK(a.is_cuda() && b.device() == a.device(), "Expected A and B on the same CUDA device");
    const auto dtype = a.scalar_type();
    TORCH_CHECK(dtype == b.scalar_type() && (dtype == torch::kFloat32 ||
                (!tf32 && (dtype == torch::kBFloat16 || dtype == torch::kFloat16))),
                "Expected matching FP32, BF16 or FP16 operands (only FP32 for TF32 mode)");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Expected A[M,K] and B[K,N]");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && !a.is_neg() && !b.is_neg(),
                "Expected contiguous, non-negated row-major matrices");
    c10::cuda::CUDAGuard guard(a.device());
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    if (c.numel() == 0) return c;
    const auto h = a.size(0);
    const auto k = a.size(1);
    const auto w = b.size(1);
    if (k == 0) return c.zero_();
    if (tf32 || dtype != torch::kFloat32) {
        int major;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, a.get_device()));
        TORCH_CHECK(major >= 8, "Tensor Core matmul requires SM80 or later");
        if (tf32) {
            launch_tensor_core<float, float, nvcuda::wmma::precision::tf32, 8>(a, b, c);
        } else if (dtype == torch::kBFloat16) {
            launch_tensor_core<at::BFloat16, __nv_bfloat16, __nv_bfloat16, 16>(a, b, c);
        } else {
            launch_tensor_core<at::Half, __half, __half, 16>(a, b, c);
        }
        return c;
    }
    TORCH_CHECK(w <= INT_MAX && k <= INT_MAX && b.numel() <= UINT32_MAX,
                "Matrix dimensions exceed the CUDA kernel's 32-bit indexing range");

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
    m.def("shared", [](const torch::Tensor& a, const torch::Tensor& b) { return cuda_matmul(a, b, false); });
    m.def("tf32", [](const torch::Tensor& a, const torch::Tensor& b) { return cuda_matmul(a, b, true); });
}
