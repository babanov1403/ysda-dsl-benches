#include "kittens.cuh"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>
#include <torch/extension.h>

using namespace kittens;

constexpr int kTileSize = 1024;
constexpr int kWarpsPerBlock = 4;
constexpr float kEps = 1e-6f;
using GlobalMatrix = gl2<float, -1, -1>;
using RegisterVector = rv_fl<kTileSize>;

// Padding contributes zero to the sum of squares.
__device__ void load_vector(RegisterVector &values, const GlobalMatrix &input, int row, int tile) {
    if (input.cols() - tile * kTileSize >= kTileSize) {
        warp::load(values, input, {row, tile});
        return;
    }
    #pragma unroll
    for (int j = 0; j < RegisterVector::outer_dim; ++j) {
        const int col = tile * kTileSize + j * WARP_THREADS + laneid();
        values[j][0] = col < input.cols() ? input.raw_ptr[size_t(row) * input.cols() + col] : 0.f;
    }
}

__global__ void rmsnorm_kernel(GlobalMatrix x, GlobalMatrix weight, GlobalMatrix out) {
    const int row = blockIdx.x * kWarpsPerBlock + warpid();
    if (row >= x.rows()) {
        return;
    }
    const int tiles = (x.cols() - 1) / kTileSize + 1;
    RegisterVector values, sum_sq, weights;
    warp::zero(sum_sq);
    for (int tile = 0; tile < tiles; ++tile) {
        load_vector(values, x, row, tile);
        warp::mul(values, values, values);
        warp::add(sum_sq, sum_sq, values);
    }
    float total;
    warp::sum(total, sum_sq);
    const float inv_rms = rsqrtf(total / x.cols() + kEps);

    for (int tile = 0; tile < tiles; ++tile) {
        load_vector(values, x, row, tile);
        load_vector(weights, weight, 0, tile);
        warp::mul(values, values, inv_rms);
        warp::mul(values, values, weights);
        if (x.cols() - tile * kTileSize >= kTileSize) {
            warp::store(out, values, {row, tile});
        } else {
            #pragma unroll
            for (int j = 0; j < RegisterVector::outer_dim; ++j) {
                const int col = tile * kTileSize + j * WARP_THREADS + laneid();
                if (col < x.cols()) {
                    out.raw_ptr[size_t(row) * x.cols() + col] = values[j][0];
                }
            }
        }
    }
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device(), "expected inputs on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && weight.scalar_type() == torch::kFloat32,
                "expected float32 inputs");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && x.size(1) == weight.size(0)
                && x.is_contiguous() && weight.is_contiguous(), "expected contiguous x[M, N] and weight[N]");
    const auto rows = size_t(x.size(0)), cols = size_t(x.size(1));
    TORCH_CHECK(cols > 0 && cols <= std::numeric_limits<int>::max()
                && rows <= std::numeric_limits<int>::max(), "expected nonempty rows and 32-bit dimensions");
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    if (rows == 0) {
        return out;
    }
    const int blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const auto stream = c10::cuda::getCurrentCUDAStream();
    rmsnorm_kernel<<<blocks, kWarpsPerBlock * WARP_THREADS, 0, stream>>>(
        GlobalMatrix{x.data_ptr<float>(), nullptr, nullptr, rows, cols},
        GlobalMatrix{weight.data_ptr<float>(), nullptr, nullptr, 1, cols},
        GlobalMatrix{out.data_ptr<float>(), nullptr, nullptr, rows, cols});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm", &rmsnorm);
}
