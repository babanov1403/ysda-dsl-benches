#include "kittens.cuh"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstddef>
#include <limits>
#include <torch/extension.h>

namespace {

constexpr int kTileSize = 128;
constexpr int kThreadsPerBlock = 256;
constexpr int kWarpSize = kittens::WARP_THREADS;
constexpr int kWarpsPerBlock = kThreadsPerBlock / kWarpSize;
constexpr int kElementsPerBlock = kWarpsPerBlock * kTileSize;

using GlobalVector = kittens::gl1<float, -1>;
using RegisterVector = kittens::rv_fl<kTileSize>;

__global__ void vector_add(GlobalVector a, GlobalVector b, GlobalVector out) {
    const int tile = blockIdx.x * kWarpsPerBlock + kittens::warpid();
    const int start = tile * kTileSize;
    const int remaining = a.cols() - start;

    if (remaining >= kTileSize) {
        RegisterVector left;
        RegisterVector right;
        // The column coordinate is a tile index for register-vector loads and stores.
        kittens::warp::load(left, a, {tile});
        kittens::warp::load(right, b, {tile});
        kittens::warp::add(left, left, right);
        kittens::warp::store(out, left, {tile});
        return;
    }

    // The last partial tile uses scalar accesses with a per-element bound.
    for (int offset = kittens::laneid(); offset < remaining; offset += kWarpSize) {
        const int i = start + offset;
        out.raw_ptr[i] = a.raw_ptr[i] + b.raw_ptr[i];
    }
}

torch::Tensor add(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda() && a.device() == b.device(), "expected inputs on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32,
                "expected float32 inputs");
    TORCH_CHECK(a.dim() == 1 && a.sizes() == b.sizes() && a.is_contiguous() && b.is_contiguous(),
                "expected contiguous vectors of the same length");

    const auto n = static_cast<std::size_t>(a.numel());
    TORCH_CHECK(n <= std::numeric_limits<int>::max(), "vector exceeds the ThunderKittens dimension limit");
    const c10::cuda::CUDAGuard guard(a.device());
    auto out = torch::empty_like(a);
    if (n == 0) {
        return out;
    }

    const int blocks = static_cast<int>((n + kElementsPerBlock - 1) / kElementsPerBlock);
    const auto stream = c10::cuda::getCurrentCUDAStream();
    vector_add<<<blocks, kThreadsPerBlock, 0, stream>>>(
        GlobalVector{a.data_ptr<float>(), nullptr, nullptr, nullptr, n},
        GlobalVector{b.data_ptr<float>(), nullptr, nullptr, nullptr, n},
        GlobalVector{out.data_ptr<float>(), nullptr, nullptr, nullptr, n});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("add", &add);
}
