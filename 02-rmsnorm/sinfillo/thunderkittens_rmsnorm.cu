#include "kittens.cuh"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>
#include <torch/extension.h>

using namespace kittens;

constexpr float kEps = 1e-6f;
using GlobalMatrix = gl2<float, -1, -1>;

// Padding contributes zero to the sum of squares.
template<int Tile>
__device__ void load_vector(rv_fl<Tile> &values, const GlobalMatrix &input, int row, int tile) {
    if (input.cols() - tile * Tile >= Tile) {
        warp::load(values, input, {row, tile});
        return;
    }
    #pragma unroll
    for (int j = 0; j < rv_fl<Tile>::outer_dim; ++j) {
        const int col = tile * Tile + j * WARP_THREADS + laneid();
        values[j][0] = col < input.cols() ? input.raw_ptr[size_t(row) * input.cols() + col] : 0.f;
    }
}

template<int Tile>
__device__ void store_vector(GlobalMatrix &out, const rv_fl<Tile> &values, int row, int tile) {
    if (out.cols() - tile * Tile >= Tile) {
        warp::store(out, values, {row, tile});
        return;
    }
    #pragma unroll
    for (int j = 0; j < rv_fl<Tile>::outer_dim; ++j) {
        const int col = tile * Tile + j * WARP_THREADS + laneid();
        if (col < out.cols()) out.raw_ptr[size_t(row) * out.cols() + col] = values[j][0];
    }
}

// One warp per row; read x again after reducing the sum of squares.
template<int Tile, int Warps>
__global__ __launch_bounds__(Warps * WARP_THREADS)
void streaming_kernel(GlobalMatrix x, GlobalMatrix weight, GlobalMatrix out) {
    const int row = blockIdx.x * Warps + warpid();
    if (row >= x.rows()) return;
    const int tiles = (x.cols() - 1) / Tile + 1;
    rv_fl<Tile> values, sum_sq, weights;
    warp::zero(sum_sq);
    for (int tile = 0; tile < tiles; ++tile) {
        load_vector<Tile>(values, x, row, tile);
        warp::mul(values, values, values);
        warp::add(sum_sq, sum_sq, values);
    }
    float total;
    warp::sum(total, sum_sq);
    const float inv_rms = rsqrtf(total / x.cols() + kEps);
    for (int tile = 0; tile < tiles; ++tile) {
        load_vector<Tile>(values, x, row, tile);
        load_vector<Tile>(weights, weight, 0, tile);
        warp::mul(values, values, inv_rms);
        warp::mul(values, values, weights);
        store_vector<Tile>(out, values, row, tile);
    }
}

// Keep x in registers. Cooperative=true gives the entire block one row.
template<int Tile, int Warps, bool Cooperative>
__global__ __launch_bounds__(Warps * WARP_THREADS)
void retained_kernel(GlobalMatrix x, GlobalMatrix weight, GlobalMatrix out) {
    const int row = Cooperative ? blockIdx.x : blockIdx.x * Warps + warpid();
    if (row >= x.rows()) return;
    const int tile = Cooperative ? warpid() : 0;
    rv_fl<Tile> values, squares, weights;
    load_vector<Tile>(values, x, row, tile);
    warp::mul(squares, values, values);
    float total;
    warp::sum(total, squares);
    if constexpr (Cooperative) {
        __shared__ float partial[Warps];
        if (laneid() == 0) partial[warpid()] = total;
        __syncthreads();
        total = 0.f;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) total += partial[w];
    }
    const float inv_rms = rsqrtf(total / x.cols() + kEps);
    load_vector<Tile>(weights, weight, 0, tile);
    warp::mul(values, values, inv_rms);
    warp::mul(values, values, weights);
    store_vector<Tile>(out, values, row, tile);
}

template<int Tile, int Warps>
void launch(GlobalMatrix x, GlobalMatrix w, GlobalMatrix out, cudaStream_t stream, const std::string &mode) {
    const int blocks = (x.rows() + Warps - 1) / Warps;
    if (mode == "stream")
        streaming_kernel<Tile, Warps><<<blocks, Warps * WARP_THREADS, 0, stream>>>(x, w, out);
    else if (mode == "register")
        retained_kernel<Tile, Warps, false><<<blocks, Warps * WARP_THREADS, 0, stream>>>(x, w, out);
    else
        retained_kernel<Tile, Warps, true><<<x.rows(), Warps * WARP_THREADS, 0, stream>>>(x, w, out);
}

template<int Tile>
void dispatch(GlobalMatrix x, GlobalMatrix w, GlobalMatrix out, cudaStream_t stream,
              const std::string &mode, int warps) {
    switch (warps) {
        case 4: return launch<Tile, 4>(x, w, out, stream, mode);
        case 8: return launch<Tile, 8>(x, w, out, stream, mode);
        case 16: return launch<Tile, 16>(x, w, out, stream, mode);
    }
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor weight,
                      const std::string &mode, int tile, int warps) {
    TORCH_CHECK(x.is_cuda() && x.device() == weight.device(), "expected inputs on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && weight.scalar_type() == torch::kFloat32,
                "expected float32 inputs");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 1 && x.size(1) == weight.size(0)
                && x.is_contiguous() && weight.is_contiguous(), "expected contiguous x[M, N] and weight[N]");
    const auto rows = size_t(x.size(0)), cols = size_t(x.size(1));
    TORCH_CHECK(cols > 0 && cols <= std::numeric_limits<int>::max()
                && rows <= std::numeric_limits<int>::max(), "expected nonempty rows and 32-bit dimensions");
    TORCH_CHECK(mode == "stream" || mode == "register" || mode == "cooperative", "unknown mode");
    TORCH_CHECK(warps == 4 || warps == 8 || warps == 16, "expected 4, 8 or 16 warps");
    TORCH_CHECK(tile == 256 || tile == 512 || tile == 1024 || tile == 2048 || tile == 4096 || tile == 8192,
                "unsupported tile size");
    TORCH_CHECK(mode == "stream" || cols <= size_t(tile) * (mode == "cooperative" ? warps : 1),
                "row does not fit in the retained register tiles");
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    if (rows == 0) {
        return out;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const GlobalMatrix gx{x.data_ptr<float>(), nullptr, nullptr, rows, cols};
    const GlobalMatrix gw{weight.data_ptr<float>(), nullptr, nullptr, 1, cols};
    const GlobalMatrix gy{out.data_ptr<float>(), nullptr, nullptr, rows, cols};
    switch (tile) {
        case 256: dispatch<256>(gx, gw, gy, stream, mode, warps); break;
        case 512: dispatch<512>(gx, gw, gy, stream, mode, warps); break;
        case 1024: dispatch<1024>(gx, gw, gy, stream, mode, warps); break;
        case 2048: dispatch<2048>(gx, gw, gy, stream, mode, warps); break;
        case 4096: dispatch<4096>(gx, gw, gy, stream, mode, warps); break;
        case 8192: dispatch<8192>(gx, gw, gy, stream, mode, warps); break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor rmsnorm_default(torch::Tensor x, torch::Tensor weight) {
    const auto cols = x.dim() == 2 ? x.size(1) : 0;
    // Use up to 16 warps per row before increasing the register tile size.
    if (cols <= 1024) return rmsnorm(x, weight, "cooperative", 256, 4);
    if (cols <= 2048) return rmsnorm(x, weight, "cooperative", 256, 8);
    if (cols <= 4096) return rmsnorm(x, weight, "cooperative", 256, 16);
    if (cols <= 8192) return rmsnorm(x, weight, "cooperative", 512, 16);
    if (cols <= 16384) return rmsnorm(x, weight, "cooperative", 1024, 16);
    // Cap the default register tile at 1024 values per warp for wider rows.
    return rmsnorm(x, weight, "stream", 1024, 4);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm", &rmsnorm_default, pybind11::arg("x"), pybind11::arg("weight"));
    m.def("rmsnorm", &rmsnorm, pybind11::arg("x"), pybind11::arg("weight"),
          pybind11::arg("mode") = "stream", pybind11::arg("tile") = 1024, pybind11::arg("warps") = 4);
}
