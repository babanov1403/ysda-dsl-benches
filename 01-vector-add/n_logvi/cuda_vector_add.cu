#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

template <int Width>
__global__ void add(const float *__restrict__ a, const float *__restrict__ b,
                    float *__restrict__ c, int64_t n) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if constexpr (Width == 1) {
    if (index < n) {
      c[index] = a[index] + b[index];
    }
  } else {
    const int64_t vector_count = n / Width;
    if (index < vector_count) {
      if constexpr (Width == 2) {
        const float2 av = reinterpret_cast<const float2 *>(a)[index];
        const float2 bv = reinterpret_cast<const float2 *>(b)[index];
        reinterpret_cast<float2 *>(c)[index] = {av.x + bv.x, av.y + bv.y};
      } else {
        const float4 av = reinterpret_cast<const float4 *>(a)[index];
        const float4 bv = reinterpret_cast<const float4 *>(b)[index];
        reinterpret_cast<float4 *>(c)[index] = {av.x + bv.x, av.y + bv.y,
                                                av.z + bv.z, av.w + bv.w};
      }
    }

    // Первые n % Width потоков дополнительно обрабатывают остаток скалярно.
    const int64_t tail_index = vector_count * Width + index;
    if (tail_index < n) {
      c[tail_index] = a[tail_index] + b[tail_index];
    }
  }
}

torch::Tensor cuda_add(torch::Tensor a, torch::Tensor b,
                       int64_t block_size = 256, int64_t width = 1) {
  TORCH_CHECK(a.is_cuda(), "a must be a CUDA tensor");
  TORCH_CHECK(b.is_cuda(), "b must be a CUDA tensor");
  TORCH_CHECK(a.get_device() == b.get_device(),
              "a and b must be on the same GPU");

  TORCH_CHECK(a.scalar_type() == torch::kFloat32, "a must have dtype float32");
  TORCH_CHECK(b.scalar_type() == torch::kFloat32, "b must have dtype float32");
  TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
  TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
  TORCH_CHECK(a.sizes() == b.sizes(), "a and b must have the same shape");
  TORCH_CHECK(width == 1 || width == 2 || width == 4,
              "width must be 1, 2, or 4");

  c10::cuda::CUDAGuard guard(a.device());
  const auto *properties = at::cuda::getDeviceProperties(a.get_device());
  TORCH_CHECK(block_size > 0 && block_size <= properties->maxThreadsPerBlock,
              "block_size must be in [1, ", properties->maxThreadsPerBlock,
              "]");

  auto out = torch::empty_like(a);
  const int64_t n = a.numel();
  if (n == 0) {
    return out;
  }

  if (width > 1) {
    const auto alignment = static_cast<uintptr_t>(width * sizeof(float));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr<float>()) % alignment ==
                    0,
                "a is not aligned for width ", width);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(b.data_ptr<float>()) % alignment ==
                    0,
                "b is not aligned for width ", width);
    TORCH_CHECK(
        reinterpret_cast<uintptr_t>(out.data_ptr<float>()) % alignment == 0,
        "output is not aligned for width ", width);
  }

  const int64_t elements_per_block = block_size * width;
  const int64_t block_count = (n + elements_per_block - 1) / elements_per_block;
  TORCH_CHECK(block_count <= properties->maxGridSize[0],
              "tensor is too large for the GPU grid");

  const dim3 blocks{static_cast<unsigned int>(block_count), 1, 1};
  const dim3 threads{static_cast<unsigned int>(block_size), 1, 1};
  const auto stream = c10::cuda::getCurrentCUDAStream();

  if (width == 1) {
    add<1><<<blocks, threads, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
  } else if (width == 2) {
    add<2><<<blocks, threads, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
  } else {
    add<4><<<blocks, threads, 0, stream>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add", &cuda_add, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("block_size") = 256, pybind11::arg("width") = 1);
}
