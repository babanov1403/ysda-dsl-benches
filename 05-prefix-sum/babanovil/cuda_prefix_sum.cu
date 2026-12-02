#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

torch::Tensor prefix_sum(torch::Tensor x) {
    TORCH_CHECK(false, "TODO: implement me!");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prefix_sum", &prefix_sum);
}
