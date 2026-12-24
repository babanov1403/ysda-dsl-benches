// PyTorch binding for the controlled Hopper TMA + WGMMA prototype.
// Preparation happens in PreparedRunner's constructor; run() is the compact
// timing/capture path and only launches prepared work on PyTorch's current stream.

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <limits>

#include "cuda_gemm.cu"

namespace {

using advanced_tma_wgmma::ByteSpan;

int checked_i32(int64_t value, const char* label) {
  TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), label,
              " must fit signed int32");
  return static_cast<int>(value);
}

void check_matrix(const torch::Tensor& tensor, at::ScalarType dtype,
                  const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unexpected dtype");
  TORCH_CHECK(tensor.dim() == 2, name, " must be two-dimensional");
  TORCH_CHECK(tensor.stride(1) == 1, name,
              " must be row-major (stride(1) == 1)");
  TORCH_CHECK(tensor.stride(0) >= tensor.size(1), name,
              " has overlapping row storage (stride(0) < size(1))");
  checked_i32(tensor.size(0), name);
  checked_i32(tensor.size(1), name);
  checked_i32(tensor.stride(0), name);
}

ByteSpan tensor_span(const torch::Tensor& tensor, int rows, int ld,
                     size_t element_bytes, const char* name) {
  // Deliberately cover complete physical rows, including padding: C must not
  // overlap any bytes that an input view could read.
  if (rows == 0) return {};
  const uint64_t elements = static_cast<uint64_t>(rows) *
                            static_cast<uint64_t>(ld);
  TORCH_CHECK(elements <= std::numeric_limits<uintptr_t>::max() / element_bytes,
              name, " byte span overflows uintptr_t");
  const uintptr_t begin = reinterpret_cast<uintptr_t>(tensor.data_ptr());
  const uintptr_t bytes = static_cast<uintptr_t>(elements * element_bytes);
  TORCH_CHECK(begin <= std::numeric_limits<uintptr_t>::max() - bytes, name,
              " address span overflows uintptr_t");
  return {begin, begin + bytes};
}

void check_alignment(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK((reinterpret_cast<uintptr_t>(tensor.data_ptr()) & 15u) == 0,
              name, " base pointer must be 16-byte aligned");
}

pybind11::dict resources_for(const advanced_tma_wgmma::PreparedMaps& prepared) {
  cudaFuncAttributes attributes{};
  const auto status = cudaFuncGetAttributes(&attributes,
                                            advanced_tma_wgmma::gemm_kernel);
  TORCH_CHECK(status == cudaSuccess, "cudaFuncGetAttributes failed: ",
              cudaGetErrorString(status));
  pybind11::dict result;
  result["algorithm"] = "tma_wgmma_64x64x64_two_buffer_swizzle128b";
  result["input_dtype"] = "float16";
  result["output_dtype"] = "float32";
  result["bm"] = advanced_tma_wgmma::kBM;
  result["bn"] = advanced_tma_wgmma::kBN;
  result["bk"] = advanced_tma_wgmma::kBK;
  result["instruction_k"] = advanced_tma_wgmma::kInstructionK;
  result["stages"] = advanced_tma_wgmma::kStages;
  result["threads"] = advanced_tma_wgmma::kThreads;
  result["block"] = pybind11::make_tuple(advanced_tma_wgmma::kThreads, 1, 1);
  result["grid"] = pybind11::make_tuple(prepared.grid.x, prepared.grid.y, 1);
  result["registers_per_thread"] = attributes.numRegs;
  result["static_shared_bytes"] = attributes.sharedSizeBytes;
  result["local_bytes_per_thread"] = attributes.localSizeBytes;
  result["max_threads_per_block"] = attributes.maxThreadsPerBlock;
  result["tma_copy"] = "whole 64x64 FP16 A and B tiles";
  result["shared_layout"] = "CUTLASS canonical SW128 layouts";
  return result;
}

class PreparedRunner {
 public:
  PreparedRunner(torch::Tensor a, torch::Tensor b, torch::Tensor out)
      : a_(std::move(a)), b_(std::move(b)), out_(std::move(out)) {
    validate_and_prepare();
  }

  torch::Tensor run() {
    // No allocation, map construction, device property lookup or sync here.
    c10::cuda::CUDAGuard guard(a_.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(a_.get_device());
    advanced_tma_wgmma::launch_prepared(prepared_, out_.data_ptr<float>(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_;
  }

  pybind11::dict resources() const { return resources_; }

 private:
  void validate_and_prepare() {
    check_matrix(a_, at::kHalf, "A");
    check_matrix(b_, at::kHalf, "B");
    check_matrix(out_, at::kFloat, "out");
    TORCH_CHECK(a_.device() == b_.device() && a_.device() == out_.device(),
                "A, B and out must be on the same CUDA device");

    const int m = checked_i32(a_.size(0), "M");
    const int k = checked_i32(a_.size(1), "K");
    const int n = checked_i32(b_.size(1), "N");
    const int lda = checked_i32(a_.stride(0), "lda");
    const int ldb = checked_i32(b_.stride(0), "ldb");
    const int ldc = checked_i32(out_.stride(0), "ldc");
    TORCH_CHECK(b_.size(0) == k, "B must have shape [K, N]");
    TORCH_CHECK(out_.size(0) == m && out_.size(1) == n,
                "out must have shape [M, N]");
    TORCH_CHECK(m > 0 && n > 0, "PreparedRunner requires positive M and N");

    // TMA source rows are FP16 and require a 16-B physical pitch.  C has scalar
    // stores but the common advanced contract still uses a 16-B base and eight
    // FP32 elements per physical row; there is deliberately no 32-B WMMA rule.
    if (k != 0) {
      check_alignment(a_, "A");
      check_alignment(b_, "B");
      TORCH_CHECK(lda % 8 == 0 && ldb % 8 == 0,
                  "FP16 A/B leading dimensions must be multiples of 8 elements");
    }
    check_alignment(out_, "out");
    TORCH_CHECK(ldc % 8 == 0,
                "FP32 out leading dimension must be a multiple of 8 elements");

    const auto span_a = tensor_span(a_, m, lda, sizeof(at::Half), "A");
    const auto span_b = tensor_span(b_, k, ldb, sizeof(at::Half), "B");
    const auto span_out = tensor_span(out_, m, ldc, sizeof(float), "out");
    // A/B are read-only and may alias each other.  C cannot overlap either.
    TORCH_CHECK(!advanced_tma_wgmma::overlaps(span_out, span_a) &&
                    !advanced_tma_wgmma::overlaps(span_out, span_b),
                "out must not overlap A or B storage");

    c10::cuda::CUDAGuard guard(a_.device());
    prepared_ = advanced_tma_wgmma::prepare(
        reinterpret_cast<const __half*>(a_.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b_.data_ptr<at::Half>()),
        out_.data_ptr<float>(), m, n, k, lda, ldb, ldc);
    resources_ = resources_for(prepared_);
  }

  torch::Tensor a_, b_, out_;
  advanced_tma_wgmma::PreparedMaps prepared_{};
  pybind11::dict resources_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Prepared raw CUDA Hopper TMA + WGMMA GEMM runner";
  pybind11::class_<PreparedRunner>(m, "PreparedRunner")
      .def(pybind11::init<torch::Tensor, torch::Tensor, torch::Tensor>(),
           pybind11::arg("a"), pybind11::arg("b"), pybind11::arg("out"))
      .def("run", &PreparedRunner::run)
      .def("__call__", &PreparedRunner::run)
      .def("resources", &PreparedRunner::resources);
}
