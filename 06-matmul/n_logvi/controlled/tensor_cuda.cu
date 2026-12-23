// Controlled Tensor Core GEMM baseline.
//
// This is intentionally a small, mechanically specified teaching/control
// kernel rather than a cuBLAS competitor.  It fixes the CUDA-side contract for
// matching CuTe/Gluon implementations: FP16 row-major A/B, FP32 accumulator
// and output, CTA tile 32x16x16, 128 threads arranged as block(32, 4).

#include <torch/extension.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <climits>

namespace {

constexpr int kBM = 32;
constexpr int kBN = 16;
constexpr int kBK = 16;
constexpr int kTX = 32;
constexpr int kTY = 4;

static_assert(kTX * kTY == 128);
static_assert(kBM == 2 * 16);
static_assert(kBN == 2 * 8);

void check_matrix(const torch::Tensor &tensor, const char *name,
                  at::ScalarType dtype) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has an unexpected dtype");
  TORCH_CHECK(tensor.dim() == 2, name, " must be two-dimensional");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous row-major");
}

void check_inputs(const torch::Tensor &a, const torch::Tensor &b,
                  const torch::Tensor &out) {
  check_matrix(a, "a", at::kHalf);
  check_matrix(b, "b", at::kHalf);
  check_matrix(out, "out", at::kFloat);
  TORCH_CHECK(a.device() == b.device() && a.device() == out.device(),
              "a, b and out must be on the same CUDA device");
  TORCH_CHECK(a.size(1) == b.size(0), "expected a[M,K] and b[K,N]");
  TORCH_CHECK(out.size(0) == a.size(0) && out.size(1) == b.size(1),
              "out must have shape [M,N]");
  TORCH_CHECK(a.size(0) <= INT_MAX && a.size(1) <= INT_MAX &&
                  b.size(1) <= INT_MAX && a.numel() <= INT_MAX &&
                  b.numel() <= INT_MAX && out.numel() <= INT_MAX,
              "all dimensions and flat offsets must fit in signed int32");
}

__device__ __forceinline__ unsigned shared_address(const void *ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void load_a_x4(unsigned &a0, unsigned &a1,
                                          unsigned &a2, unsigned &a3,
                                          const __half *ptr) {
  const unsigned address = shared_address(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
               "{%0, %1, %2, %3}, [%4];"
               : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
               : "r"(address));
}

__device__ __forceinline__ void load_b_x2_trans(unsigned &b0, unsigned &b1,
                                                const __half *ptr) {
  const unsigned address = shared_address(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 "
               "{%0, %1}, [%2];"
               : "=r"(b0), "=r"(b1)
               : "r"(address));
}

__device__ __forceinline__ void
mma_m16n8k16(float &c0, float &c1, float &c2, float &c3, unsigned a0,
             unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void tensor_core_kernel(const __half *__restrict__ a,
                                   const __half *__restrict__ b,
                                   float *__restrict__ c, int m, int n, int k) {
  // Plain row-major shared layout is part of the controlled baseline.
  __shared__ __align__(16) __half a_tile[kBM][kBK];
  __shared__ __align__(16) __half b_tile[kBK][kBN];

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * kTX + lane;
  const int wm = warp / 2;
  const int wn = warp % 2;
  const int row0 = static_cast<int>(blockIdx.y) * kBM;
  const int col0 = static_cast<int>(blockIdx.x) * kBN;
  float c0 = 0.0f;
  float c1 = 0.0f;
  float c2 = 0.0f;
  float c3 = 0.0f;

  for (int k0 = 0; k0 < k; k0 += kBK) {
    // Flat cooperative copies.  Every thread receives four A and two B
    // scalar FP16 values for a 32x16x16 CTA tile.
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int p = tid + q * 128;
      const int ar = p / kBK;
      const int ak = p - ar * kBK;
      const int global_row = row0 + ar;
      const int global_k = k0 + ak;
      a_tile[ar][ak] = (global_row < m && global_k < k)
                           ? a[global_row * k + global_k]
                           : __float2half(0.0f);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int p = tid + q * 128;
      const int bk = p / kBN;
      const int bc = p - bk * kBN;
      const int global_k = k0 + bk;
      const int global_col = col0 + bc;
      b_tile[bk][bc] = (global_k < k && global_col < n)
                           ? b[global_k * n + global_col]
                           : __float2half(0.0f);
    }

    __syncthreads();

    // One warp owns a 16x8 C subtile.  ldmatrix's lane-address pattern is
    // fixed by the instruction fragment layout, not guessed from C indices.
    const int a_row = wm * 16 + lane % 16;
    const int a_col = (lane / 16) * 8;
    const int b_row = lane % 16;
    const int b_col = wn * 8;
    unsigned a0, a1, a2, a3, b0, b1;
    load_a_x4(a0, a1, a2, a3, &a_tile[a_row][a_col]);
    load_b_x2_trans(b0, b1, &b_tile[b_row][b_col]);
    mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

    // Do not overwrite this shared tile until all four warps have read it.
    __syncthreads();
  }

  // Register-to-C mapping defined for m16n8k16 on this instruction shape.
  const int group = lane / 4;
  const int two_cols = 2 * (lane % 4);
  const int out_row = row0 + wm * 16 + group;
  const int out_col = col0 + wn * 8 + two_cols;
  if (out_row < m && out_col < n)
    c[out_row * n + out_col] = c0;
  if (out_row < m && out_col + 1 < n)
    c[out_row * n + out_col + 1] = c1;
  if (out_row + 8 < m && out_col < n)
    c[(out_row + 8) * n + out_col] = c2;
  if (out_row + 8 < m && out_col + 1 < n)
    c[(out_row + 8) * n + out_col + 1] = c3;
}

} // namespace

// Mutates caller-preallocated out; no allocations belong on a timed path.
void launch(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
  check_inputs(a, b, out);
  c10::cuda::CUDAGuard guard(a.device());
  const int m = static_cast<int>(a.size(0));
  const int k = static_cast<int>(a.size(1));
  const int n = static_cast<int>(b.size(1));
  if (m == 0 || n == 0)
    return;

  const dim3 block(kTX, kTY);
  const dim3 grid((n + kBN - 1) / kBN, (m + kBM - 1) / kBM);
  tensor_core_kernel<<<grid, block, 0,
                       c10::cuda::getCurrentCUDAStream(a.get_device())>>>(
      reinterpret_cast<const __half *>(a.data_ptr<at::Half>()),
      reinterpret_cast<const __half *>(b.data_ptr<at::Half>()),
      out.data_ptr<float>(), m, n, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::dict resources() {
  cudaFuncAttributes attributes{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, tensor_core_kernel));
  pybind11::dict result;
  result["bm"] = kBM;
  result["bn"] = kBN;
  result["bk"] = kBK;
  result["tx"] = kTX;
  result["ty"] = kTY;
  result["warps"] = kTY;
  result["input_dtype"] = "float16";
  result["accumulator_dtype"] = "float32";
  result["output_dtype"] = "float32";
  result["shared_buffers"] = 1;
  result["async_copy_bytes"] = 0;
  result["num_regs"] = attributes.numRegs;
  result["shared_bytes"] = attributes.sharedSizeBytes;
  result["local_bytes"] = attributes.localSizeBytes;
  result["max_threads_per_block"] = attributes.maxThreadsPerBlock;
  return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launch", &launch, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("out"));
  m.def("resources", &resources);
}
