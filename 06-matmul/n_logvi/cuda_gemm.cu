// Лестница GEMM: SIMT -> shared/register tiling -> cp.async -> WMMA ->
// TMA/WGMMA. Hopper helpers адаптированы из ранее подготовленного учебного
// конспекта автора.
#include "hopper/tma_scalar_gemm.cuh"
#include "hopper/tma_wgmma_specialized.cuh"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <climits>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>
namespace wmma = nvcuda::wmma;

__global__ void naive(const float *__restrict__ A, const float *__restrict__ B,
                      float *__restrict__ C, int M, int N, int K) {
  int r = blockIdx.y * blockDim.y + threadIdx.y,
      c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < M && c < N) {
    float sum = 0;
    for (int k = 0; k < K; ++k)
      sum = fmaf(A[size_t(r) * K + k], B[size_t(k) * N + c], sum);
    C[size_t(r) * N + c] = sum;
  }
}

// Размеры определяют алгоритм, а не размеры входной матрицы.
// BM/BN: выход CTA; BK: шаг K; TM/TN: регистровый тайл одного потока.
struct SimtConfig {
  static constexpr int BM = 64, BN = 64, BK = 32, TM = 4, TN = 4, TX = 16,
                       TY = 16;
};
__device__ __forceinline__ void cp4(float *dst, const float *src, bool valid) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  int bytes = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(s),
               "l"(src), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void cp16(float *dst, const float *src) {
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src)
               : "memory");
}
// Swizzle групп по четыре float сохраняет 16-byte alignment cp.async.
template <int Width, bool Swizzle> __device__ int smcol(int row, int col) {
  if constexpr (Swizzle)
    return ((col / 4) ^ (row % (Width / 4))) * 4 + col % 4;
  return col;
}
template <int Stages, bool Async, bool Swizzle>
__device__ void
issue(const float *A, const float *B, int M, int N, int K, int row0, int col0,
      int k0, int s, float (&as)[Stages][64][32], float (&bs)[Stages][32][64]) {
  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  // В каждой итерации поток переносит один 16-byte pack. Хвост — по 4 байта.
  for (int pack = tid; pack < 64 * 32 / 4; pack += 256) {
    int row = pack / (32 / 4), col = pack % (32 / 4) * 4;
    int gr = row0 + row, gc = k0 + col;
    float *dst = &as[s][row][smcol<32, Swizzle>(row, col)];
    bool full = gr < M && gc + 3 < K && K % 4 == 0;
    if constexpr (Async) {
      if (full)
        cp16(dst, A + size_t(gr) * K + gc);
      else
        for (int j = 0; j < 4; ++j) {
          bool v = gr < M && gc + j < K;
          cp4(dst + j, v ? A + size_t(gr) * K + gc + j : A, v);
        }
    } else
      for (int j = 0; j < 4; ++j)
        dst[j] = (gr < M && gc + j < K) ? A[size_t(gr) * K + gc + j] : 0.f;
  }
  for (int pack = tid; pack < 32 * 64 / 4; pack += 256) {
    int row = pack / (64 / 4), col = pack % (64 / 4) * 4;
    int gr = k0 + row, gc = col0 + col;
    float *dst = &bs[s][row][smcol<64, Swizzle>(row, col)];
    bool full = gr < K && gc + 3 < N && N % 4 == 0;
    if constexpr (Async) {
      if (full)
        cp16(dst, B + size_t(gr) * N + gc);
      else
        for (int j = 0; j < 4; ++j) {
          bool v = gr < K && gc + j < N;
          cp4(dst + j, v ? B + size_t(gr) * N + gc + j : B, v);
        }
    } else
      for (int j = 0; j < 4; ++j)
        dst[j] = (gr < K && gc + j < N) ? B[size_t(gr) * N + gc + j] : 0.f;
  }
  if constexpr (Async)
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int Stages, bool Async, bool Swizzle>
__global__ void tiled(const float *__restrict__ A, const float *__restrict__ B,
                      float *__restrict__ C, int M, int N, int K) {
  using S = SimtConfig;
  __shared__ __align__(16) float as[Stages][S::BM][S::BK];
  __shared__ __align__(16) float bs[Stages][S::BK][S::BN];
  int tx = threadIdx.x, ty = threadIdx.y, row0 = blockIdx.y * S::BM,
      col0 = blockIdx.x * S::BN;
  float acc[S::TM][S::TN] = {};
  int tiles = (K + S::BK - 1) / S::BK;
  if (tiles)
    issue<Stages, Async, Swizzle>(A, B, M, N, K, row0, col0, 0, 0, as, bs);
  for (int tile = 0; tile < tiles; ++tile) {
    int s = tile % Stages;
    if constexpr (Async)
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if constexpr (Stages == 2) {
      if (tile + 1 < tiles)
        issue<Stages, Async, Swizzle>(A, B, M, N, K, row0, col0,
                                      (tile + 1) * S::BK, (tile + 1) % Stages,
                                      as, bs);
    }
#pragma unroll
    for (int k = 0; k < S::BK; ++k) {
      float ar[S::TM], br[S::TN];
#pragma unroll
      for (int i = 0; i < S::TM; ++i) {
        int r = ty * S::TM + i;
        ar[i] = as[s][r][smcol<S::BK, Swizzle>(r, k)];
      }
#pragma unroll
      for (int j = 0; j < S::TN; ++j) {
        int c = tx + j * S::TX;
        br[j] = bs[s][k][smcol<S::BN, Swizzle>(k, c)];
      }
#pragma unroll
      for (int i = 0; i < S::TM; ++i) {
#pragma unroll
        for (int j = 0; j < S::TN; ++j)
          acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
      }
    }
    if constexpr (Stages == 1) {
      __syncthreads();
      if (tile + 1 < tiles)
        issue<Stages, Async, Swizzle>(A, B, M, N, K, row0, col0,
                                      (tile + 1) * S::BK, 0, as, bs);
    }
    // В double buffering начало следующей итерации защищает повторное
    // использование.
  }
#pragma unroll
  for (int i = 0; i < S::TM; ++i) {
    int r = row0 + ty * S::TM + i;
#pragma unroll
    for (int j = 0; j < S::TN; ++j) {
      int c = col0 + tx + j * S::TX;
      if (r < M && c < N)
        C[size_t(r) * N + c] = acc[i][j];
    }
  }
}
// Простой shared baseline, один output/thread.
__global__ void shared16(const float *A, const float *B, float *C, int M, int N,
                         int K) {
  __shared__ float as[16][16], bs[16][16];
  int x = threadIdx.x, y = threadIdx.y, r = blockIdx.y * 16 + y,
      c = blockIdx.x * 16 + x;
  float acc = 0;
  for (int k0 = 0; k0 < K; k0 += 16) {
    as[y][x] = (r < M && k0 + x < K) ? A[size_t(r) * K + k0 + x] : 0;
    bs[y][x] = (k0 + y < K && c < N) ? B[size_t(k0 + y) * N + c] : 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k)
      acc = fmaf(as[y][k], bs[k][x], acc);
    __syncthreads();
  }
  if (r < M && c < N)
    C[size_t(r) * N + c] = acc;
}
// Четыре варпа совместно загружают CTA-тайл32x32; каждый считает WMMA16x16.
__global__ void wmma_shared(const __half *A, const __half *B, float *C, int M,
                            int N, int K) {
  __shared__ __align__(32) __half as[32][16], bs[16][32];
  __shared__ __align__(32) float cs[4][16][16];
  int tid = threadIdx.x, warp = tid / 32, r0 = blockIdx.y * 32,
      c0 = blockIdx.x * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  for (int k0 = 0; k0 < K; k0 += 16) {
    for (int p = tid; p < 32 * 16; p += 128) {
      int r = p / 16, k = p % 16;
      as[r][k] = (r0 + r < M && k0 + k < K) ? A[size_t(r0 + r) * K + k0 + k]
                                            : __float2half(0);
    }
    for (int p = tid; p < 16 * 32; p += 128) {
      int k = p / 32, c = p % 32;
      bs[k][c] = (k0 + k < K && c0 + c < N) ? B[size_t(k0 + k) * N + c0 + c]
                                            : __float2half(0);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
    wmma::load_matrix_sync(af, &as[(warp / 2) * 16][0], 16);
    wmma::load_matrix_sync(bf, &bs[0][(warp % 2) * 16], 32);
    wmma::mma_sync(acc, af, bf, acc);
    __syncthreads();
  }
  wmma::store_matrix_sync(&cs[warp][0][0], acc, 16, wmma::mem_row_major);
  __syncwarp();
  for (int p = tid % 32; p < 256; p += 32) {
    int r = r0 + (warp / 2) * 16 + p / 16, c = c0 + (warp % 2) * 16 + p % 16;
    if (r < M && c < N)
      C[size_t(r) * N + c] = cs[warp][p / 16][p % 16];
  }
}

void check(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.device() == b.device(),
              "same CUDA device required");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0),
              "A[M,K], B[K,N] required");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "contiguous required");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "same input dtype");
}
torch::Tensor gemm(torch::Tensor a, torch::Tensor b, int variant = 0) {
  check(a, b);
  TORCH_CHECK(variant >= 0 && variant <= 9, "variant must be 0..9");
  TORCH_CHECK(a.size(0) < INT_MAX && a.size(1) < INT_MAX && b.size(1) < INT_MAX,
              "dimensions must fit Int32");
  c10::cuda::CUDAGuard guard(a.device());
  int M = a.size(0), K = a.size(1), N = b.size(1);
  auto c = torch::empty({M, N}, a.options().dtype(torch::kFloat32));
  if (!M || !N)
    return c;
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (variant < 7) {
    TORCH_CHECK(a.scalar_type() == torch::kFloat32,
                "SIMT/TMA scalar requires FP32");
    const float *A = a.data_ptr<float>();
    const float *B = b.data_ptr<float>();
    float *C = c.data_ptr<float>();
    dim3 small((N + 15) / 16, (M + 15) / 16),
        large((N + 63) / 64, (M + 63) / 64), threads(16, 16);
    if (variant == 0)
      naive<<<small, threads, 0, stream>>>(A, B, C, M, N, K);
    else if (variant == 1)
      shared16<<<small, threads, 0, stream>>>(A, B, C, M, N, K);
    else if (variant == 2)
      tiled<1, false, false><<<large, threads, 0, stream>>>(A, B, C, M, N, K);
    else if (variant == 3)
      tiled<1, true, false><<<large, threads, 0, stream>>>(A, B, C, M, N, K);
    else if (variant == 4)
      tiled<2, true, false><<<large, threads, 0, stream>>>(A, B, C, M, N, K);
    else if (variant == 5)
      tiled<2, true, true><<<large, threads, 0, stream>>>(A, B, C, M, N, K);
    else if (variant == 6)
      tma_scalar_lesson::launch(a.data_ptr<float>(), b.data_ptr<float>(), C, M,
                                N, K, 16, 16, 32, stream);
  } else {
    TORCH_CHECK(a.scalar_type() == torch::kFloat16,
                "Tensor Core variants require FP16");
    auto A = reinterpret_cast<__half *>(a.data_ptr<at::Half>());
    auto B = reinterpret_cast<__half *>(b.data_ptr<at::Half>());
    if (variant == 7)
      wmma_shared<<<dim3((N + 31) / 32, (M + 31) / 32), 128, 0, stream>>>(
          A, B, c.data_ptr<float>(), M, N, K);
    else if (variant == 8)
      tma_wgmma_gemm_lesson::launch(A, B, c.data_ptr<float>(), M, N, K, K, N, N,
                                    stream);
    else if (variant == 9)
      tma_wgmma_specialized_lesson::launch(A, B, c.data_ptr<float>(), M, N, K,
                                           K, N, N, stream);
    else
      TORCH_CHECK(false, "variant must be 0..9");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm", &gemm, pybind11::arg("a"), pybind11::arg("b"),
        pybind11::arg("variant") = 0);
}
