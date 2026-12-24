// Hopper-only matched TMA + WGMMA GEMM prototype.
//
// Contract:
//   A[M,K], B[K,N]: FP16 row-major with actual leading dimensions lda/ldb;
//   C[M,N]: caller-preallocated FP32 row-major with leading dimension ldc.
//   M/N/K are runtime int32 logical extents. A/B TMA maps retain those logical
//   extents; tiled TMA zero-fills an edge tile's OOB floating inputs.  lda/ldb
//   must be multiples of eight FP16 elements (a 16-byte source row stride).
//
// Build requirement, deliberately explicit: this raw CUDA source uses the
// installed TileLang-bundled CUTLASS headers solely for the authoritative
// canonical SM90 swizzled-layout -> GMMA-descriptor construction:
//   -I .../site-packages/tilelang/3rdparty/cutlass/include
// Compile with a Hopper feature target, e.g. nvcc -arch=sm_90a.  Do not replace
// the descriptor helpers below with guessed raw descriptor bit fields.
//
// No pybind binding belongs here yet. A later wrapper must validate tensors and
// call launch() on their current CUDA stream; allocation/preparation is outside
// the timed path.

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>

#include <cstdint>
#include <climits>
#include <limits>
#include <stdexcept>

namespace advanced_tma_wgmma {

constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 64;
constexpr int kInstructionK = 16;
constexpr int kStages = 2;
constexpr int kThreads = 128;
constexpr int kElementBytes = sizeof(__half);
constexpr int kTileBytes = kBM * kBK * kElementBytes;  // 8192 B
constexpr int kTransactionBytes = 2 * kTileBytes;      // A + B = 16384 B

static_assert(kBK == 4 * kInstructionK);
static_assert(kTileBytes % 128 == 0);

using ALayout = decltype(cute::tile_to_shape(
    cute::SM90::GMMA::Layout_K_SW128_Atom<__half>{},
    cute::make_shape(cute::Int<kBM>{}, cute::Int<kBK>{})));
using BLayout = decltype(cute::tile_to_shape(
    cute::SM90::GMMA::Layout_MN_SW128_Atom<__half>{},
    cute::make_shape(cute::Int<kBN>{}, cute::Int<kBK>{})));
using Wgmma = cute::SM90::GMMA::MMA_64x64x16_F32F16F16_SS<
    cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::MN>;

// CUDA's tensor-map descriptor is opaque. These maps use logical extents and
// a 64x64 tile box; CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE means TMA supplies zero
// for floating elements beyond logical bounds (CUDA Programming Guide TMA
// example).  The TMA 128B swizzle corresponds to CUTLASS's
// Swizzle<3,4,3>/Layout_*_SW128_Atom canonical layouts above.
inline CUtensorMap make_map(const __half* matrix, int rows, int cols, int ld) {
  if (!matrix || rows <= 0 || cols <= 0 || ld < cols || ld % 8 != 0 ||
      (reinterpret_cast<uintptr_t>(matrix) & 15u) != 0) {
    throw std::invalid_argument("FP16 TMA matrix dimensions/stride/alignment");
  }
  constexpr unsigned kRank = 2;
  const cuuint64_t dims[kRank] = {static_cast<cuuint64_t>(cols),
                                  static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[kRank - 1] = {
      static_cast<cuuint64_t>(ld) * sizeof(__half)};
  const cuuint32_t box[kRank] = {kBK, kBM};
  const cuuint32_t element_strides[kRank] = {1, 1};
  alignas(128) CUtensorMap map{};
  const CUresult result = cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, kRank,
      const_cast<__half*>(matrix), dims, strides, box, element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (result != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(result, &text);
    throw std::runtime_error(text ? text : "cuTensorMapEncodeTiled failed");
  }
  return map;
}

__device__ __forceinline__ unsigned smem_address(const void* ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void tma_load_2d(__half* destination,
                                             const CUtensorMap* map,
                                             int coordinate_0,
                                             int coordinate_1,
                                             unsigned barrier) {
  const unsigned dst = smem_address(destination);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];"
      :: "r"(dst), "l"(map), "r"(coordinate_0), "r"(coordinate_1),
         "r"(barrier)
      : "memory");
}

__device__ __forceinline__ void mbarrier_init(unsigned barrier) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier)
               : "memory");
}

__device__ __forceinline__ void mbarrier_expect(unsigned barrier) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
               :: "r"(barrier), "r"(kTransactionBytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_wait(unsigned barrier, unsigned phase) {
  asm volatile("{\n .reg .pred done;\n wait_tma:\n"
               "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
               "@!done bra wait_tma;\n }"
               :: "r"(barrier), "r"(phase)
               : "memory");
}

template <int KTile>
__device__ __forceinline__ uint64_t make_a_descriptor(__half* shared_base) {
  static_assert(0 <= KTile && KTile < 4);
  auto whole = cute::make_tensor(cute::make_smem_ptr<__half>(shared_base), ALayout{});
  auto slice = cute::local_tile(
      whole, cute::make_shape(cute::Int<kBM>{}, cute::Int<kInstructionK>{}),
      cute::make_coord(cute::Int<0>{}, cute::Int<KTile>{}));
  return cute::SM90::GMMA::make_gmma_desc<cute::SM90::GMMA::Major::K>(slice);
}

template <int KTile>
__device__ __forceinline__ uint64_t make_b_descriptor(__half* shared_base) {
  static_assert(0 <= KTile && KTile < 4);
  auto whole = cute::make_tensor(cute::make_smem_ptr<__half>(shared_base), BLayout{});
  auto slice = cute::local_tile(
      whole, cute::make_shape(cute::Int<kBN>{}, cute::Int<kInstructionK>{}),
      cute::make_coord(cute::Int<0>{}, cute::Int<KTile>{}));
  return cute::SM90::GMMA::make_gmma_desc<cute::SM90::GMMA::Major::MN>(slice);
}

__device__ __forceinline__ void wgmma_four_k16(__half* a, __half* b,
                                                float (&acc)[32]) {
  // CUTLASS's SM90 WGMMA wrapper owns the PTX operand constraints. It emits
  // m64n64k16.f32.f16.f16; the canonical layout constructors above own LBO,
  // SBO, layout type and base-offset construction.  All 128 CTA threads call
  // this warpgroup-uniformly.
  // These compiler operand fences are distinct from the WGMMA PTX fence in
  // warpgroup_arrive(). They keep ordinary C++ register accesses to acc from
  // being moved across the asynchronous WGMMA dependency interval.
#pragma unroll
  for (int i = 0; i < 32; ++i) cute::warpgroup_fence_operand(acc[i]);
  cute::warpgroup_arrive();
  Wgmma::fma(make_a_descriptor<0>(a), make_b_descriptor<0>(b),
             acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
             acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
             acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23],
             acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31],
             cute::SM90::GMMA::ScaleOut::One);
  Wgmma::fma(make_a_descriptor<1>(a), make_b_descriptor<1>(b),
             acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
             acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
             acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23],
             acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31],
             cute::SM90::GMMA::ScaleOut::One);
  Wgmma::fma(make_a_descriptor<2>(a), make_b_descriptor<2>(b),
             acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
             acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
             acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23],
             acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31],
             cute::SM90::GMMA::ScaleOut::One);
  Wgmma::fma(make_a_descriptor<3>(a), make_b_descriptor<3>(b),
             acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
             acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
             acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23],
             acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31],
             cute::SM90::GMMA::ScaleOut::One);
  cute::warpgroup_commit_batch();
  cute::warpgroup_wait<0>();
#pragma unroll
  for (int i = 0; i < 32; ++i) cute::warpgroup_fence_operand(acc[i]);
}

__global__ void gemm_kernel(const __grid_constant__ CUtensorMap map_a,
                            const __grid_constant__ CUtensorMap map_b,
                            float* __restrict__ c, int m, int n, int k, int ldc) {
  // Raw storage has no C++ row-major interpretation: ALayout/BLayout below
  // describe the physical 128B-swizzled addresses used consistently by TMA and
  // WGMMA. Each stage begins 8192 B later, hence remains 128-B aligned.
  __shared__ __align__(128) __half a_storage[kStages][kBM * kBK];
  __shared__ __align__(128) __half b_storage[kStages][kBN * kBK];
  __shared__ __align__(8) unsigned long long ready[kStages];

  const int tid = threadIdx.x;
  const int row0 = static_cast<int>(blockIdx.y) * kBM;
  const int col0 = static_cast<int>(blockIdx.x) * kBN;
  unsigned barriers[kStages];
  unsigned phases[kStages] = {0, 0};
  for (int s = 0; s < kStages; ++s) {
    barriers[s] = smem_address(&ready[s]);
    if (tid == 0) mbarrier_init(barriers[s]);
  }
  // The completion barrier is local to this CTA and accessed through the
  // generic proxy. No remote cluster-initialization release is needed.
  __syncthreads();

  if (k == 0) return;  // host launch handles this path with cudaMemset2DAsync.
  float acc[32] = {};
  int current = 0;
  if (tid == 0) {
    mbarrier_expect(barriers[current]);
    tma_load_2d(a_storage[current], &map_a, 0, row0, barriers[current]);
    tma_load_2d(b_storage[current], &map_b, col0, 0, barriers[current]);
  }

  for (int k0 = 0; k0 < k; k0 += kBK) {
    mbarrier_wait(barriers[current], phases[current]);
    phases[current] ^= 1;
    // Every thread completed the preceding WGMMA/wait before the alternate
    // stage is reused. This CTA barrier protects shared-buffer reuse.
    __syncthreads();

    const int next = current ^ 1;
    if (tid == 0 && k0 + kBK < k) {
      mbarrier_expect(barriers[next]);
      tma_load_2d(a_storage[next], &map_a, k0 + kBK, row0, barriers[next]);
      tma_load_2d(b_storage[next], &map_b, col0, k0 + kBK, barriers[next]);
    }
    // Next-buffer TMA was issued before computation of current. It may
    // overlap these four WGMMA instructions; wait<0> protects acc/C reuse.
    wgmma_four_k16(a_storage[current], b_storage[current], acc);
    current = next;
  }

  // Mapping defined by m64n64k16 F32 accumulator registers; unchanged across
  // the four K16 operations. This is the mapping used in local legacy code.
  const int warp = tid / 32;
  const int lane = tid % 32;
  for (int reg = 0; reg < 32; ++reg) {
    const int row = row0 + warp * 16 + lane / 4 + 8 * ((reg / 2) % 2);
    const int col = col0 + 2 * (lane % 4) + (reg % 2) + 8 * (reg / 4);
    // prepare() bounds all flat offsets by INT_MAX, matching the Int32
    // address-index arithmetic of the explicit DSL implementations.
    if (row < m && col < n) c[row * ldc + col] = acc[reg];
  }
}

inline void check(cudaError_t status, const char* label) {
  if (status != cudaSuccess) throw std::runtime_error(label);
}

struct PreparedMaps {
  CUtensorMap map_a{};
  CUtensorMap map_b{};
  int m = 0, n = 0, k = 0, lda = 0, ldb = 0, ldc = 0;
  dim3 grid{};
};

struct ByteSpan {
  uintptr_t begin = 0;
  uintptr_t end = 0;
};

inline ByteSpan checked_span(const void* ptr, int rows, int ld, size_t element_bytes) {
  if (rows == 0) return {};
  const uint64_t elements = static_cast<uint64_t>(rows) * ld;
  if (elements > std::numeric_limits<uintptr_t>::max() / element_bytes) {
    throw std::invalid_argument("matrix byte span overflow");
  }
  const uintptr_t begin = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t bytes = static_cast<uintptr_t>(elements * element_bytes);
  if (begin > std::numeric_limits<uintptr_t>::max() - bytes) {
    throw std::invalid_argument("matrix address-span overflow");
  }
  return {begin, begin + bytes};
}

inline bool overlaps(ByteSpan lhs, ByteSpan rhs) {
  return lhs.begin != lhs.end && rhs.begin != rhs.end &&
         lhs.begin < rhs.end && rhs.begin < lhs.end;
}

inline void check_launch_contract(const __half* a, const __half* b,
                                  const float* c, int m, int n, int k,
                                  int lda, int ldb, int ldc) {
  if (m < 0 || n < 0 || k < 0 || lda < k || ldb < n || ldc < n ||
      (m && k && !a) || (k && n && !b) || (m && n && !c)) {
    throw std::invalid_argument("invalid logical extents, pointers, or leading dimensions");
  }
  // C is written with scalar FP32 stores, not a vector/WMMA store. The shared
  // advanced contract nevertheless uses a 16-B output base alignment, matching
  // A/B TMA bases and the other advanced wrappers; no 32-B requirement exists.
  if ((m && n) && (reinterpret_cast<uintptr_t>(c) & 15u) != 0) {
    throw std::invalid_argument("FP32 output base must be 16-byte aligned");
  }
  if (k && (lda % 8 || ldb % 8)) {
    throw std::invalid_argument("FP16 TMA lda/ldb must be multiples of 8 elements");
  }
  const auto fits_i32 = [](int rows, int ld) {
    return static_cast<int64_t>(rows) * ld <= INT_MAX;
  };
  if (!fits_i32(m, lda) || !fits_i32(k, ldb) || !fits_i32(m, ldc)) {
    throw std::invalid_argument("flat matrix offsets must fit signed int32");
  }
  const ByteSpan span_a = checked_span(a, m, lda, sizeof(__half));
  const ByteSpan span_b = checked_span(b, k, ldb, sizeof(__half));
  const ByteSpan span_c = checked_span(c, m, ldc, sizeof(float));
  // A and B are read-only, so they may be views into the same allocation.  C
  // is writable and must not overlap either input's conservative byte span.
  if (overlaps(span_a, span_c) || overlaps(span_b, span_c)) {
    throw std::invalid_argument("C byte span must not overlap A or B");
  }
}

// Build opaque TMA maps and geometry once, before capture/timing. The prepared
// object is valid only while A/B allocations and their logical shape/strides
// remain unchanged, and it must be launched on the same current CUDA device.
inline PreparedMaps prepare(const __half* a, const __half* b, float* c,
                            int m, int n, int k, int lda, int ldb, int ldc) {
  check_launch_contract(a, b, c, m, n, k, lda, ldb, ldc);
  PreparedMaps prepared{};
  prepared.m = m;
  prepared.n = n;
  prepared.k = k;
  prepared.lda = lda;
  prepared.ldb = ldb;
  prepared.ldc = ldc;
  if (m == 0 || n == 0) return prepared;

  int device = 0;
  cudaDeviceProp property{};
  cudaFuncAttributes attributes{};
  check(cudaGetDevice(&device), "cudaGetDevice");
  check(cudaGetDeviceProperties(&property, device), "cudaGetDeviceProperties");
  if (property.major != 9 || property.minor != 0) {
    throw std::runtime_error("requires Hopper SM90a kernel build and an SM90 device");
  }
  check(cudaFuncGetAttributes(&attributes, gemm_kernel), "cudaFuncGetAttributes");
  if (kThreads > property.maxThreadsPerBlock ||
      kThreads > property.maxThreadsDim[0] ||
      kThreads > attributes.maxThreadsPerBlock ||
      attributes.sharedSizeBytes > property.sharedMemPerBlock) {
    throw std::runtime_error("kernel resource limit");
  }

  const uint64_t gx = (static_cast<uint64_t>(n) + kBN - 1) / kBN;
  const uint64_t gy = (static_cast<uint64_t>(m) + kBM - 1) / kBM;
  if (gx > static_cast<uint64_t>(property.maxGridSize[0]) ||
      gy > static_cast<uint64_t>(property.maxGridSize[1]) ||
      gx > std::numeric_limits<unsigned>::max() ||
      gy > std::numeric_limits<unsigned>::max()) {
    throw std::invalid_argument("grid dimension limit");
  }
  prepared.grid = dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), 1);
  if (k != 0) {
    prepared.map_a = make_map(a, m, k, lda);
    prepared.map_b = make_map(b, k, n, ldb);
  }
  return prepared;
}

// Timed/captured path: no allocation, tensor-map construction, device-property
// lookup, or synchronization. Caller has already called prepare().
inline void launch_prepared(const PreparedMaps& prepared, float* c,
                            cudaStream_t stream) {
  if (prepared.m == 0 || prepared.n == 0) return;
  if (!c || (reinterpret_cast<uintptr_t>(c) & 15u) != 0) {
    throw std::invalid_argument("FP32 output base must be 16-byte aligned");
  }
  if (prepared.k == 0) {
    check(cudaMemset2DAsync(c, static_cast<size_t>(prepared.ldc) * sizeof(float), 0,
                            static_cast<size_t>(prepared.n) * sizeof(float),
                            prepared.m, stream),
          "zero-K C memset");
    return;
  }
  gemm_kernel<<<prepared.grid, dim3(kThreads), 0, stream>>>(
      prepared.map_a, prepared.map_b, c, prepared.m, prepared.n, prepared.k,
      prepared.ldc);
  check(cudaGetLastError(), "TMA/WGMMA GEMM launch");
}

// Convenience path, explicitly not for a timing loop: it prepares maps then
// launches once. Benchmark bindings should retain PreparedMaps and call only
// launch_prepared() inside capture/replay.
inline void launch(const __half* a, const __half* b, float* c,
                   int m, int n, int k, int lda, int ldb, int ldc,
                   cudaStream_t stream) {
  const PreparedMaps prepared = prepare(a, b, c, m, n, k, lda, ldb, ldc);
  launch_prepared(prepared, c, stream);
}

}  // namespace advanced_tma_wgmma
