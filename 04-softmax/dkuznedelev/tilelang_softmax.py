import torch
import tilelang
import tilelang.language as T

from common.run import _do_bench


@tilelang.jit
def softmax_kernel_(rows, cols, block_size, threads, dtype, vectorized=True):
    """Compile for contiguous, 32-byte-aligned input and output buffers."""
    if threads not in (32, 64, 128, 256) or block_size < threads or block_size & (block_size - 1):
        raise ValueError("Use a power-of-two block size >= threads, with 32, 64, 128 or 256 threads")
    has_tail = cols % block_size != 0
    copy_width = None if vectorized and not has_tail else 1
    log2e = 1.44269504

    # Adapted from TileLang's examples/online_softmax/online_softmax.py.
    @T.prim_func
    def softmax_kernel(X: T.Tensor((rows, cols), dtype), Y: T.Tensor((rows, cols), dtype)):
        with T.Kernel(rows, threads=threads) as row:
            values = T.alloc_fragment((block_size,), dtype)
            weights = T.alloc_fragment((block_size,), "float32")
            tile_max = T.alloc_fragment((1,), dtype)
            tile_sum = T.alloc_fragment((1,), "float32")
            row_max = T.alloc_fragment((1,), "float32")
            row_sum = T.alloc_fragment((1,), "float32")
            T.fill(row_max, -T.infinity("float32"))
            T.clear(row_sum)

            # Keep the normalizer relative to the running max instead of storing
            # an absolute log-sum-exp, which loses precision for large logits.
            for tile in T.serial(T.ceildiv(cols, block_size)):
                start = tile * block_size
                T.copy(X[row, start : start + block_size], values, coalesced_width=copy_width)
                if has_tail:
                    for i in T.Parallel(block_size):
                        if start + i >= cols:
                            values[i] = -T.infinity(dtype)
                T.reduce_max(values, tile_max, dim=0)
                new_max = T.max(row_max[0], T.cast(tile_max[0], "float32"))
                # An all -inf prefix contributes zero, not exp(-inf - -inf).
                shift = T.if_then_else(new_max == -T.infinity("float32"), 0.0, new_max)
                for i in T.Parallel(block_size):
                    weights[i] = T.exp2((T.cast(values[i], "float32") - shift) * log2e)
                T.reduce_sum(weights, tile_sum, dim=0)
                row_sum[0] = row_sum[0] * T.exp2((row_max[0] - shift) * log2e) + tile_sum[0]
                row_max[0] = new_max

            inv_sum = 1.0 / row_sum[0]
            for tile in T.serial(T.ceildiv(cols, block_size)):
                start = tile * block_size
                T.copy(X[row, start : start + block_size], values, coalesced_width=copy_width)
                for i in T.Parallel(block_size):
                    values[i] = T.exp2((T.cast(values[i], "float32") - row_max[0]) * log2e) * inv_sum
                T.copy(values, Y[row, start : start + block_size], coalesced_width=copy_width)

    return softmax_kernel


@tilelang.jit
def _softmax_resident(rows, cols, rows_per_cta, threads_per_row, vec, dtype):
    """Give each thread group its own row and keep the weights in registers."""
    shape = (rows_per_cta, cols)
    layout = T.Fragment(
        shape,
        forward_fn=lambda r, c: (
            r * threads_per_row + c // vec % threads_per_row,
            c // (vec * threads_per_row) * vec + c % vec,
        ),
    )

    @T.prim_func
    def kernel(X: T.Tensor((rows, cols), dtype), Y: T.Tensor((rows, cols), dtype)):
        with T.Kernel(T.ceildiv(rows, rows_per_cta), threads=rows_per_cta * threads_per_row) as block:
            x = T.alloc_fragment(shape, dtype)
            w = T.alloc_fragment(shape, "float32")
            maximum = T.alloc_fragment((rows_per_cta,), dtype)
            denom = T.alloc_fragment((rows_per_cta,), "float32")
            T.annotate_layout({x: layout, w: layout})
            start = block * rows_per_cta
            T.copy(X[start : start + rows_per_cta, :], x, coalesced_width=vec)
            T.reduce_max(x, maximum, dim=1)
            for i, j in T.Parallel(rows_per_cta, cols):
                w[i, j] = T.exp2((T.cast(x[i, j], "float32") - T.cast(maximum[i], "float32")) * 1.44269504)
            T.reduce_sum(w, denom, dim=1)
            for i, j in T.Parallel(rows_per_cta, cols):
                x[i, j] = w[i, j] * (1.0 / denom[i])
            T.copy(x, Y[start : start + rows_per_cta, :], coalesced_width=vec)

    return kernel


@tilelang.jit
def softmax_staged(rows, cols, warps, tile):
    """One HBM read for rows that fit in a B300 CTA's shared memory."""
    if cols not in (32768, 65536) or warps not in (4, 8) or tile not in (512, 1024):
        raise ValueError("Unsupported shared-memory softmax configuration")
    dtype = "bfloat16"
    shard = cols // warps
    vec = 8  # 128-bit BF16 copies
    log2e = 1.44269504
    values_layout = T.Fragment(
        (warps, tile),
        forward_fn=lambda i, j: (
            i * 32 + j // vec % 32, j // (32 * vec) * vec + j % vec,
        ),
    )
    lanes_layout = T.Fragment((warps, 32), forward_fn=lambda i, j: (i * 32 + j, 0))
    warp_layout = T.Fragment(
        (warps,), forward_thread_fn=lambda i, replica: i * 32 + replica,
        replicate=32, forward_index_fn=lambda i: 0,
    )

    @T.prim_func
    def kernel(X: T.Tensor((rows, cols), dtype), Y: T.Tensor((rows, cols), dtype)):
        with T.Kernel(rows, threads=32 * warps) as row:
            staged = T.alloc_shared((cols,), dtype)
            v = T.alloc_fragment((warps, tile), dtype)
            w = T.alloc_fragment((warps, tile), "float32")
            tile_max = T.alloc_fragment((warps,), dtype)
            tile_sum = T.alloc_fragment((warps,), "float32")
            warp_max = T.alloc_fragment((warps,), "float32")
            warp_sum = T.alloc_fragment((warps,), "float32")
            next_max = T.alloc_fragment((warps,), "float32")
            peer_max = T.alloc_fragment((warps, 32), "float32")
            peer_sum = T.alloc_fragment((warps, 32), "float32")
            row_max = T.alloc_fragment((warps,), "float32")
            row_sum = T.alloc_fragment((warps,), "float32")
            maxima = T.alloc_shared((warps,), "float32", scope="shared")
            sums = T.alloc_shared((warps,), "float32", scope="shared")
            T.annotate_layout({
                v: values_layout, w: values_layout, peer_max: lanes_layout, peer_sum: lanes_layout,
                tile_max: warp_layout, tile_sum: warp_layout, warp_max: warp_layout,
                warp_sum: warp_layout, next_max: warp_layout, row_max: warp_layout, row_sum: warp_layout,
            })

            T.async_copy(X[row, :], staged, coalesced_width=vec)
            T.ptx_wait_group(0)
            T.fill(warp_max, -T.infinity("float32"))
            T.clear(warp_sum)

            # Each warp independently computes statistics for its contiguous shard.
            for k in T.serial(shard // tile):
                for i, j in T.Parallel(warps, tile):
                    v[i, j] = staged[i * shard + k * tile + j]
                T.reduce_max(v, tile_max, dim=1)
                for i in T.Parallel(warps):
                    next_max[i] = T.max(warp_max[i], T.cast(tile_max[i], "float32"))
                for i, j in T.Parallel(warps, tile):
                    shift = T.if_then_else(next_max[i] == -T.infinity("float32"), 0.0, next_max[i])
                    w[i, j] = T.exp2((T.cast(v[i, j], "float32") - shift) * log2e)
                T.reduce_sum(w, tile_sum, dim=1)
                for i in T.Parallel(warps):
                    shift = T.if_then_else(next_max[i] == -T.infinity("float32"), 0.0, next_max[i])
                    warp_sum[i] = warp_sum[i] * T.exp2((warp_max[i] - shift) * log2e) + tile_sum[i]
                    warp_max[i] = next_max[i]

            # Exchange only the statistics, then merge locally in every warp.
            for i in T.Parallel(warps):
                maxima[i] = warp_max[i]
                sums[i] = warp_sum[i]
            for i, j in T.Parallel(warps, 32):
                peer_max[i, j] = T.if_then_else(j < warps, maxima[j], -T.infinity("float32"))
                peer_sum[i, j] = T.if_then_else(j < warps, sums[j], 0.0)
            T.reduce_max(peer_max, row_max, dim=1)
            for i, j in T.Parallel(warps, 32):
                peer_sum[i, j] = peer_sum[i, j] * T.exp2((peer_max[i, j] - row_max[i]) * log2e)
            T.reduce_sum(peer_sum, row_sum, dim=1)

            for k in T.serial(shard // tile):
                for i, j in T.Parallel(warps, tile):
                    v[i, j] = staged[i * shard + k * tile + j]
                for i, j in T.Parallel(warps, tile):
                    v[i, j] = T.exp2((T.cast(v[i, j], "float32") - row_max[i]) * log2e) * (1.0 / row_sum[i])
                for i, j in T.Parallel(warps, tile):
                    Y[row, i * shard + k * tile + j] = v[i, j]

    return kernel


# TileLang owns the buffers, loop layout, launch and barriers. CUDA helpers
# supply the DSM store and the small, warp-local merge of partial statistics.
_CUDA_HELPERS = r"""
__device__ __forceinline__ float wide_exp_weight(float delta) {
  // Bias EX2 before rescaling in FP32: unshifted EX2.FTZ would drop some
  // weights large enough to lead to a representable BF16 subnormal.
  float x = __fmaf_rn(delta, 1.4426950408889634f, 16.f);
  float weight;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(weight) : "f"(x));
  return weight * 0x1p-16f;
}

__device__ __forceinline__ void wide_send_pair(const void* dest, const void* bar,
                                              int peer, float m, float s) {
  unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dest));
  unsigned b = static_cast<unsigned>(__cvta_generic_to_shared(bar));
  unsigned long long packed =
      (static_cast<unsigned long long>(__float_as_uint(s)) << 32) | __float_as_uint(m);
  asm volatile("{ .reg .b32 rd, rb;\n\t"
               "mapa.shared::cluster.u32 rd, %0, %2;\n\t"
               "mapa.shared::cluster.u32 rb, %1, %2;\n\t"
               "st.async.shared::cluster.mbarrier::complete_tx::bytes.u64 [rd], %3, [rb]; }"
               :: "r"(d), "r"(b), "r"(peer), "l"(packed) : "memory");
}

template<int Pairs>
__device__ __forceinline__ float wide_merge_pairs(const float* pairs, float local_max) {
  constexpr int lanes = Pairs < 32 ? Pairs : 32;
  constexpr int per_lane = Pairs / lanes;
  unsigned lane = threadIdx.x % lanes;
  float2 local[per_lane];
  float row_max = -__int_as_float(0x7f800000);
  #pragma unroll
  for (int j = 0; j < per_lane; ++j) {
    local[j] = reinterpret_cast<const float2*>(pairs)[lane + j * lanes];
    row_max = fmaxf(row_max, local[j].x);
  }
  #pragma unroll
  for (int delta = lanes / 2; delta > 0; delta >>= 1)
    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, delta));
  float denom = 0.f;
  #pragma unroll
  for (int j = 0; j < per_lane; ++j)
    denom += local[j].y * exp2f((local[j].x - row_max) * 1.4426950408889634f);
  #pragma unroll
  for (int delta = lanes / 2; delta > 0; delta >>= 1)
    denom += __shfl_xor_sync(0xffffffff, denom, delta);
  float inv_denom;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_denom) : "f"(denom));
  return exp2f((local_max - row_max) * 1.4426950408889634f) * inv_denom;
}
"""


@tilelang.jit(execution_backend="tvm_ffi")
def _cluster_kernel(rows, cols, peers, threads):
    dtype = "bfloat16"
    vec = 8
    warps = threads // 32
    tile = cols // peers
    chunk = tile // warps
    pairs_count = peers * warps
    chunk_layout = T.Fragment(
        (warps, chunk),
        forward_fn=lambda i, j: (i * 32 + j // vec % 32, j // (32 * vec) * vec + j % vec),
    )
    lane_layout = T.Fragment((warps, 32), forward_fn=lambda i, j: (i * 32 + j, 0))

    @T.prim_func
    def kernel(x: T.Tensor((rows, cols), dtype), out: T.Tensor((rows, cols), dtype)):
        with T.ClusterKernel(peers * rows, cluster_dims=peers, threads=threads, prelude=_CUDA_HELPERS) as block:
            rank = block % peers
            row = block // peers
            v = T.alloc_fragment((warps, chunk), dtype)
            w = T.alloc_fragment((warps, chunk), "float32")
            local_max = T.alloc_fragment((warps,), dtype)
            local_sum = T.alloc_fragment((warps,), "float32")
            pm = T.alloc_fragment((warps, 32), "float32")
            ps = T.alloc_fragment((warps, 32), "float32")
            scale = T.alloc_fragment((warps, 32), "float32")
            pairs = T.alloc_shared((2 * pairs_count,), "float32", scope="shared")
            barrier = T.alloc_barrier(1)
            t = T.get_thread_binding()
            start = rank * tile
            T.annotate_layout({v: chunk_layout, w: chunk_layout, pm: lane_layout, ps: lane_layout, scale: lane_layout})

            # TileLang initializes and fences the mbarrier before this arrive.
            # Overlap the cluster rendezvous with the loads and warp reductions.
            T.cluster_arrive_relaxed()
            for i, j in T.Parallel(warps, chunk):
                off = (j // (32 * vec) * warps + i) * (32 * vec) + j % (32 * vec)
                v[i, j] = x[row, start + off]
            T.reduce_max(v, local_max, dim=1)
            for i, j in T.Parallel(warps, chunk):
                m = T.cast(local_max[i], "float32")
                # An all-masked warp contributes zero to a nonempty row.
                shift = T.if_then_else(m == -T.infinity("float32"), 0.0, m)
                w[i, j] = T.call_pure_extern("float32", "wide_exp_weight", T.cast(v[i, j], "float32") - shift)
            T.reduce_sum(w, local_sum, dim=1)
            for i, j in T.Parallel(warps, 32):
                pm[i, j] = local_max[i]
                ps[i, j] = local_sum[i]

            T.cluster_wait()
            if t == 0:
                T.mbarrier_arrive_expect_tx(barrier[0], pairs_count * 8)
            # Each warp sends one (max, sum) pair to every CTA, including itself.
            # Each CTA waits on all inbound pairs, so none can exit while a peer
            # still needs to send a DSM store to it.
            for i, j in T.Parallel(warps, 32):
                if j < peers:
                    T.call_extern(
                        "void", "wide_send_pair", T.address_of(pairs[2 * (rank * warps + i)]),
                        T.address_of(barrier[0]), j, pm[i, j], ps[i, j],
                    )
            T.mbarrier_wait_parity(barrier[0], 0)
            for i, j in T.Parallel(warps, 32):
                scale[i, j] = T.call_extern(
                    "float32", f"wide_merge_pairs<{pairs_count}>", T.address_of(pairs[0]), pm[i, j],
                )
            for i, j in T.Parallel(warps, chunk):
                v[i, j] = w[i, j] * scale[i, j // vec % 32]
            for i, j in T.Parallel(warps, chunk):
                off = (j // (32 * vec) * warps + i) * (32 * vec) + j % (32 * vec)
                out[row, start + off] = v[i, j]

    return kernel


# 16K columns per CTA at each supported width.
_CLUSTER_BF16 = {32768: (2, 128), 65536: (4, 128), 131072: (8, 128), 262144: (16, 128)}


def compile_wide_softmax(rows, cols):
    """Compile for the active B300, returning a callable ``kernel(x, out)``.

    Requires distinct, contiguous, 16-byte-aligned CUDA BF16 tensors of shape
    ``(rows, cols)``. All-masked (all ``-inf``), NaN-containing and ``+inf``-
    containing rows produce NaNs, like PyTorch. Otherwise ``-inf`` entries
    produce zero. There is no global scratch allocation or second input read.
    """
    if cols not in _CLUSTER_BF16 or rows <= 0 or rows * cols > 2**31:
        raise ValueError("Expected a supported wide shape with 0 < M * N <= 2**31")
    return _cluster_kernel(rows, cols, *_CLUSTER_BF16[cols])


# (rows per CTA, threads per row), selected with L2-cold timing on B300.
_RESIDENT_BF16 = {
    256: (4, 16),
    512: (2, 32),
    1024: (2, 64),
    2048: (1, 128),
    4096: (1, 128),
    8192: (1, 128),
    16384: (1, 256),
}
_configs = {}


def _resident_config(x):
    rows, cols = x.shape
    config = _RESIDENT_BF16.get(cols) if x.dtype == torch.bfloat16 else None
    # Keep one CTA per row when grouping would leave the GPU underfilled.
    if config is not None and (config[0] == 1 or rows >= 1024):
        return config
    return None


def _staged_config(x):
    if (x.dtype == torch.bfloat16 and x.shape[1] == 32768
            and torch.cuda.get_device_capability(x.device) == (10, 3)):
        return 8, 1024
    return None


def _cluster_config(x):
    rows, cols = x.shape
    if (x.dtype == torch.bfloat16 and 512 <= rows and rows * cols <= 2**31
            and cols in _CLUSTER_BF16 and torch.cuda.get_device_capability(x.device) == (10, 3)):
        return _CLUSTER_BF16[cols]
    return None


def _dtype(x):
    return str(x.dtype).removeprefix("torch.")


def _default_config(cols):
    # Fit a full 16K row without also padding every 8K+ tail to 16K.
    if cols == 16384:
        return 16384, 256
    return min(8192, max(32, 1 << (cols - 1).bit_length())), 128 if cols > 128 else 32


def _aligned(x):
    # Vectorized global loads require alignment even for contiguous views.
    return x if x.data_ptr() % 32 == 0 else x.clone()


def tune_softmax(x):
    """Tune on a contiguous CUDA input; cache by shape, dtype and device."""
    rows, cols = x.shape
    if not x.numel():
        raise ValueError("Cannot tune an empty input")
    key = (x.device, x.dtype, rows, cols)
    if key not in _configs:
        largest, _ = _default_config(cols)
        smallest = min(128, largest // 2)
        with torch.cuda.device(x.device):
            x = _aligned(x)
            out = torch.empty_like(x)
            kernels = {
                (block_size, threads): softmax_kernel_(rows, cols, block_size, threads, _dtype(x))
                for block_size in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
                for threads in (32, 64, 128, 256)
                if smallest <= block_size <= largest and threads <= block_size <= threads * 64
            }

            def latency(config):
                kernel = kernels[config]
                return _do_bench(lambda: kernel(x, out), warmup=25, rep=100, return_mode="median")

            _configs[key] = min(kernels, key=latency)
    return _configs[key]


def describe_default(x):
    """Report launch configuration for the default benchmark path."""
    resident = _resident_config(x)
    if resident is not None:
        rows_per_cta, threads_per_row = resident
        return dict(variant="resident", block_size=x.shape[1],
                    threads=rows_per_cta * threads_per_row, rows_per_cta=rows_per_cta)
    staged = _staged_config(x)
    if staged is not None:
        warps, tile = staged
        return dict(variant="staged", block_size=warps * tile, threads=warps * 32, rows_per_cta=1)
    cluster = _cluster_config(x)
    if cluster is not None:
        peers, threads = cluster
        return dict(variant="cluster", block_size=x.shape[1] // peers,
                    threads=threads, rows_per_cta=1, cluster_size=peers)
    block_size, threads = _default_config(x.shape[1])
    return dict(variant="streaming", block_size=block_size, threads=threads, rows_per_cta=1)


def specialize(kernel, x, *, autotune=False):
    if kernel is softmax_kernel_ and not autotune:
        resident = _resident_config(x)
        if resident is not None:
            return _softmax_resident(*x.shape, *resident, 8, _dtype(x))
        staged = _staged_config(x)
        if staged is not None:
            return softmax_staged(*x.shape, *staged)
        if _cluster_config(x) is not None:
            return compile_wide_softmax(*x.shape)
    config = tune_softmax(x) if autotune else _default_config(x.shape[1])
    return kernel(*x.shape, *config, _dtype(x))


def softmax(x, *, autotune=False):
    """Row-wise softmax of a contiguous 2-D CUDA tensor with FP32 accumulation."""
    if x.ndim != 2 or not x.is_cuda or not x.is_contiguous():
        raise ValueError("Expected a contiguous 2-D CUDA tensor")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError("Expected float32, float16 or bfloat16")
    out = torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            x = _aligned(x)
            specialize(softmax_kernel_, x, autotune=autotune)(x, out)
    return out
