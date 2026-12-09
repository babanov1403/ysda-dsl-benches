from functools import partial

import torch
import tilelang
import tilelang.language as T

EPS = 1e-6
_DTYPES = ("float32", "float16", "bfloat16")
# (column tile, CTA threads) for the BF16 streaming path.
_BF16_STREAMING = {
    1024: (256, 64),
    2048: (512, 128),
    4096: (512, 128),
    8192: (4096, 256),
    16384: (4096, 256),
    32768: (1024, 256),
    65536: (1024, 256),
    131072: (512, 128),
    262144: (1024, 256),
}
# (column tile, CTA threads, cluster size) for B300's staged BF16 path.
_B300_STAGED = {
    32768: (2048, 256, 1),
    65536: (2048, 256, 4),
    131072: (1024, 128, 8),
    262144: (2048, 256, 8),
}

# TileLang's scalar copy_cluster can replicate the store across CTA threads.
# Write each remote slot exactly once using one lane per destination CTA.
_CLUSTER_GATHER = """
#include <cooperative_groups.h>
__device__ __forceinline__ void rmsnorm_gather(float* partials, float value, int rank, int ctas) {
    if (threadIdx.x < ctas) {
        auto cluster = cooperative_groups::this_cluster();
        *cluster.map_shared_rank(partials + rank, threadIdx.x) = value;
    }
}
"""


@tilelang.jit
def _packed_rmsnorm(N: int, D: int, dtype: str, weight_dtype: str, lanes: int):
    # Each row fits in one warp (half a warp at width 256). Keep x in
    # registers and reduce in FP32 without a cross-warp barrier.
    threads = 128
    rows = threads // lanes
    vec = 8
    layout = tilelang.Fragment(
        (rows, D),
        forward_thread_fn=lambda r, c: r * lanes + c // vec % lanes,
        forward_index_fn=lambda r, c: c // (vec * lanes) * vec + c % vec,
    )

    @T.prim_func
    def rmsnorm_kernel(
        x: T.Tensor((N, D), dtype),
        w: T.Tensor((D,), weight_dtype),
        out: T.Tensor((N, D), dtype),
    ):
        with T.Kernel(T.ceildiv(N, rows), threads=threads) as block:
            values = T.alloc_fragment((rows, D), dtype)
            squares = T.alloc_fragment((rows, D), "float32")
            inv_rms = T.alloc_fragment((rows,), "float32")
            result = T.alloc_fragment((rows, D), dtype)
            T.annotate_layout({values: layout})
            # T.copy predicates the last block when N is not a multiple of rows.
            T.copy(x[block * rows : block * rows + rows, 0:D], values)
            for i, j in T.Parallel(rows, D):
                value = T.cast(values[i, j], "float32")
                squares[i, j] = value * value
            T.reduce_sum(squares, inv_rms, dim=1)
            for i in T.Parallel(rows):
                inv_rms[i] = T.rsqrt(inv_rms[i] / D + EPS)
            for i, j in T.Parallel(rows, D):
                result[i, j] = T.cast(values[i, j], "float32") * inv_rms[i] * T.cast(w[j], "float32")
            T.copy(result, out[block * rows : block * rows + rows, 0:D])

    return rmsnorm_kernel


@tilelang.jit
def _streaming_rmsnorm(N: int, D: int, BLOCK_SIZE: int, dtype: str, weight_dtype: str, threads: int):
    @T.prim_func
    def rmsnorm_kernel(
        x: T.Tensor((N, D), dtype),
        w: T.Tensor((D,), weight_dtype),
        out: T.Tensor((N, D), dtype),
    ):
        with T.Kernel(N, threads=threads) as row:
            sum_sq = T.alloc_fragment((BLOCK_SIZE,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(sum_sq)
            # Accumulate strided tiles, then reduce just once per row. The
            # explicit guard excludes the padded tail from the denominator.
            for tile in T.serial(T.ceildiv(D, BLOCK_SIZE)):
                for i in T.Parallel(BLOCK_SIZE):
                    col = tile * BLOCK_SIZE + i
                    if col < D:
                        value = T.cast(x[row, col], "float32")
                        sum_sq[i] += value * value
            T.reduce_sum(sum_sq, total, dim=0)
            total[0] = T.rsqrt(total[0] / D + EPS)
            for tile in T.serial(T.ceildiv(D, BLOCK_SIZE)):
                for i in T.Parallel(BLOCK_SIZE):
                    col = tile * BLOCK_SIZE + i
                    if col < D:
                        out[row, col] = (
                            T.cast(x[row, col], "float32")
                            * total[0]
                            * T.cast(w[col], "float32")
                        )

    return rmsnorm_kernel


@tilelang.jit
def _staged_rmsnorm(N: int, D: int, weight_dtype: str, tile_size: int, threads: int, ctas: int):
    # Stage a contiguous share of the row in each CTA's shared memory, then
    # reuse it for normalization instead of reading x from global twice.
    shard = D // ctas
    launch = T.Kernel if ctas == 1 else partial(T.ClusterKernel, cluster_dims=ctas, prelude=_CLUSTER_GATHER)

    @T.prim_func
    def rmsnorm_kernel(
        x: T.Tensor((N, D), "bfloat16"),
        w: T.Tensor((D,), weight_dtype),
        out: T.Tensor((N, D), "bfloat16"),
    ):
        with launch(N * ctas, threads=threads) as block:
            row = block // ctas
            rank = block % ctas
            start = rank * shard
            values = T.alloc_shared((shard,), "bfloat16")
            sum_sq = T.alloc_fragment((tile_size,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.async_copy(x[row, start : start + shard], values, coalesced_width=8)
            T.ptx_wait_group(0)
            T.clear(sum_sq)
            for tile in T.serial(shard // tile_size):
                for i in T.Parallel(tile_size):
                    value = T.cast(values[tile * tile_size + i], "float32")
                    sum_sq[i] += value * value
            T.reduce_sum(sum_sq, total, dim=0)
            if ctas > 1:
                partials = T.alloc_shared((ctas,), "float32")
                # All CTAs must be live before touching remote shared memory.
                T.cluster_sync()
                T.evaluate(T.call_extern("void", "rmsnorm_gather", T.access_ptr(partials, "w"), total[0], rank, ctas))
                # Publish every remote store before reducing the local slots.
                T.cluster_sync()
                total[0] = 0.0
                for peer in T.unroll(ctas):
                    total[0] += partials[peer]
            total[0] = T.rsqrt(total[0] / D + EPS)
            for tile in T.serial(shard // tile_size):
                for i in T.Parallel(tile_size):
                    col = tile * tile_size + i
                    out[row, start + col] = (
                        T.cast(values[col], "float32") * total[0] * T.cast(w[start + col], "float32")
                    )

    return rmsnorm_kernel


def rmsnorm_(
    N: int, D: int, BLOCK_SIZE: int | None = None, dtype: str = "float32", *, weight_dtype: str | None = None
):
    """Compile forward RMSNorm for aligned tensors. BLOCK_SIZE forces the streaming path."""
    if N < 0 or D <= 0:
        raise ValueError("N must be nonnegative and D must be positive")
    if BLOCK_SIZE is not None and (BLOCK_SIZE < 32 or BLOCK_SIZE & (BLOCK_SIZE - 1)):
        raise ValueError("BLOCK_SIZE must be a power of two and at least 32")
    weight_dtype = dtype if weight_dtype is None else weight_dtype
    if dtype not in _DTYPES or weight_dtype not in (dtype, "float32"):
        raise TypeError("RMSNorm requires float32, float16 or bfloat16 activations and matching or float32 weights")

    if BLOCK_SIZE is not None:
        return _streaming_rmsnorm(N, D, BLOCK_SIZE, dtype, weight_dtype, 128)
    if dtype == "bfloat16":
        if D in (256, 512):
            return _packed_rmsnorm(N, D, dtype, weight_dtype, lanes=16 if D == 256 else 32)
        if D in _B300_STAGED and torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3):
            return _staged_rmsnorm(N, D, weight_dtype, *_B300_STAGED[D])
    block_size, threads = _BF16_STREAMING.get(D, (256, 128)) if dtype == "bfloat16" else (256, 128)
    return _streaming_rmsnorm(N, D, block_size, dtype, weight_dtype, threads)


def rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """RMS-normalize contiguous CUDA rows with FP32 math and return x.dtype."""
    if x.ndim != 2 or w.ndim != 1 or w.shape[0] != x.shape[1]:
        raise ValueError("Expected x of shape (N, D) and w of shape (D,)")
    if x.shape[1] == 0:
        raise ValueError("The normalized dimension must be nonempty")
    if not x.is_cuda or not w.is_cuda or x.device != w.device:
        raise ValueError("x and w must be on the same CUDA device")
    dtype = str(x.dtype).removeprefix("torch.")
    if dtype not in _DTYPES or w.dtype not in (x.dtype, torch.float32):
        raise TypeError("RMSNorm requires float32, float16 or bfloat16 activations and matching or float32 weights")
    if not x.is_contiguous() or not w.is_contiguous():
        raise ValueError("x and w must be contiguous")
    out = torch.empty_like(x)
    if x.shape[0] == 0:
        return out
    with torch.cuda.device(x.device):
        # Contiguous views can have misaligned data pointers. TileLang may
        # emit 16-byte vector loads, so stage only the misaligned inputs.
        if x.data_ptr() % 16:
            x = x.clone()
        if w.data_ptr() % 16:
            w = w.clone()
        kernel = rmsnorm_(*x.shape, dtype=dtype, weight_dtype=str(w.dtype).removeprefix("torch."))
        kernel(x, w, out)
    return out
