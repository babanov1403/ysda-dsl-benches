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


_configs = {}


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


def specialize(kernel, x, *, autotune=False):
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
