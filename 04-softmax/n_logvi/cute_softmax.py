"""Корректные FP32-ядра построчного softmax с обработкой хвостов в CuTe DSL."""

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.jit
def _block_reduce_max(value: cutlass.Float32, threads: cutlass.Constexpr) -> cutlass.Float32:
    scratch = cutlass.Array(cutlass.Float32, (threads,), space=cutlass.AddressSpace.smem)
    tid, _, _ = cute.arch.thread_idx()
    scratch[tid] = value
    cute.arch.sync_threads()
    steps = (threads - 1).bit_length()
    for k in cutlass.range_constexpr(steps):
        stride = 1 << (steps - k - 1)
        if tid < stride and tid + stride < threads:
            scratch[tid] = cute.arch.fmax(scratch[tid], scratch[tid + stride])
        cute.arch.sync_threads()
    # Этот барьер не даёт следующей редукции перезаписать scratch[0], пока
    # все lanes не прочитали результат предыдущей.
    result = scratch[0]
    cute.arch.sync_threads()
    return result


@cute.jit
def _block_reduce_sum(value: cutlass.Float32, threads: cutlass.Constexpr) -> cutlass.Float32:
    scratch = cutlass.Array(cutlass.Float32, (threads,), space=cutlass.AddressSpace.smem)
    tid, _, _ = cute.arch.thread_idx()
    scratch[tid] = value
    cute.arch.sync_threads()
    steps = (threads - 1).bit_length()
    for k in cutlass.range_constexpr(steps):
        stride = 1 << (steps - k - 1)
        if tid < stride and tid + stride < threads:
            scratch[tid] = scratch[tid] + scratch[tid + stride]
        cute.arch.sync_threads()
    result = scratch[0]
    cute.arch.sync_threads()
    return result


@cute.kernel
def _softmax_wide_kernel(x: cute.Tensor, out: cute.Tensor, threads: cutlass.Constexpr):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    cols = x.shape[1]

    partial_max = cutlass.Float32(float("-inf"))
    for col in cutlass.range(tid, cols, threads):
        partial_max = cute.arch.fmax(partial_max, x[row, col])
    maximum = _block_reduce_max(partial_max, threads)

    partial_sum = cutlass.Float32(0.0)
    for col in cutlass.range(tid, cols, threads):
        partial_sum += cute.math.exp(x[row, col] - maximum)
    denominator = _block_reduce_sum(partial_sum, threads)

    for col in cutlass.range(tid, cols, threads):
        out[row, col] = cute.math.exp(x[row, col] - maximum) / denominator


@cute.kernel
def _softmax_online_kernel(
    x: cute.Tensor,
    out: cute.Tensor,
    threads: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    cols = x.shape[1]
    running_max = cutlass.Float32(float("-inf"))
    running_sum = cutlass.Float32(0.0)

    # Каждый полный tile или хвост редуцируется отдельно, затем объединяется
    # численно устойчивой online-рекурсией (max, sum(exp(x-max))).
    for start in cutlass.range(0, cols, threads):
        col = start + tid
        value = cutlass.Float32(float("-inf"))
        if col < cols:
            value = x[row, col]
        tile_max = _block_reduce_max(value, threads)

        tile_term = cutlass.Float32(0.0)
        if col < cols:
            tile_term = cute.math.exp(value - tile_max)
        tile_sum = _block_reduce_sum(tile_term, threads)

        next_max = cute.arch.fmax(running_max, tile_max)
        running_sum = (
            running_sum * cute.math.exp(running_max - next_max)
            + tile_sum * cute.math.exp(tile_max - next_max)
        )
        running_max = next_max

    for col in cutlass.range(tid, cols, threads):
        out[row, col] = cute.math.exp(x[row, col] - running_max) / running_sum


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def softmax_wide(
    x: cute.Tensor,
    out: cute.Tensor,
    threads_per_block: cutlass.Constexpr = 256,
    stream: cuda.CUstream = cuda.CUstream(0),
):
    """Обычный softmax в три прохода по входу: max, sum(exp), затем output."""
    _softmax_wide_kernel(x, out, threads_per_block).launch(
        grid=(x.shape[0], 1, 1), block=(threads_per_block, 1, 1), stream=stream
    )


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def softmax_online(
    x: cute.Tensor,
    out: cute.Tensor,
    threads_per_block: cutlass.Constexpr = 256,
    stream: cuda.CUstream = cuda.CUstream(0),
):
    """Потоковый softmax со стабильными текущими максимумом и знаменателем."""
    _softmax_online_kernel(x, out, threads_per_block).launch(
        grid=(x.shape[0], 1, 1), block=(threads_per_block, 1, 1), stream=stream
    )
