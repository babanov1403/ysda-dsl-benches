import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass.memory import SmemAllocator
from quack.autotuner import AutotuneConfig

from common.run import autotunable

EPS = 1e-6
# Архитектурный размер варпа NVIDIA, а не подбираемый размер тайла.
WARP_SIZE = 32
CONFIGS = [AutotuneConfig(threads_per_block=t) for t in (64, 128, 256, 512)]


@cute.jit
def _block_sum(value: cutlass.Float32, num_warps: cutlass.Constexpr) -> cutlass.Float32:
    """Сумма по блоку, доступная всем потокам. Вызывается всеми потоками один раз."""
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % WARP_SIZE
    warp = tid // WARP_SIZE

    # Аналог пяти __shfl_xor_sync: сумма своего варпа получается у каждой lane.
    warp_sum = cute.arch.warp_reduction_sum(value)
    partials = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout(num_warps))
    if lane == 0:
        partials[warp] = warp_sum

    # Здесь действительно нужны результаты ДРУГИХ варпов.
    cute.arch.sync_threads()

    # Варпов немного: каждый поток складывает их промежуточные суммы.
    # Все lanes читают один адрес partials[i], поэтому shared-чтение broadcast.
    total = cutlass.Float32(0.0)
    for i in cutlass.range_constexpr(num_warps):
        total += partials[i]
    # Второй барьер не нужен: partials больше никто не перезаписывает.
    return total


@cute.kernel
def rmsnorm_kernel(
    x: cute.Tensor,
    w: cute.Tensor,
    out: cute.Tensor,
    eps: cutlass.Constexpr,
    num_warps: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    block_size, _, _ = cute.arch.block_dim()
    cols = x.shape[1]

    # Соседние потоки читают соседние колонки; длинную строку проходят циклом.
    sum_sq = cutlass.Float32(0.0)
    for col in cutlass.range(tid, cols, block_size):
        value = cutlass.Float32(x[row, col])
        # Приведение к FP32 делается ДО возведения в квадрат.
        sum_sq += value * value

    total_sum = _block_sum(sum_sq, num_warps)
    inv_rms = cute.math.rsqrt(total_sum / cutlass.Float32(cols) + eps)

    # Нормировку знаем после редукции, поэтому повторно читаем x.
    # Условие col < cols в цикле обрабатывает любой хвост строки.
    for col in cutlass.range(tid, cols, block_size):
        value = cutlass.Float32(x[row, col])
        weight = cutlass.Float32(w[col])
        result = value * inv_rms * weight
        out[row, col] = result.to(out.element_type)


@autotunable(configs=CONFIGS)
@cute.jit
def rmsnorm(
    x: cute.Tensor,
    w: cute.Tensor,
    out: cute.Tensor,
    threads_per_block: cutlass.Constexpr = 256,
    eps: cutlass.Constexpr = EPS,
    stream: cuda.CUstream = cuda.CUstream(0),
):

    assert len(x.shape) == 2 and len(out.shape) == 2, "x/out must be matrices"
    assert len(w.shape) == 1, "w must be a vector"
    assert x.element_type in (cutlass.Float32, cutlass.Float16, cutlass.BFloat16)
    assert w.element_type in (cutlass.Float32, cutlass.Float16, cutlass.BFloat16)
    assert out.element_type == x.element_type, "output dtype must match x"
    assert WARP_SIZE <= threads_per_block <= 1024, "invalid block size"
    assert threads_per_block % WARP_SIZE == 0, "block size must be a multiple of 32"
    assert eps > 0, "eps must be positive"

    if cutlass.const_expr(cute.is_static(x.shape)):
        assert x.shape[0] > 0 and x.shape[1] > 0, "x must be nonempty"
        assert x.shape[1] < 2**31, "cols must fit in an Int32 loop counter"
    if cutlass.const_expr(cute.is_static(x.shape) and cute.is_static(w.shape)):
        assert x.shape[1] == w.shape[0], "weight length must match cols"
    if cutlass.const_expr(cute.is_static(x.shape) and cute.is_static(out.shape)):
        assert x.shape == out.shape, "output shape must match x"

    num_warps = threads_per_block // WARP_SIZE
    shared_bytes = num_warps * (cutlass.Float32.width // 8)
    rmsnorm_kernel(x, w, out, eps, num_warps).launch(
        grid=(x.shape[0], 1, 1),
        block=(threads_per_block, 1, 1),
        smem=shared_bytes,
        stream=stream,
    )
