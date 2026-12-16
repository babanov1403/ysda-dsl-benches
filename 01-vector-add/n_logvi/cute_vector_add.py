import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass._mlir import ir
from cutlass.base_dsl.typing import Vector
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.kernel
def vector_add_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, width: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()

    # `index` is an element index for scalar code and the first element of a
    # vector for vector code.  The previous version missed this multiplication
    # and therefore made neighbouring threads overlap.
    index = (bdim * bidx + tidx) * width

    n = a.shape[0]
    if cutlass.const_expr(width == 1):
        if index < n:
            out[index] = a[index] + b[index]
    else:
        if index + width <= n:
            vector = ir.VectorType.get([width], cutlass.Float32.mlir_type)
            x = Vector(cute.arch.load((a.iterator + index).llvm_ptr, vector))
            y = Vector(cute.arch.load((b.iterator + index).llvm_ptr, vector))
            cute.arch.store((out.iterator + index).llvm_ptr, (x + y).ir_value())
        else:
            # A full vector would touch memory past n, so the tail stays scalar.
            for offset in cutlass.range_constexpr(width):
                i = index + offset
                if i < n:
                    out[i] = a[i] + b[i]


@autotunable(
    configs=[
        AutotuneConfig(threads_per_block=t, width=w)
        for w in (1, 2, 4)
        for t in (64, 128, 256, 512, 1024)
    ]
)
@cute.jit
def add(
    a: cute.Tensor,
    b: cute.Tensor,
    out: cute.Tensor,
    threads_per_block: cutlass.Constexpr = 256,
    width: cutlass.Constexpr = 1,
    stream: cuda.CUstream = cuda.CUstream(0),
):
    # width — число FP32 на поток: 1 = scalar, 2/4 = vector load/store.
    # Широкая инструкция может сократить instruction overhead; скорость измеряем.
    assert width in (1, 2, 4), "width must be 1, 2 or 4"

    elements_per_block = threads_per_block * width
    vector_add_kernel(a, b, out, width).launch(
        grid=((a.shape[0] + elements_per_block - 1) // elements_per_block, 1, 1),
        block=(threads_per_block, 1, 1),
        stream=stream,
    )
