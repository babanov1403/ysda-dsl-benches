from functools import partial

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from quack.autotuner import AutotuneConfig

from common.run import autotunable


@cute.kernel
def fp32_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor):
    tx, _, _ = cute.arch.thread_idx()
    bx, _, _ = cute.arch.block_idx()
    m, n = out.shape
    i = bx * 256 + tx
    if i < m * n:
        row, col = i // n, i % n
        acc = cutlass.Float32(0)
        for k in range(a.shape[1]):
            acc = cute.math.fma(a[row, k], b[k, col], acc)
        out[row, col] = acc


@cute.jit
def load_operand(x: cute.Tensor, row, col, tf32: cutlass.Constexpr):
    value = x.element_type(0)
    if row < x.shape[0] and col < x.shape[1]:
        value = x[row, col]
    if cutlass.const_expr(tf32):
        return cutlass.Int32(cute.arch.cvt_f32_tf32(value))
    else:
        return value


@cute.kernel
def mma_kernel(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, mma: cute.TiledMma,
               bk: cutlass.Constexpr, tf32: cutlass.Constexpr):
    lane, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    tiles_n = cute.ceil_div(out.shape[1], 8)
    bm, bn = (block // tiles_n) * 16, (block % tiles_n) * 8
    thr = mma.get_slice(lane)
    # Partition coordinates just as MMA partitions the operand registers.
    ac = thr.partition_A(cute.make_identity_tensor((16, bk)))
    bc = thr.partition_B(cute.make_identity_tensor((8, bk)))
    cc = thr.partition_C(cute.make_identity_tensor((16, 8)))
    af = thr.make_fragment_A(ac.shape)
    bf = thr.make_fragment_B(bc.shape)
    cf = thr.make_fragment_C(cc.shape)
    cf.fill(0)
    if cutlass.const_expr(tf32):
        a_regs = cute.recast_tensor(af, cutlass.Int32)
        b_regs = cute.recast_tensor(bf, cutlass.Int32)
    else:
        a_regs, b_regs = af, bf

    for tile in range(cute.ceil_div(a.shape[1], bk)):
        for i in cutlass.range_constexpr(cute.size(ac)):
            row, k = ac[i]
            a_regs[i] = load_operand(a, bm + row, tile * bk + k, tf32)
        for i in cutlass.range_constexpr(cute.size(bc)):
            col, k = bc[i]
            b_regs[i] = load_operand(b, tile * bk + k, bn + col, tf32)
        cute.gemm(mma, cf, af, bf, cf)

    for i in cutlass.range_constexpr(cute.size(cc)):
        row, col = cc[i]
        if bm + row < out.shape[0] and bn + col < out.shape[1]:
            out[bm + row, bn + col] = cf[i].to(out.element_type)


@autotunable(configs=[AutotuneConfig()])
@cute.jit
def matmul(a: cute.Tensor, b: cute.Tensor, out: cute.Tensor, stream: CUstream,
           precision: cutlass.Constexpr = "fp32"):
    if cutlass.const_expr(cute.size(out) == 0):
        return
    if cutlass.const_expr(precision == "fp32"):
        fp32_kernel(a, b, out).launch(
            grid=(cute.ceil_div(cute.size(out), 256), 1, 1), block=(256, 1, 1), stream=stream,
        )
    else:
        if cutlass.const_expr(precision == "tf32"):
            bk = 8
            op = cute.nvgpu.warp.MmaTF32Op((16, 8, bk))
        else:
            bk = 16
            op = cute.nvgpu.warp.MmaF16BF16Op(a.element_type, cutlass.Float32, (16, 8, bk))
        mma = cute.make_tiled_mma(op)
        blocks = cute.ceil_div(out.shape[0], 16) * cute.ceil_div(out.shape[1], 8)
        mma_kernel(a, b, out, mma, bk, precision == "tf32").launch(
            grid=(blocks, 1, 1), block=(32, 1, 1), stream=stream,
        )


def specialize(precision, *, prepare):
    call, asm = matmul(autotune=False)(prepare=prepare)
    return partial(call, precision=precision), asm
