"""FP16/FP32 MMA.sync baseline matching the controlled CUDA Tensor-Core tile."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

_MMA = gl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[2, 2], instr_shape=[16, 8])
_A = gl.DotOperandLayout(operand_index=0, parent=_MMA, k_width=2)
_B = gl.DotOperandLayout(operand_index=1, parent=_MMA, k_width=2)
_COPY = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[4], order=[0])
_SMEM = gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])


@gluon.jit(do_not_specialize=['m', 'n', 'k'], do_not_specialize_on_alignment=['m', 'n', 'k'])
def tensor_mma_kernel(a, b, c, m, n, k):
    pm, pn = gl.program_id(1), gl.program_id(0)
    sa = gl.allocate_shared_memory(gl.float16, [32, 16], _SMEM)
    sb = gl.allocate_shared_memory(gl.float16, [16, 16], _SMEM)
    acc = gl.full([32, 16], 0.0, gl.float32, _MMA)
    pa = gl.arange(0, 512, _COPY)
    ar, ak = pa // 16, pa % 16
    pb = gl.arange(0, 256, _COPY)
    bk, bc = pb // 16, pb % 16
    k0 = 0
    while k0 < k:
        av = gl.load(
            a + (pm * 32 + ar) * k + k0 + ak, mask=((pm * 32 + ar) < m) & ((k0 + ak) < k), other=0.0
        )
        bv = gl.load(
            b + (k0 + bk) * n + pn * 16 + bc, mask=((k0 + bk) < k) & ((pn * 16 + bc) < n), other=0.0
        )
        sa.reshape([512]).store(av)
        sb.reshape([256]).store(bv)
        gl.barrier()
        acc = mma_v2(sa.load(_A), sb.load(_B), acc)
        gl.barrier()
        k0 += 16
    # Store directly from the native MMA fragment: this preserves the same
    # four-warp ownership as mma.sync instead of materialising a layout-
    # conversion scratch buffer before scalar C stores.
    rows = pm * 32 + gl.arange(0, 32, gl.SliceLayout(1, _MMA))
    cols = pn * 16 + gl.arange(0, 16, gl.SliceLayout(0, _MMA))
    rr, cc = gl.expand_dims(rows, 1), gl.expand_dims(cols, 0)
    gl.store(c + rr * n + cc, acc, mask=(rr < m) & (cc < n))


LAST_COMPILED = None


def launch(a, b, out):
    global LAST_COMPILED
    if a.dtype != torch.float16 or b.dtype != torch.float16 or out.dtype != torch.float32:
        raise TypeError('FP16 A/B and FP32 C required')
    if not (a.is_cuda and b.is_cuda and out.is_cuda and a.device == b.device == out.device):
        raise ValueError('all tensors must be on the same CUDA device')
    if (
        a.ndim != 2
        or b.ndim != 2
        or out.ndim != 2
        or not (a.is_contiguous() and b.is_contiguous() and out.is_contiguous())
    ):
        raise ValueError('contiguous rank-2 tensors required')
    m, k = a.shape
    kb, n = b.shape
    if k != kb or tuple(out.shape) != (m, n) or max(m, n, k) >= 2**31:
        raise ValueError('shape mismatch or Int32 overflow')
    LAST_COMPILED = tensor_mma_kernel[(triton.cdiv(n, 16), triton.cdiv(m, 32))](
        a, b, out, m, n, k, num_warps=4
    )
    return out
