from functools import lru_cache

import tilelang
import tilelang.language as T
import torch


_CONFIGS = [
    dict(BM=16, BN=32, BK=16, threads=128),
    dict(BM=32, BN=32, BK=16, threads=128),
    dict(BM=32, BN=64, BK=16, threads=128),
    dict(BM=32, BN=64, BK=32, threads=256),
]


def matmul_(M: int, N: int, K: int, BM: int, BN: int, BK: int, threads: int):
    @T.prim_func
    def matmul_kernel(
        A: T.Tensor((M, K), T.float32),
        B: T.Tensor((K, N), T.float32),
        C: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(T.ceildiv(M, BM) * T.ceildiv(N, BN), threads=threads) as block:
            bm = block // T.ceildiv(N, BN)
            bn = block % T.ceildiv(N, BN)
            A_s = T.alloc_shared((BM, BK), T.tfloat32)
            B_s = T.alloc_shared((BK, BN), T.tfloat32)
            C_f = T.alloc_fragment((BM, BN), T.float32)
            T.clear(C_f)

            for bk in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
                # Copies cast FP32 to TF32 and zero-fill the input tails.
                T.copy(A[bm * BM, bk * BK], A_s)
                T.copy(B[bk * BK, bn * BN], B_s)
                T.gemm(A_s, B_s, C_f)

            T.copy(C_f, C[bm * BM, bn * BN])

    return matmul_kernel


def _round_to_tf32(x: torch.Tensor):
    # Match the CUDA tfloat32_t conversion: round to nearest, ties away from zero.
    bits = x.view(torch.int32)
    rounded = ((bits + 0x1000) & -0x2000).view(torch.float32)
    return torch.where(torch.isfinite(x), rounded, x)


def tf32_reference(a: torch.Tensor, b: torch.Tensor):
    """Multiply TF32-rounded operands in FP64 for an independent accumulation reference."""
    return (_round_to_tf32(a).double() @ _round_to_tf32(b).double()).float()


@lru_cache(maxsize=None)
def _compiler(device: torch.device, autotune: bool):
    # Separate JIT/autotuner instances so cached launches are scoped to a device.
    jit = tilelang.jit(target="cuda")(matmul_)
    if autotune:
        # C is supplied as a mutable argument, not returned to TileLang's checker.
        # The benchmark checks the tuned result against an FP64 reference instead.
        return tilelang.autotune(configs=_CONFIGS, warmup=3, rep=10, skip_check=True)(jit)
    return jit


@lru_cache(maxsize=None)
def _get_kernel(device, m, n, k, autotune):
    with torch.cuda.device(device):
        compile_kernel = _compiler(device, autotune)
        return compile_kernel(m, n, k, **({} if autotune else _CONFIGS[0]))


def _check_matrix(x, name, device):
    if x.device.type != "cuda" or x.device != device:
        raise ValueError(f"{name} must be on the same CUDA device as a")
    if x.dtype != torch.float32 or not x.is_contiguous() or x.is_neg():
        raise ValueError(f"{name} must be a contiguous, non-negated float32 tensor")
    # TileLang may emit vectorized global loads/stores up to 256 bits wide.
    if x.data_ptr() % 32:
        raise ValueError(f"{name} must be 32-byte aligned for TileLang's vectorized copies")


def _check_inputs(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0):
        raise ValueError(f"Expected a[M, K] and b[K, N], got {tuple(a.shape)} and {tuple(b.shape)}")
    _check_matrix(a, "a", a.device)
    _check_matrix(b, "b", a.device)
    return a.size(0), b.size(1), a.size(1)


def specialize(a: torch.Tensor, b: torch.Tensor):
    """Return the tuned kernel for a nonempty shape and an aligned, explicit output."""
    m, n, k = _check_inputs(a, b)
    if not (m and n and k):
        raise ValueError("An empty GEMM does not need a TileLang kernel; use matmul instead")
    return _get_kernel(a.device, m, n, k, True)


def matmul(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, *, autotune: bool = True):
    """Write a @ b into out[M, N]; matrices must be contiguous CUDA FP32 and 32-byte aligned.

    Inputs are rounded to TF32 for the multiply; accumulation is FP32.
    For nonempty GEMMs, out must not share storage with either input.
    Set autotune=False to use a fixed tile configuration.
    """
    m, n, k = _check_inputs(a, b)
    if out.shape != (m, n):
        raise ValueError(f"Expected out shape {(m, n)}, got {tuple(out.shape)}")
    _check_matrix(out, "out", a.device)
    if not (m and n):
        return out
    if not k:
        return out.zero_()
    if torch._C._overlaps(out, a) or torch._C._overlaps(out, b):
        raise ValueError("out must not share storage with a or b")

    kernel = _get_kernel(a.device, m, n, k, autotune)
    with torch.cuda.device(a.device):
        kernel(a, b, out)
    return out
