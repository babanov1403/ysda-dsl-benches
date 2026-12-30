from functools import lru_cache

import tilelang
import tilelang.language as T
import torch

from matmul_precision import DTYPES


_CONFIGS = [
    dict(BM=16, BN=32, BK=16, threads=128),
    dict(BM=32, BN=32, BK=16, threads=128),
    dict(BM=32, BN=64, BK=16, threads=128),
    dict(BM=32, BN=64, BK=32, threads=256),
]


def matmul_(M: int, N: int, K: int, precision: str, BM: int, BN: int, BK: int, threads: int):
    dtype = {"fp32": T.float32, "tf32": T.float32, "bf16": T.bfloat16, "fp16": T.float16}[precision]
    shared_dtype = T.tfloat32 if precision == "tf32" else dtype

    @T.prim_func
    def matmul_kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(M, BM) * T.ceildiv(N, BN), threads=threads) as block:
            bm = block // T.ceildiv(N, BN)
            bn = block % T.ceildiv(N, BN)
            A_s = T.alloc_shared((BM, BK), shared_dtype)
            B_s = T.alloc_shared((BK, BN), shared_dtype)
            C_f = T.alloc_fragment((BM, BN), T.float32)
            T.clear(C_f)

            for bk in T.Pipelined(T.ceildiv(K, BK), num_stages=3):
                # Copies zero-fill the input tails and cast for TF32 mode.
                T.copy(A[bm * BM, bk * BK], A_s)
                T.copy(B[bk * BK, bn * BN], B_s)
                if precision == "fp32":
                    for i, j in T.Parallel(BM, BN):
                        for kk in T.serial(BK):
                            C_f[i, j] = T.ieee_fmaf(A_s[i, kk], B_s[kk, j], C_f[i, j])
                else:
                    T.gemm(A_s, B_s, C_f)

            T.copy(C_f, C[bm * BM, bn * BN])

    return matmul_kernel


@lru_cache(maxsize=None)
def _compiler(device: torch.device, autotune: bool):
    # Separate JIT/autotuner instances so cached launches are scoped to a device.
    jit = tilelang.jit(target="cuda")(matmul_)
    if autotune:
        # C is supplied as a mutable argument, not returned to TileLang's checker.
        # The benchmark validates the selected kernel against PyTorch instead.
        return tilelang.autotune(configs=_CONFIGS, warmup=3, rep=10, skip_check=True)(jit)
    return jit


@lru_cache(maxsize=None)
def _get_kernel(device, m, n, k, precision, autotune):
    with torch.cuda.device(device):
        compile_kernel = _compiler(device, autotune)
        return compile_kernel(m, n, k, precision, **({} if autotune else _CONFIGS[0]))


def _check_matrix(x, name, device, dtype):
    if x.device.type != "cuda" or x.device != device:
        raise ValueError(f"{name} must be on the same CUDA device as a")
    if x.dtype != dtype or not x.is_contiguous() or x.is_neg():
        raise ValueError(f"{name} must be a contiguous, non-negated {dtype} tensor")
    # TileLang may emit vectorized global loads/stores up to 256 bits wide.
    if x.data_ptr() % 32:
        raise ValueError(f"{name} must be 32-byte aligned for TileLang's vectorized copies")


def _check_inputs(a, b, dtype):
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0):
        raise ValueError(f"Expected a[M, K] and b[K, N], got {tuple(a.shape)} and {tuple(b.shape)}")
    _check_matrix(a, "a", a.device, dtype)
    _check_matrix(b, "b", a.device, dtype)
    return a.size(0), b.size(1), a.size(1)


def specialize(a: torch.Tensor, b: torch.Tensor, *, precision: str = "tf32"):
    """Return the tuned kernel for a nonempty shape and an aligned, explicit output."""
    m, n, k = _check_inputs(a, b, DTYPES[precision])
    if not (m and n and k):
        raise ValueError("An empty GEMM does not need a TileLang kernel; use matmul instead")
    return _get_kernel(a.device, m, n, k, precision, True)


def matmul(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, *, precision: str = "tf32", autotune: bool = True):
    """Write a @ b into out, with FP32 accumulation and one cast to the input dtype.

    Matrices must be contiguous CUDA tensors and 32-byte aligned. For nonempty
    GEMMs, out must not share storage with either input. Set autotune=False to
    use a fixed tile configuration.
    """
    dtype = DTYPES[precision]
    m, n, k = _check_inputs(a, b, dtype)
    if out.shape != (m, n):
        raise ValueError(f"Expected out shape {(m, n)}, got {tuple(out.shape)}")
    _check_matrix(out, "out", a.device, dtype)
    if not (m and n):
        return out
    if not k:
        return out.zero_()
    if torch._C._overlaps(out, a) or torch._C._overlaps(out, b):
        raise ValueError("out must not share storage with a or b")

    kernel = _get_kernel(a.device, m, n, k, precision, autotune)
    with torch.cuda.device(a.device):
        kernel(a, b, out)
    return out
