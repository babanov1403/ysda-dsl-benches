"""Benchmark a callable implementing A[M, K] @ B[K, N] on the current GPU."""

from math import prod

import matplotlib.pyplot as plt
import torch

from common.inputs import make_inputs
from common.run import make_runner, run_benchmark
from neuroslop.visualize_bench_results import plot_benchmark_sweep


def cute_matmul_runner(kernel):
    """Run a CuTe launcher with an M × N output on the current PyTorch stream."""
    from cutlass.torch import current_stream

    def prepare(a, b):
        return a.new_empty((a.size(0), b.size(1))), (current_stream(),)

    launch = make_runner("cute", kernel(autotune=False), prepare=prepare)

    def run(a, b):
        if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0):
            raise ValueError("Expected A[M, K] and B[K, N]")
        if not a.is_cuda or b.device != a.device or a.dtype != torch.float32 or b.dtype != torch.float32:
            raise ValueError("Expected FP32 tensors on the same CUDA device")
        if not a.is_contiguous() or not b.is_contiguous():
            raise ValueError("Expected contiguous matrices")
        shape = (a.size(0), b.size(1))
        if not a.numel() or not b.numel():
            return a.new_zeros(shape)
        with torch.cuda.device(a.device):
            return launch(a, b)

    return run


@torch.no_grad()
def bench_matmul(matmul, *, shapes=((512, 512, 512), (1024, 2048, 512), (2048, 2048, 2048)),
                 dtype=torch.float16, warmup=25, rep=100, atol=None):
    """Compare one matmul(a, b) or a dict of named callables on (M, N, K) shapes."""
    candidates = matmul if isinstance(matmul, dict) else {"matmul": matmul}
    if not candidates or {"torch", "torch_compile"}.intersection(candidates):
        raise ValueError("Provide at least one implementation; torch and torch_compile are reserved")
    device = torch.device("cuda", torch.cuda.current_device())
    tolerances = {
        torch.float16: (1e-3, 1e-2),
        torch.bfloat16: (1e-2, 2e-2),
        torch.float32: (1e-4, 1e-4),
    }
    if dtype not in tolerances:
        raise ValueError("Choose torch.float16, torch.bfloat16 or torch.float32")
    rtol, default_atol = tolerances[dtype]
    if atol is None:
        atol = default_atol

    def inputs_for(shape):
        m, n, k = shape
        return make_inputs((m, k), (k, n), dtype=dtype, device=device)

    def reference(a, b):
        return torch.mm(a.double(), b.double()).to(dtype)

    for shape in ((1, 1, 1), (7, 13, 5), (65, 97, 33)):
        a, b = inputs_for(shape)
        expected = reference(a, b)
        for name, run in candidates.items():
            torch.testing.assert_close(
                run(a, b), expected, rtol=rtol, atol=atol,
                msg=lambda detail: f"{name}, (M, N, K) = {shape}: {detail}",
            )

    implementations = {"torch": torch.mm, "torch_compile": torch.compile(torch.mm), **candidates}
    results = run_benchmark(
        implementations, inputs=inputs_for, reference=reference, flops=lambda shape: 2 * prod(shape),
        shapes=shapes, warmup=warmup, rep=rep, rtol=rtol, atol=atol,
    )
    title = f"{torch.cuda.get_device_name(device)} | Matmul {dtype} | M × N × K"
    plot_benchmark_sweep(results, title=title, show_bandwidth=True)
    plt.show()
    return results
