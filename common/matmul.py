"""Benchmark a callable implementing A[M, K] @ B[K, N] on the current GPU."""

from math import prod

import matplotlib.pyplot as plt
import torch

from common.inputs import make_inputs
from common.run import run_benchmark
from neuroslop.visualize_bench_results import plot_benchmark_sweep


@torch.no_grad()
def bench_matmul(matmul, *, shapes=((512, 512, 512), (1024, 2048, 512), (2048, 2048, 2048)),
                 dtype=torch.float16, warmup=25, rep=100):
    """Compare matmul(a, b) with torch.mm and torch.compile on (M, N, K) shapes."""
    device = torch.device("cuda", torch.cuda.current_device())
    tolerances = {
        torch.float16: (1e-3, 1e-2),
        torch.bfloat16: (1e-2, 2e-2),
        torch.float32: (1e-4, 1e-4),
    }
    if dtype not in tolerances:
        raise ValueError("Choose torch.float16, torch.bfloat16 or torch.float32")
    rtol, atol = tolerances[dtype]

    def inputs_for(shape):
        m, n, k = shape
        return make_inputs((m, k), (k, n), dtype=dtype, device=device)

    def reference(a, b):
        return torch.mm(a.double(), b.double()).to(dtype)

    for shape in ((1, 1, 1), (7, 13, 5), (65, 97, 33)):
        a, b = inputs_for(shape)
        torch.testing.assert_close(
            matmul(a, b), reference(a, b), rtol=rtol, atol=atol,
            msg=lambda detail: f"matmul, (M, N, K) = {shape}: {detail}",
        )

    implementations = {"torch": torch.mm, "torch_compile": torch.compile(torch.mm), "matmul": matmul}
    results = run_benchmark(
        implementations, inputs=inputs_for, reference=reference, flops=lambda shape: 2 * prod(shape),
        shapes=shapes, warmup=warmup, rep=rep, rtol=rtol, atol=atol,
    )
    title = f"{torch.cuda.get_device_name(device)} | Matmul {dtype} | M × N × K"
    plot_benchmark_sweep(results, title=title, show_bandwidth=True)
    plt.show()
    return results
