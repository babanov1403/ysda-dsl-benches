from contextlib import contextmanager

import torch


DTYPES = {
    "fp32": torch.float32,
    "tf32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

# (rtol, atol), for FP32 accumulation and one cast to the output dtype.
TOLERANCES = {
    "fp32": (1e-4, 2.5e-4),
    "tf32": (2e-4, 2e-3),
    "bf16": (8e-3, 2e-3),
    "fp16": (1e-3, 1e-3),
}


def round_to_tf32(x):
    """Round FP32 to TF32, ties away from zero (CUDA's cvt.rna.tf32)."""
    bits = x.view(torch.int32)
    rounded = ((bits + 0x1000) & -0x2000).view(torch.float32)
    return torch.where(torch.isfinite(x), rounded, x)


@contextmanager
def torch_matmul_mode(precision):
    matmul = torch.backends.cuda.matmul
    saved = torch.get_float32_matmul_precision()
    fp16 = (matmul.allow_fp16_reduced_precision_reduction, matmul.allow_fp16_reduced_precision_reduction_split_k)
    bf16 = (matmul.allow_bf16_reduced_precision_reduction, matmul.allow_bf16_reduced_precision_reduction_split_k)
    fp16_acc = matmul.allow_fp16_accumulation
    try:
        # Use the same API as Inductor, which also reads this global setting.
        torch.set_float32_matmul_precision("high" if precision == "tf32" else "highest")
        matmul.allow_fp16_reduced_precision_reduction = (False, fp16[1])
        matmul.allow_bf16_reduced_precision_reduction = (False, bf16[1])
        matmul.allow_fp16_accumulation = False
        yield
    finally:
        matmul.allow_fp16_accumulation = fp16_acc
        matmul.allow_bf16_reduced_precision_reduction = bf16
        matmul.allow_fp16_reduced_precision_reduction = fp16
        torch.set_float32_matmul_precision(saved)
