"""Executable contracts shared by CUDA, CuTe and Gluon GEMM benchmarks.

FP32 inputs/accumulators/output, C=A@B, row-major contiguous tensors, runtime
Int32 M/N/K, no TF32/fast math. Grid x walks N tiles, y walks M tiles. Threads
are linearized with x first. Bounds: zero-fill A/B tails, mask C stores; no
thread may return before a CTA barrier. Output is preallocated outside timing.
Async copies use cp.async.ca for 4-byte scalars/tails and cp.async.cg for full
16-byte vectors in every explicit backend; emitted widths/cache modes are
checked before timing rather than inferred from the source-level request.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    stage: str
    bm: int
    bn: int
    bk: int
    tx: int
    ty: int
    tm: int = 1
    tn: int = 1
    copy_bytes: int = 0
    buffers: int = 1
    input_dtype: str = 'float32'
    family: str = 'simt'
    pipeline_stages: int = 1
    schedule_group_m: int = 1
    alignment_proof: bool = False

    @property
    def threads(self):
        return self.tx * self.ty

    @property
    def warps(self):
        return self.threads // 32


CONFIGS = (
    Config('direct', 16, 16, 1, 16, 16, buffers=0),
    Config('shared', 16, 16, 16, 16, 16),
    Config('register', 64, 64, 32, 32, 4, 16, 2),
    Config('async4_wait', 64, 64, 32, 32, 4, 16, 2, 4, 1),
    Config('async4_pipeline', 64, 64, 32, 32, 4, 16, 2, 4, 2),
    Config('async16_wait', 64, 64, 32, 32, 4, 16, 2, 16, 1),
    Config('async16_pipeline', 64, 64, 32, 32, 4, 16, 2, 16, 2),
    Config('tensor_mma', 32, 16, 16, 32, 4, input_dtype='float16', family='tensor_core'),
    # These are automatic-layout references, not lane-matched implementations.
    *(
        Config(
            f'triton_dot_s{s}_g{g}',
            64,
            64,
            32,
            32,
            4,
            input_dtype='float16',
            family='automatic_layout',
            pipeline_stages=s,
            schedule_group_m=g,
        )
        for s, g in ((1, 1), (2, 1), (3, 1), (3, 4))
    ),
    Config(
        'triton_dot_s3_g1_hinted',
        64,
        64,
        32,
        32,
        4,
        input_dtype='float16',
        family='automatic_layout',
        pipeline_stages=3,
        alignment_proof=True,
    ),
)
# Register-stage C ownership: row = ty + i*TY, col = tx + j*TX.
# Cooperative A/B copies: flat element p = tid + q*threads, row-major shared.
# Inner k in [0,BK) unrolled; all accumulators stay in per-thread registers.
# A two-barrier load/compute/reuse loop is the initial synchronous baseline.

SHAPES = (
    (128, 128, 128),
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (256, 1024, 512),
    (1024, 256, 512),
    (512, 512, 128),
    (512, 512, 1024),
    (255, 257, 259),
    (511, 513, 509),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
)
