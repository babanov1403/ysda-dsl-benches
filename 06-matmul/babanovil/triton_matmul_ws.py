import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    A, B, C, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WS: tl.constexpr,
):
    tile_rows = tl.program_id(0) * BM + tl.arange(0, BM)
    tile_cols = tl.program_id(1) * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype = tl.float32)

    for k0 in tl.range(0, K, BK, warp_specialize=WS):
        k = k0 + tl.arange(0, BK)

        a_ptrs = A + tile_rows[:, None] * K + k[None, :]
        b_ptrs = B + tile_cols[None, :] + k[:, None] * N

        a = tl.load(
            a_ptrs,
            mask=(tile_rows[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )

        b = tl.load(
            b_ptrs,
            mask=(k[:, None] < K) & (tile_cols[None, :] < N),
            other=0.0,
        )

        acc = tl.dot(a, b, acc, input_precision="ieee")

    c_ptrs = C + tile_rows[:, None] * N + tile_cols[None, :]
    tl.store(
        c_ptrs,
        acc,
        mask=(tile_rows[:, None] < M) & (tile_cols[None, :] < N),
    )
