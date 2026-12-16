# TileLang row-wise softmax: implementation notes

The implementation is in [`../tilelang_softmax.py`](../tilelang_softmax.py) (`df903be`). It provides forward row-wise softmax for contiguous 2-D CUDA tensors in FP32, FP16, and BF16, with FP32 sums. The optimized dispatch targets the BF16 shapes in QuACK’s README; other shapes and dtypes still have a general TileLang implementation. No path calls QuACK.

## Dispatch

`softmax(x)` checks the input, allocates a separate output, and selects a kernel on the input’s CUDA device. Empty inputs return without a launch. A contiguous view that is not 32-byte aligned is cloned before the kernel runs. The lower-level specialized kernels take preallocated input and output buffers; the benchmark uses that interface to exclude allocation and alignment handling from timing.

| BF16 columns | Default kernel | Launch configuration |
| ---: | --- | --- |
| 256 | Register-resident | 4 rows per CTA, 16 threads per row |
| 512 | Register-resident | 2 rows per CTA, 32 threads per row |
| 1,024 | Register-resident | 2 rows per CTA, 64 threads per row |
| 2,048 / 4,096 / 8,192 | Register-resident | 1 row per CTA, 128 threads |
| 16,384 | Register-resident | 1 row per CTA, 256 threads |
| 32,768 | Shared-memory staged | 1 row per CTA, 8 warps, 1,024 columns per warp tile |
| 65,536 / 131,072 / 262,144 | CTA cluster | 1 row per cluster, 4 / 8 / 16 CTAs per cluster, 128 threads and 16,384 columns per CTA |

Grouped resident launches are used only for `M >= 1024`; smaller batches at those widths fall back to one CTA per row. Shared staging and clustering are enabled only on compute capability 10.3 (B300). Cluster dispatch also requires `M >= 512` and `M * N <= 2**31`. The `32,768`-column width supports an explicit two-CTA cluster launch through `compile_wide_softmax`, but the default prefers shared staging. `autotune=True` retains the existing streaming tile/thread sweep; it does not search the new default kernel families. `describe_default(x)` reports the selected launch configuration.

## Numerics: merge max and sum together

For each tile, warp shard, or CTA shard, compute a local maximum `m_i` and a sum `s_i = sum(exp(x - m_i))`. Two partial results can be combined without rereading the logits:

```text
m = max(m_a, m_b)
s = s_a * exp(m_a - m) + s_b * exp(m_b - m)
```

Once the row statistics `(m, s)` are known, the output is `exp(x - m) / s`. A shard that kept `w = exp(x - m_i)` can instead write `w * (exp(m_i - m) / s)`. The kernels use base-2 exponentiation with `log2(e)`, subtracting the maximum **before** scaling. This avoids overflow from separately scaling very large logits and avoids rounding an absolute log-sum-exp before the final subtraction.

An all-`-inf` partial tile or shard contributes zero mass when another shard is finite. Entirely masked rows and rows containing `NaN` or `+inf` produce `NaN` outputs, matching PyTorch. The clustered path uses approximate CUDA exponential and reciprocal instructions, not bitwise PyTorch math. It biases the argument to `ex2.approx.ftz` before rescaling in FP32 so that the instruction does not prematurely flush weights that can produce BF16 subnormal outputs.

## Kernel details

### Register-resident: `_softmax_resident`

Load each row once, reduce along columns, keep the FP32 exponentials in a fragment, reduce their sum, and write the normalized values. The fragment layout gives each thread eight contiguous BF16 elements per vector access (128 bits). At 256 columns, four independent 16-thread groups share a 64-thread CTA. Packing rows reduces the number of CTAs and avoids cross-warp reductions for those rows. The larger resident cases use more threads per row to balance reduction cost against register pressure.

### Shared-memory staged: `softmax_staged`

At 32,768 columns, one BF16 row occupies 64 KiB. `T.async_copy` stages it in local shared memory using `cp.async`. Eight warps independently scan their 4,096-column shards in 1,024-column tiles. They publish one `(max, sum)` pair each in shared memory, then each warp merges the eight pairs. The output pass rereads the **shared** input, not global memory. This path computes exponentials again during the output pass, trading extra arithmetic and shared-memory traffic for a single global input pass and bounded register use.

### CTA cluster: `_cluster_kernel`

For wider rows, one CTA cluster owns the row and each CTA gets a 16,384-column shard. Its four warps compute partial statistics and keep their local FP32 weights in registers. `T.cluster_arrive_relaxed()` starts the cluster rendezvous before the loads and per-warp reductions; `T.cluster_wait()` joins it before any remote stores. Each warp then sends its packed `(max, sum)` pair to every CTA in the cluster, including its own, using `st.async.shared::cluster` and a transaction-counted `mbarrier`. Each receiver waits for `8 × (CTAs per cluster) × (warps per CTA)` bytes before merging the pairs. The final warp-local merge returns a scale for the saved weights, and each CTA writes its own output shard. There is no global workspace, second global input read, or second kernel launch.

### General fallback: `softmax_kernel_`

One CTA per row scans input tiles twice. The first pass updates a stable running `(max, sum)`; the second rereads the logits and writes the result. The fallback handles non-power-of-two widths by masking the input tail to `-inf` and predicating output stores. It is also the path used by explicit block-size and thread-count configurations.

## Measurements and profiling

BF16 on one NVIDIA B300, with the same 11 `(M, N)` shapes as the [QuACK softmax benchmark](https://github.com/Dao-AILab/quack/blob/291f6b5c4e1fcb929ccd2bb845a927ba12674f80/benchmarks/benchmark_softmax.py). All columns below are effective GB/s, rounded to the nearest GB/s. The baseline and historical implementations were rerun alongside the optimized kernel and `quack-kernels==0.6.5`.

| M | N | Optimized TileLang | QuACK | Baseline `1a518e0` | Historical `e682961` | Optimized / QuACK |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 256 | 5,084 | 4,849 | 1,655 | 1,721 | 104.9% |
| 32,768 | 512 | 5,870 | 5,786 | 2,992 | 3,176 | 101.5% |
| 32,768 | 1,024 | 6,400 | 6,264 | 4,624 | 5,243 | 102.2% |
| 32,768 | 2,048 | 6,705 | 6,564 | 5,724 | 6,703 | 102.2% |
| 32,768 | 4,096 | 6,770 | 6,765 | 6,129 | 6,779 | 100.1% |
| 32,768 | 8,192 | 6,865 | 6,867 | 5,871 | 6,883 | 100.0% |
| 32,768 | 16,384 | 6,806 | 6,816 | 4,626 | 5,985 | 99.9% |
| 32,768 | 32,768 | 6,614 | 6,773 | 5,409 | 5,422 | 97.7% |
| 32,768 | 65,536 | 6,156 | 6,432 | 4,582 | 4,577 | 95.7% |
| 16,384 | 131,072 | 5,784 | 6,021 | 4,532 | 4,526 | 96.1% |
| 8,192 | 262,144 | 5,118 | 5,437 | 4,418 | 4,418 | 94.1% |

The geometric-mean bandwidth ratio is **99.4% of QuACK**, **1.41×** the pre-optimization baseline, and **1.30×** `e682961`. The largest gain is at 256 columns; the largest remaining gap is at 262,144 columns. The benchmark reports the median of seven CUDA graph samples per shape and provider. It rotates distinct preallocated input/output buffers so that the read working set is at least four times the L2 size. Effective bandwidth counts one logical input read and one output write (`4 × M × N` bytes in BF16); it does not measure actual DRAM traffic.

Independent Nsight Systems and SASS inspection found that the 256-column baseline launched one 128-thread CTA per row, used 32-bit I/O, and reduced across warps. A one-warp-per-row control was still slow; packing rows was the larger gain. For 8K columns, the streaming baseline had roughly twice as many static exponent instructions as the old resident path. At 16K columns, 128-bit I/O beat 256-bit I/O in a controlled resident-kernel comparison (316 vs. 360 µs). Early clustered variants lost to streaming; the winning design exchanges the warp-local pairs once and overlaps the initial cluster rendezvous with the loads. Hardware counters were restricted, so these results do not establish achieved occupancy, DRAM traffic, or the exact cause of the residual wide-row gap.

## Validation and local files

All ten CUDA tests passed after consolidation. They cover FP32/FP16/BF16, tile tails, incomplete grouped CTAs, unaligned contiguous views, empty inputs, masked shards, nonfinite values, large logits, and a BF16 subnormal output. The benchmark separately compared each provider against PyTorch on two distinct full input buffers for every shape.

The benchmark runner, tests added during development, [reproduction commands](../quack_optimized/README.md), [CSV](../quack_optimized/softmax_bf16.csv), and [plot](../quack_optimized/softmax_bf16.svg) are local working-tree files or changes, not part of the implementation commit. The clustered reduction was inspired by [QuACK’s `online_softmax_reduce`](https://github.com/Dao-AILab/quack/blob/291f6b5c4e1fcb929ccd2bb845a927ba12674f80/quack/reduce.py).
