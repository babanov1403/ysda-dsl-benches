#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || $# -gt 3 ]]; then
    printf 'Usage: %s [backend [rows [cols]]]\n' "${0##*/}"
    printf 'Backends: torch, triton (default), torch_compile\n'
    exit "$(( $# > 3 ))"
fi

bench_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON_BIN:-$bench_dir/../../.venv/bin/python}"
backend="${1:-triton}"
rows="${2:-4096}"
cols="${3:-4096}"

if ! command -v ncu >/dev/null; then
    printf 'Nsight Compute (ncu) is required for bank-conflict profiling.\n' >&2
    exit 1
fi

metric_prefix=l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op
exec ncu --profile-from-start off \
    --metrics "${metric_prefix}_ld.sum,${metric_prefix}_st.sum" \
    "$python_bin" "$bench_dir/transpose_bench.py" "$backend" "$rows" "$cols"
