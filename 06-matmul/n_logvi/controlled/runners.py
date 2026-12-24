"""Bind every implementation to the same inputs and preallocated output.

Preparation/compilation is deliberately separate from capture and timing.
CuTe shape metadata is dynamic, and every kernel receives runtime Int32 M/N/K.
"""

from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
ROOT = HERE.parents[2]
for directory in (ROOT, PARENT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from .assembly import dump_cute, dump_triton, ptx_entry, sass_entry, static_features

_CUTE_CACHE = {}


@lru_cache(maxsize=2)
def cuda_assembly(module_path):
    from common.asm import so_asm

    return so_asm(module_path)


@lru_cache(maxsize=1)
def cuda_module():
    from .cuda_smoke import load_extension

    return load_extension()


@lru_cache(maxsize=1)
def tensor_cuda_module():
    from .tensor_cuda_smoke import load_extension

    return load_extension()


class Bound:
    def __init__(self, backend, cfg, a, b, out, artifact_dir):
        self.backend, self.cfg, self.a, self.b, self.out = backend, cfg, a, b, out
        self.stage = cfg.stage
        self.name = f'{backend}_{cfg.stage}'
        self.m, self.k = a.shape
        self.n = b.shape[1]
        self.artifact_dir = Path(artifact_dir)
        self.last = None
        if backend == 'cuda':
            self.module = tensor_cuda_module() if cfg.family == 'tensor_core' else cuda_module()
        elif backend == 'cute':
            from cuda.bindings import driver as cuda
            from cutlass import cute
            from cutlass.base_dsl.compiler import DumpDir
            from cutlass.cute.runtime import from_dlpack

            if cfg.family == 'tensor_core':
                from . import tensor_cute as kernels
            else:
                from . import cute as kernels

            self.wrapped = [
                from_dlpack(t.view(-1), assumed_align=16).mark_layout_dynamic(leading_dim=0)
                for t in (a, b, out)
            ]
            target = self.artifact_dir / 'compile'
            target.mkdir(parents=True, exist_ok=True)
            stream = cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream)
            key = (self.stage, torch.cuda.current_device())
            if key not in _CUTE_CACHE:
                _CUTE_CACHE[key] = cute.compile[
                    cute.KeepPTX, cute.KeepCUBIN, cute.GenerateLineInfo(True), DumpDir(str(target))
                ](kernels.VARIANTS[self.stage], *self.wrapped, self.m, self.n, self.k, stream)
            self.last = _CUTE_CACHE[key]
        elif backend == 'gluon':
            if cfg.family == 'tensor_core':
                from . import tensor_gluon as kernels
            else:
                from . import gluon as kernels

            self.module = kernels
        elif backend == 'triton' and cfg.family == 'automatic_layout':
            from . import auto_triton as kernels

            self.module = kernels
        else:
            raise ValueError(f'Unsupported controlled backend {backend}')

    def __call__(self):
        if self.backend == 'cuda':
            if self.cfg.family == 'tensor_core':
                self.module.launch(self.a, self.b, self.out)
            else:
                self.module.launch(self.a, self.b, self.out, self.stage)
        elif self.backend == 'cute':
            from cuda.bindings import driver as cuda

            # Resolve current stream INSIDE the launch, including graph capture.
            stream = cuda.CUstream(torch.cuda.current_stream(self.a.device).cuda_stream)
            self.last(*self.wrapped, self.m, self.n, self.k, stream)
        elif self.backend == 'triton':
            self.module.launch(
                self.a,
                self.b,
                self.out,
                num_stages=self.cfg.pipeline_stages,
                group_m=self.cfg.schedule_group_m,
                alignment_proof=self.cfg.alignment_proof,
            )
            self.last = self.module.LAST_COMPILED[
                (
                    self.cfg.pipeline_stages,
                    self.cfg.schedule_group_m,
                    self.cfg.alignment_proof and self.k % 8 == 0 and self.n % 8 == 0,
                )
            ]
        else:
            if self.cfg.family == 'tensor_core':
                self.module.launch(self.a, self.b, self.out)
                self.last = self.module.LAST_COMPILED
            else:
                self.module.launch(self.a, self.b, self.out, self.stage)
                self.last = self.module.LAST_COMPILED[self.stage]
        return self.out

    def assembly(self):
        path = self.artifact_dir
        path.mkdir(parents=True, exist_ok=True)
        if self.backend == 'cuda':
            # The extension contains several entries. Analyze only this stage.
            complete = cuda_assembly(self.module.__file__)
            search = {
                'direct': 'direct_kernel',
                'shared': 'shared_kernel',
                'register': 'register_kernel',
                'async4_wait': ('register_async_wait_kernel', 'Lb0E'),
                'async16_wait': ('register_async_wait_kernel', 'Lb1E'),
                'async4_pipeline': ('register_async_pipeline_kernel', 'Lb0E'),
                'async16_pipeline': ('register_async_pipeline_kernel', 'Lb1E'),
                'tensor_mma': 'tensor_core_kernel',
            }
            entry, text = ptx_entry(complete['ptx'], search[self.stage])
            (path / 'kernel.ptx').write_text(text)
            (path / 'kernel.sass').write_text(sass_entry(complete['sass'], entry))
            result = {
                **dict(
                    self.module.resources()
                    if self.cfg.family == 'tensor_core'
                    else self.module.resources(self.stage)
                ),
                'entry': entry,
                'features': static_features(text),
            }
        elif self.backend == 'cute':
            result = dump_cute(self.last, path)
        else:
            result = dump_triton(self.last, path)
        (path / 'resources.json').write_text(json.dumps(result, indent=2))
        return result

    def validate_contract(self, metadata):
        if self.cfg.family == 'automatic_layout':
            if not (metadata['features']['mma'] or metadata['features']['wgmma']):
                raise AssertionError('Expected Tensor-Core tl.dot lowering')
        elif self.cfg.family == 'tensor_core':
            if not metadata['features']['mma'] or metadata['features']['wgmma']:
                raise AssertionError('Expected warp MMA.sync baseline')
        elif metadata['features']['mma'] or metadata['features']['wgmma']:
            raise AssertionError('SIMT stage unexpectedly contains Tensor Core instructions')
        if self.cfg.family == 'simt' and not metadata['features']['fma_fp32']:
            raise AssertionError('FP32 FMA is missing')
        text = (self.artifact_dir / 'kernel.ptx').read_text()
        required = re.search(r'\.reqntid\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?', text)
        if required:
            dimensions = tuple(int(x or 1) for x in required.groups())
            if self.backend == 'cute' and dimensions != (self.cfg.tx, self.cfg.ty, 1):
                raise AssertionError((self.name, 'CTA mismatch', dimensions, self.cfg))
            if self.backend in ('gluon', 'triton') and dimensions[0] != self.cfg.threads:
                raise AssertionError((self.name, 'thread count mismatch', dimensions, self.cfg))
        if self.backend in ('gluon', 'triton') and metadata['num_warps'] != self.cfg.warps:
            raise AssertionError('Warp count mismatch')
        if self.cfg.copy_bytes:
            # Match both the instruction width and its cache path, not just
            # the Python copy request. The scalar tail uses .ca; full 16-byte
            # vectors use .cg consistently in CUDA, CuTe and Gluon.
            expected_policy = {'4': ['ca']}
            if self.cfg.copy_bytes == 16:
                expected_policy['16'] = ['cg']
            observed_policy = metadata['features']['cp_async_cache_policy_by_width']
            if observed_policy != expected_policy:
                raise AssertionError((self.name, 'async width/cache mismatch', observed_policy))
        expected_smem = (
            0
            if self.stage == 'direct'
            else (self.cfg.bm * self.cfg.bk + self.cfg.bk * self.cfg.bn)
            * (2 if self.cfg.input_dtype == 'float16' else 4)
            * self.cfg.buffers
        )
        # Extra shared scratch is evidence of a changed lowering and must be
        # reviewed; never silently present it as an identical implementation.
        observed = metadata.get('shared_bytes')
        static_shared = None
        if self.backend == 'cute':
            entries = metadata.get('functions', [])
            static_shared = entries[0].get('shared') if len(entries) == 1 else None
            # cuobjdump reports only the static part; CuTe normally supplies
            # its algorithm buffers through dynamic launch shared memory.
            # The complete allocation is checked in validate_capture().
            observed = None
        metadata['contract_checks'] = {
            'comparison_family': self.cfg.family,
            'lane_matched': self.cfg.family != 'automatic_layout',
            'explicit_alignment_proof': self.cfg.alignment_proof,
            'expected_shared_bytes': expected_smem,
            'observed_shared_bytes': observed,
            'assembly_static_shared_bytes': static_shared,
            'shared_allocation_evidence': (
                'assembly_static_only; total in capture.kernel_launches'
                if self.backend == 'cute'
                else 'compiled_kernel_metadata'
            ),
            'shared_size_matches': observed == expected_smem if observed is not None else None,
            'requested_max_async_copy_bytes': self.cfg.copy_bytes,
            'observed_async_copy_widths_bytes': metadata['features']['cp_async_copy_widths_bytes'],
            'observed_async_cache_policy_by_width': metadata['features'][
                'cp_async_cache_policy_by_width'
            ],
        }
        if self.backend == 'cuda':
            for key, expected in (
                ('bm', self.cfg.bm),
                ('bn', self.cfg.bn),
                ('bk', self.cfg.bk),
                ('tx', self.cfg.tx),
                ('ty', self.cfg.ty),
            ):
                if key in metadata and metadata[key] != expected:
                    raise AssertionError((self.name, key, metadata[key], expected))
        return metadata

    def validate_capture(self, info):
        expected_grid = [
            (self.n + self.cfg.bn - 1) // self.cfg.bn,
            (self.m + self.cfg.bm - 1) // self.cfg.bm,
            1,
        ]
        expected_block = (
            [self.cfg.threads, 1, 1] if self.backend == 'gluon' else [self.cfg.tx, self.cfg.ty, 1]
        )
        if self.cfg.family == 'automatic_layout':
            expected_grid = [expected_grid[0] * expected_grid[1], 1, 1]
            expected_block = [self.cfg.threads, 1, 1]
        expected_smem = (
            (self.cfg.bm * self.cfg.bk + self.cfg.bk * self.cfg.bn)
            * (2 if self.cfg.input_dtype == 'float16' else 4)
            * self.cfg.buffers
        )
        for launch in info['kernel_launches']:
            if launch['grid'] != expected_grid or launch['block'] != expected_block:
                raise AssertionError(
                    (self.name, 'actual launch mismatch', launch, expected_grid, expected_block)
                )
            total = launch['static_shared_bytes'] + launch['dynamic_shared_bytes']
            if self.cfg.family != 'automatic_layout' and total < expected_smem:
                raise AssertionError(
                    (self.name, 'insufficient shared allocation', total, expected_smem)
                )
            launch['total_shared_bytes'] = total
            launch['algorithm_shared_bytes'] = (
                None if self.cfg.family == 'automatic_layout' else expected_smem
            )
            launch['extra_shared_bytes'] = (
                None if self.cfg.family == 'automatic_layout' else total - expected_smem
            )
        info['physical_launch_contract_passed'] = True
        return info


class LibraryBound:
    """An explicit library reference, not a lane-matched DSL implementation."""

    def __init__(self, a, b, out, compiled=False):
        self.a, self.b, self.out = a, b, out
        self.name = 'torch_compile_reference' if compiled else 'torch_reference'

        def operation(x, y, z):
            if x.dtype == torch.float16:
                return torch.mm(x, y, out_dtype=torch.float32, out=z)
            return torch.mm(x, y, out=z)

        self.call = torch.compile(operation) if compiled else operation

    def __call__(self):
        return self.call(self.a, self.b, self.out)
