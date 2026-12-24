"""CUDA U variants plus the unmodified controlled register baselines."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
NLOGVI = HERE.parent
ROOT = NLOGVI.parents[1]
for p in (ROOT, NLOGVI):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from controlled.assembly import ptx_entry, sass_entry, static_features
from controlled.config import Config
from controlled.runners import Bound as ControlledBound

UNROLLS = (1, 4, 8, 32)
CFG = Config('register', 64, 64, 32, 32, 4, 16, 2)


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    return load(
        name='nlogvi_register_unroll',
        sources=[str(HERE / 'cuda.cu')],
        extra_cuda_cflags=[
            '-O3',
            '--fmad=true',
            '-lineinfo',
            '-gencode=arch=compute_90a,code=[sm_90a,compute_90a]',
        ],
        verbose=True,
    )


class CudaVariant:
    def __init__(self, u, a, b, out, folder, *, known_threads=False):
        if u not in UNROLLS:
            raise ValueError(f'U must be {UNROLLS}')
        if known_threads and u != 32:
            raise ValueError('known_threads control is defined only for U=32')
        self.u, self.a, self.b, self.out, self.known_threads, self.name, self.folder = (
            u,
            a,
            b,
            out,
            known_threads,
            f'cuda_register_u{u}' + ('_known_threads' if known_threads else ''),
            Path(folder),
        )
        self.module = _module()

    def __call__(self):
        self.module.launch(self.a, self.b, self.out, self.u, self.known_threads)
        return self.out

    def assembly(self):
        from common.asm import so_asm

        self.folder.mkdir(parents=True, exist_ok=True)
        all_ = so_asm(self.module.__file__)
        entry, ptx = ptx_entry(all_['ptx'], f'kernelILi{self.u}ELb{int(self.known_threads)}E')
        (self.folder / 'kernel.ptx').write_text(ptx)
        (self.folder / 'kernel.sass').write_text(sass_entry(all_['sass'], entry))
        r = {
            **dict(self.module.resources(self.u, self.known_threads)),
            'entry': entry,
            'features': static_features(ptx),
            'requested_unroll_honored': None,
            'proven_fact': (
                'tid < 128 from this variant\'s fixed dim3(32,4,1) launch'
                if self.known_threads
                else 'none'
            ),
        }
        (self.folder / 'resources.json').write_text(json.dumps(r, indent=2))
        return r

    def capture_contract(self, info):
        for x in info['kernel_launches']:
            if (
                x['grid'] != [(self.b.shape[1] + 63) // 64, (self.a.shape[0] + 63) // 64, 1]
                or x['block'] != [32, 4, 1]
                or x['dynamic_shared_bytes'] != 0
                or x['static_shared_bytes'] != 16384
            ):
                raise AssertionError(('capture mismatch', x))
        return info


def controls(a, b, out, folder):
    """Use the original CUDA, CuTe, and Gluon register kernels unchanged."""
    return {
        name: ControlledBound(name, CFG, a, b, out, Path(folder) / f'{name}_register')
        for name in ('cuda', 'cute', 'gluon')
    }
