"""Save exact generated binaries/assembly and count static opcode families."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path


def source_hashes(folder):
    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.glob('*'))
        if p.suffix in ('.py', '.cu')
    }


def static_features(ptx):
    text = re.sub(r'//[^\n]*', '', ptx)
    ops = re.findall(r'^\s*(?:@!?[\w%]+\s+)?([a-z][\w.:]*)\b[^;]*;', text, re.MULTILINE)
    async_copies = re.findall(
        r'cp\.async\.(ca|cg)\.shared(?:::\w+)?\.global(?:\.[\w:]+)*\s+'
        r'\[[^\]]+\]\s*,\s*\[[^\]]+\]\s*,\s*(0x[\da-fA-F]+|\d+)',
        text,
    )
    copy_widths = sorted({int(width, 0) for _, width in async_copies})

    def count(prefix):
        return sum(op.startswith(prefix) for op in ops)

    return {
        'global_load': count('ld.global'),
        'global_store': count('st.global'),
        'shared_load': count('ld.shared'),
        'shared_store': count('st.shared'),
        'stmatrix': count('stmatrix'),
        'ldmatrix': count('ldmatrix'),
        'fma_fp32': sum(op.startswith('fma.') and op.endswith('.f32') for op in ops),
        'mma': count('mma.sync'),
        'wgmma': count('wgmma.mma_async'),
        'cp_async_copy': sum(op.startswith('cp.async.') and '.shared.global' in op for op in ops),
        'cp_async_commit': count('cp.async.commit_group'),
        'cp_async_wait': count('cp.async.wait_group'),
        'cp_async_copy_widths_bytes': copy_widths,
        'cp_async_cache_policy_by_width': {
            str(width): sorted({cache for cache, size in async_copies if int(size, 0) == width})
            for width in copy_widths
        },
        'tma_copy': count('cp.async.bulk.tensor'),
        'barrier': count('bar.sync'),
        'shuffle': count('shfl.sync'),
        'local_load': count('ld.local'),
        'local_store': count('st.local'),
        'global_vector4': sum(
            op.startswith(('ld.global', 'st.global')) and '.v4.' in op for op in ops
        ),
        'global_vector2': sum(
            op.startswith(('ld.global', 'st.global')) and '.v2.' in op for op in ops
        ),
        'int_div': count('div.'),
        'xor': count('xor.'),
        'meaning': 'static instructions in this entry; not dynamic work or memory traffic',
    }


def ptx_entry(text, contains):
    fragments = (contains,) if isinstance(contains, str) else contains
    entries = re.split(r'(?=(?:\.visible\s+)?\.entry\s)', text)
    found = []
    for entry in entries:
        match = re.match(r'(?:\.visible\s+)?\.entry\s+([^\s(]+)\s*\(', entry)
        if match and all(part in match[1] for part in fragments):
            found.append((match[1], entry))
    if len(found) != 1:
        raise ValueError(
            f'Expected exactly one PTX entry matching {contains}: {[x[0] for x in found]}'
        )
    return found[0]


def sass_entry(text, entry):
    """Select the native function, rather than counting a whole extension."""
    # common.asm uses nvdisasm, whose function boundaries are .text sections.
    sections = list(re.finditer(r'^[ \t]*\.section[ \t]+\.text\.([^,\s]+)', text, re.MULTILINE))
    found = [i for i, match in enumerate(sections) if match[1] == entry]
    if len(found) != 1:
        raise ValueError(f'Cannot select one SASS function for {entry}')
    i = found[0]
    end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
    return text[sections[i].start() : end]


def resource_usage(cubin_path):
    tool = Path(os.environ['CUDA_HOME']) / 'bin/cuobjdump'
    result = subprocess.run(
        [str(tool), '--dump-resource-usage', str(cubin_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    blocks = []
    for name, body in re.findall(
        r'Function\s*:?\s*(\S+)\s*\n(.*?)(?=\n\s*Function\s*:?|\Z)', result.stdout, re.DOTALL
    ):
        values = {
            k.lower(): int(v)
            for k, v in re.findall(r'\b(REG|STACK|SHARED|LOCAL)\s*:\s*(\d+)', body)
        }
        # cuobjdump's "Function <symbol>:" header has a delimiter colon;
        # it is not part of the symbol used by PTX/SASS or the CUDA driver.
        blocks.append({'entry': name.removesuffix(':'), **values})
    return {'functions': blocks, 'raw': result.stdout}


def dump_triton(compiled, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    compiled._init_handles()
    for stage in ('ttir', 'ttgir', 'llir', 'ptx'):
        if stage in compiled.asm:
            (path / f'kernel.{stage}').write_text(compiled.asm[stage])
    (path / 'kernel.cubin').write_bytes(compiled.asm['cubin'])
    from common.asm import cubin_asm

    (path / 'kernel.sass').write_text(cubin_asm(compiled.asm)['sass'])
    return {
        'num_regs': compiled.n_regs,
        'spills': compiled.n_spills,
        'shared_bytes': compiled.metadata.shared,
        'num_warps': compiled.metadata.num_warps,
        'entry': compiled.name,
        'features': static_features(compiled.asm['ptx']),
    }


def dump_cute(compiled, directory):
    from common.asm import cubin_asm

    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    ptx = compiled.__ptx__
    cubin = compiled.__cubin__
    (path / 'kernel.ptx').write_text(ptx)
    (path / 'kernel.cubin').write_bytes(cubin)
    (path / 'kernel.sass').write_text(cubin_asm({'ptx': ptx, 'cubin': cubin})['sass'])
    resources = resource_usage(path / 'kernel.cubin')
    (path / 'cuobjdump-resources.txt').write_text(resources.pop('raw'))
    return {**resources, 'features': static_features(ptx)}
