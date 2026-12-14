"""Небольшие helpers для PTX/SASS-экспериментов из bench.ipynb."""

import re
from collections import Counter


def select_cuda_width_asm(module_asm, width):
    """Выделяет add<width> из общего CUDA extension; N остаётся runtime.

    PTX/SASS здесь — текст для чтения, с сохранёнными аннотациями common.asm.
    Его не следует считать отдельным готовым к загрузке cubin.
    """
    symbol = re.compile(rf"_Z3addILi{width}EE[A-Za-z0-9_]*")
    ptx = module_asm["ptx"]
    entries = list(re.finditer(r"(?m)^[ \t]*(?:\.visible\s+)?\.entry\s+(\S+)\s*\(", ptx))
    selected_ptx = None
    for i, entry in enumerate(entries):
        if symbol.fullmatch(entry.group(1)):
            end = entries[i + 1].start() if i + 1 < len(entries) else len(ptx)
            selected_ptx = ptx[: entries[0].start()] + ptx[entry.start() : end]
            break
    if selected_ptx is None:
        raise ValueError(f"Не найден CUDA kernel add<{width}> в PTX")

    sass = module_asm["sass"]
    sections = list(re.finditer(r"(?m)^[ \t]*\.section\s+\.text\.([^\s,]+)", sass))
    if not sections:
        # Поддержка альтернативного вывода cuobjdump -sass.
        sections = list(re.finditer(r"(?m)^[ \t]*Function\s*:\s*(\S+)", sass))
    selected_sass = []
    for i, section in enumerate(sections):
        if symbol.fullmatch(section.group(1)):
            end = sections[i + 1].start() if i + 1 < len(sections) else len(sass)
            selected_sass.append(sass[section.start() : end])
    if not selected_sass:
        raise ValueError(f"Не найден CUDA kernel add<{width}> в SASS")
    return {f"add_w{width}": {"ptx": selected_ptx, "sass": "\n".join(selected_sass)}}


def tail_info(n, width, block_size):
    """Различаем остаток вектора и незаполненную часть последнего блока."""
    return {
        "vector_tail_elements": n % width,
        "last_block_elements": n % (width * block_size),
        "elements_per_block": width * block_size,
    }


def memory_instructions(asm):
    """Статические мнемоники PTX, а не число реально исполненных операций."""
    result = {}
    for name, listing in asm.items():
        operations = re.findall(
            r"(?m)^[ \t]*(?:@!?[\w%]+\s+)?((?:ld|st)\.global(?:\.[\w:]+)*)\s",
            listing["ptx"],
        )
        result[name] = dict(sorted(Counter(operations).items()))
    return result
