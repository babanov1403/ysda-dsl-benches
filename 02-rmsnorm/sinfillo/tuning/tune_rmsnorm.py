"""Small, explicit search over the RMSNorm variants compiled in one CUDA extension."""
from itertools import product
from statistics import median

import torch

from common.run import _do_bench


def configurations(width):
    for mode, tile, warps in product(
        ("stream", "register", "cooperative"),
        (256, 512, 1024, 2048, 4096, 8192),
        (4, 8, 16),
    ):
        capacity = tile * (warps if mode == "cooperative" else 1)
        if mode == "stream" or width <= capacity:
            yield mode, tile, warps


class TunedRMSNorm:
    """Validate, time and cache one choice per device, shape, dtype and strides.

    Search uses the repository's cold-L2 CUDA-event benchmark. Compilation and
    search happen before the outer benchmark's timed repetitions. Cache is local
    to this instance; recreating it reruns the search for the current GPU state.
    """

    def __init__(self, base, autotune=True):
        self.base = base
        self.autotune = autotune
        self.cache = {}
        self.trials = {}
        self.asm = base.asm

    @staticmethod
    def key(x, w):
        return (x.device, x.dtype, tuple(x.shape), x.stride(), w.stride())

    @torch.no_grad()
    def tune(self, x, w):
        key = self.key(x, w)
        if key in self.cache:
            return self.cache[key]
        if not self.autotune or x.numel() == 0:
            # An empty argument list uses the extension's width-based default.
            self.cache[key] = ()
            return self.cache[key]
        expected = torch.nn.functional.rms_norm(x, (x.shape[-1],), w, 1e-6)
        samples = {}
        for config in configurations(x.shape[1]):
            call = lambda: self.base(x, w, *config)
            torch.testing.assert_close(call(), expected, rtol=1e-5, atol=1e-6, msg=str(config))
            samples[config] = [_do_bench(call, return_mode="median") * 1000]
        # Recheck the three fastest candidates in alternating order to reduce noise.
        finalists = sorted(samples, key=lambda c: samples[c][0])[:3]
        for order in (finalists[::-1], finalists):
            for config in order:
                samples[config].append(_do_bench(lambda: self.base(x, w, *config), return_mode="median") * 1000)
        best = min(finalists, key=lambda c: median(samples[c]))
        self.cache[key] = best
        self.trials[key] = [
            {"config": config, "median_us": median(times), "samples_us": times}
            for config, times in sorted(samples.items(), key=lambda item: median(item[1]))
        ]
        print(f"TK {tuple(x.shape)}: {best}, {median(samples[best]):.3f} us ({len(samples)} candidates)", flush=True)
        return best

    def __call__(self, x, w):
        config = self.cache.get(self.key(x, w))
        if config is None:
            config = self.tune(x, w)
        return self.base(x, w, *config)
