import time
import unittest
from unittest.mock import Mock

import torch

from common.run import _BENCH_RANGE, _do_bench, _kernel_times_ms


def event(kind, start, duration, correlation=0):
    e = Mock()
    e.activity_type.return_value = kind
    e.name.return_value = _BENCH_RANGE
    e.start_ns.return_value = start
    e.end_ns.return_value = start + duration
    e.duration_ns.return_value = duration
    e.correlation_id.return_value = correlation
    return e


class KernelTimingTest(unittest.TestCase):
    def test_async_launches(self):
        events = [
            event('cuda_runtime', 1, 1, 1),  # L2 flush
            event('user_annotation', 10, 10),
            event('cuda_driver', 12, 1, 2),
            event('cuda_runtime', 15, 1, 3),
            event('user_annotation', 30, 10),
            event('cuda_runtime', 35, 1, 4),
            event('kernel', 50, 9000, 1),
            event('kernel', 10000, 2000, 2),
            event('kernel', 20000, 3000, 3),
            event('gpu_memcpy', 24000, 1000, 4),
            event('kernel', 26000, 4000, 4),
        ]
        self.assertEqual(_kernel_times_ms(events, 2), [0.005, 0.004])
        with self.assertRaisesRegex(RuntimeError, 'No CUDA kernel'):
            _kernel_times_ms(events[:-1], 2)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_host_delay_excluded(self):
        x = torch.ones(1024, device='cuda')

        def delayed():
            time.sleep(0.01)
            return x + x

        times = _do_bench(delayed, warmup=1, rep=5, return_mode='all')
        self.assertEqual(len(times), 5)
        self.assertLess(sorted(times)[2], 5.0)  # milliseconds
