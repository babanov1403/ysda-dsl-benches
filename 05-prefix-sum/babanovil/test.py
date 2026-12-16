import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.run import make_runner
from cute_prefix_sum_2 import prefix_sum


if __name__ == "__main__":
    x = torch.tensor([3, -1, 0, 4, 2, -2, 1, 5], dtype=torch.float32, device="cuda")
    expected = x.cumsum(dim=0)
    print("input:   ", x.tolist(), flush=True)
    print("expected:", expected.tolist(), flush=True)

    run = make_runner("cute", prefix_sum(autotune=False))
    out = run(x)
    torch.cuda.synchronize(x.device)
    print("actual:  ", out.tolist())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    print("OK")
