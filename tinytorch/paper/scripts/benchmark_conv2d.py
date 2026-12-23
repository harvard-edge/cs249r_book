#!/usr/bin/env python3
"""Time the Module 09 Conv2d beside PyTorch on 32x32 RGB images.

The paper quotes these numbers in Section 5.2. The TinyTorch layer runs one
image, and the time for 128 images is the median time per image multiplied by
128. PyTorch runs the full batch of 128.

Run from tinytorch/ after `tito dev export --all`:

    python3 paper/scripts/benchmark_conv2d.py

Recorded 2026-12-23, Apple M5 Max, PyTorch with 6 threads. The machine was
running other work, most of it during the second set:

    set 1: TinyTorch 0.332 s/image (median of 9), PyTorch 6.63 ms (median of 50)
    set 2: TinyTorch 0.404 s/image (best of 3),   PyTorch 9.53 ms (median of 50)
    set 3: TinyTorch 0.370 s/image (median of 9), PyTorch 7.04 ms (median of 50)
"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from tinytorch.core.spatial import Conv2d
from tinytorch.core.tensor import Tensor

BATCH = 128


def seconds(run, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return times


rng = np.random.default_rng(0)
layer = Conv2d(3, 32, 5)
x = Tensor(rng.standard_normal((1, 3, 32, 32)))
per_image = statistics.median(seconds(lambda: layer(x), 9))
print(f"TinyTorch: median {per_image:.3f} s/image, {per_image * BATCH:.1f} s scaled to {BATCH}")

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed, so there is no comparison.")

reference = torch.nn.Conv2d(3, 32, 5)
images = torch.randn(BATCH, 3, 32, 32)
seconds(lambda: reference(images), 5)  # warm up
median = statistics.median(seconds(lambda: reference(images), 50))
print(f"PyTorch batch {BATCH}: median {median * 1000:.2f} ms ({torch.get_num_threads()} threads)")
print(f"Ratio: {per_image * BATCH / median:,.0f}")
