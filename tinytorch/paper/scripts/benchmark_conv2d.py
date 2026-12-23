#!/usr/bin/env python3
"""Time the Module 09 Conv2d beside PyTorch on 32x32 RGB images.

The paper quotes these numbers in "Experiencing Performance Reality". The
TinyTorch layer runs small batches, and the time for 128 images is the fastest
time per image multiplied by 128. PyTorch runs the full batch of 128.

Run from tinytorch/ after `tito dev export --all`:

    python3 paper/scripts/benchmark_conv2d.py

Recorded 2026-12-23, Apple M5 Max, Python 3.14.10, NumPy 2.4.6, PyTorch 2.11.0
(6 threads), while other work was running on the machine:

    TinyTorch  batch 1: 0.342 s/image   batch 2: 0.359   batch 4: 0.350
    PyTorch    batch 128: median 6.76 ms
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
for batch in (1, 2, 4):
    x = Tensor(rng.standard_normal((batch, 3, 32, 32)))
    per_image = min(seconds(lambda: layer(x), 3)) / batch
    print(f"TinyTorch batch {batch}: {per_image:.3f} s/image, {per_image * BATCH:.1f} s scaled to {BATCH}")

try:
    import torch
except ImportError:
    sys.exit("PyTorch is not installed, so there is no comparison.")

reference = torch.nn.Conv2d(3, 32, 5)
images = torch.randn(BATCH, 3, 32, 32)
seconds(lambda: reference(images), 5)  # warm up
median = statistics.median(seconds(lambda: reference(images), 50))
print(f"PyTorch batch {BATCH}: median {median * 1000:.2f} ms ({torch.get_num_threads()} threads)")
