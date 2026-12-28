"""Estimate the energy of about 30 s of matrix multiplication with CodeCarbon.
Run: python3 codecarbon_run.py OUTDIR   (needs codecarbon and numpy)"""
import sys, time
import numpy as np
from codecarbon import OfflineEmissionsTracker

tracker = OfflineEmissionsTracker(country_iso_code="USA", output_dir=sys.argv[1])
a = np.random.default_rng(0).random((2048, 2048), dtype=np.float32)
tracker.start()
t0 = time.perf_counter()
while time.perf_counter() - t0 < 30:
    a @ a
tracker.stop()
