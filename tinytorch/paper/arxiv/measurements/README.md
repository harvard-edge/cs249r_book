# Measurements quoted in the paper

Each JSON file holds the raw samples of one run, with the time, versions, and machine load where recorded. Unless noted, runs were made on December 28, 2026, on an Apple M5 Max while other programs were running.

| Files | Script | Used in |
|---|---|---|
| `timing_run1.json`, `timing_run2.json` | `time_caching_and_im2col.py` | Section 5.3, caching figure and `im2col` comparison |
| `caching_control_run1.json` | `time_caching_without_recording.py` | Section 5.3, check that skipped gradient recording does not explain the gain (made December 29, 2026) |
| `conv_run1.json` | `time_conv2d.py` | Section 5.2, comparison with PyTorch |
| `fault_*.json` | `train_with_faulty_gradients.py` | Section 3.9, table of faulty gradients |
| `checkpoint_run1.json`, `checkpoint_run2.json` | `checkpoint_extension.py` | Section 6.2, activation checkpointing (made December 30, 2026) |

Run `tito dev export --all` first. From `tinytorch/`:

```bash
C=$(git rev-parse HEAD)
python3 paper/arxiv/measurements/time_caching_and_im2col.py . timing.json $C
python3 paper/arxiv/measurements/time_caching_without_recording.py . control.json $C
python3 paper/arxiv/measurements/time_conv2d.py . conv.json $C
python3 paper/arxiv/measurements/train_with_faulty_gradients.py . 0.1 0 fault.json
PYTHONPATH=$PWD python3 paper/arxiv/measurements/checkpoint_extension.py checkpoint.json $C
```

The script for faulty gradients takes the factor applied to the filter gradients and a seed for the order of the training data. Timings vary from run to run.
