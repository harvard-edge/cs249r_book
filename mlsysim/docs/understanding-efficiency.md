---
title: "Understanding the Efficiency Parameter"
subtitle: "Choosing and checking the compute rate in a roofline model."
---

A device specification gives a peak operation rate for a particular precision. A kernel can sustain a smaller rate. The `efficiency` input sets the fraction of peak that a compute term can use.

## What efficiency changes

For a workload with $F$ floating-point operations, a device peak rate $P$, and compute efficiency $\eta$, the modeled compute time is

$$
T_{\mathrm{compute}} = \frac{F}{\eta P}.
$$

A smaller $\eta$ makes this term larger. The single-device roofline also computes a memory time from bytes transferred and available bandwidth. It takes the larger of the two times and adds the configured overhead. When memory time dominates, changing $\eta$ can leave total latency unchanged. [Single-device model](math.qmd)

```python
from mlsysim import Engine, Hardware, Models

for efficiency in (0.35, 0.50):
    profile = Engine.solve(
        model=Models.Vision.ResNet50,
        hardware=Hardware.Cloud.A100,
        batch_size=32,
        precision="fp16",
        efficiency=efficiency,
    )
    print(efficiency, profile.latency_compute.to("ms"), profile.latency_memory.to("ms"))
```

Here both values are assumptions for a sensitivity check. A change in the predicted bottleneck between them would give you a reason to measure the sustained rate more closely.

## Calibrating from a timing

Choose the device variant, precision, operation count, kernel implementation, and shape. Time a compute-limited region after warmup. For a region containing $F$ operations and taking $t$ seconds on one device with peak rate $P$ operations per second, the implied $\eta$ is $F/(tP)$. The operation-count convention must match the convention behind the peak rate.

A whole training step can include communication, data transfers, and pipeline stalls. Dividing model FLOPs by the elapsed step time gives a utilization figure for that interval. Feeding that figure back into a solver that separately charges those stalls can count their cost twice. Batch-one decode presents a similar problem when memory transfers determine the elapsed time.

Record the timed region, model version, software configuration, and the fitted value. Hold that value fixed for a second run before reporting predictive accuracy. Moving to another GPU, kernel, precision, or batch shape can change the sustained fraction enough to alter the result. If you lack a matching measurement, report a range of assumed values and show the effect on the output.

## Published examples

The [calibration report](empirical-calibration.md) gives the inputs for the A100 and H100 ResNet-50 training examples. Each uses its own fitted efficiency. The [accuracy guide](accuracy.qmd) explains the scope of those references, and [Getting Started](getting-started.qmd#adjusting-the-efficiency-parameter) lets you vary the input in a working example.
