# MLSys·im

MLSys·im estimates how long a machine learning workload takes and how much
device memory it needs. A laptop can run the calculation for a GPU using
the GPU’s compute rate, memory bandwidth, and capacity. The *Machine Learning
Systems* textbook uses the library for its worked examples.

Install with Python 3.10 or later.

```sh
python -m pip install mlsysim
```

## How batch size affects inference

Consider ResNet-50 classifying images on an NVIDIA A100. In the model, each
batch reads the network’s weights from device memory once. Each image adds
arithmetic and memory traffic for intermediate results. As the batch grows,
which takes longer, the arithmetic or the memory transfers?

```python
import mlsysim as sim

resnet = sim.Models.Vision.ResNet50
a100 = sim.Hardware.Cloud.A100

for batch in (1, 32):
    profile = sim.Engine.solve(
        model=resnet,
        hardware=a100,
        batch_size=batch,
        precision="fp16",
        efficiency=1.0,
    )
    print(batch, profile.bottleneck)
```

The example prints `1 Memory` and `32 Compute`. For one image, moving data
takes longer than the arithmetic. For 32 images, the arithmetic takes longer.
These estimates use the A100’s peak FP16 throughput and memory bandwidth, so
they are idealized calculations and not measured run times. The default `efficiency` of 0.5 is a placeholder. The [accuracy page](https://mlsysbook.ai/mlsysim/accuracy.html)
compares estimates with published measurements and reports the error in each case.

## What it is and is not

MLSys·im is a first-principles estimator. Each answer follows from a short
formula and published specifications, so a student can redo it by hand. Its
estimates leave out the time a server waits to fill a batch, the software
overhead of a real framework, and scheduling. It is not a profiler, a
benchmark, or a simulator that follows individual requests, and it has no
measured error for a workload that nobody has timed. When a decision depends
on the number, measure it or use a published benchmark. The package is alpha,
and interfaces and defaults can change between minor releases.

## Training and serving

`TrainingMemoryModel` estimates how much memory each accelerator needs for a
training run. `DistributedModel` estimates how long a training step takes
when the work is split across devices. For language model inference,
`ServingModel` estimates the time to the first output token and the interval
between subsequent tokens. All three are available from `mlsysim.solvers`.

The [getting-started guide](https://mlsysbook.ai/mlsysim/getting-started.html)
walks through a calculation. The [Python API guide](https://mlsysbook.ai/mlsysim/choosing-an-api.html)
describes the inputs and units for each model.
