# Should an image classifier ship in INT8?

A camera sends one image at a time to a classifier. The deployment team wants a shorter wait for the predicted class. A colleague proposes quantizing weights and activations to eight bits. Decide whether to release the change on your target machine. A low-contrast image still needs the right label, and a smaller model file can still take longer to answer.

Work in pairs. Bring Python, familiarity with inference and top-1 accuracy, and a CPU laptop or a course GPU. Start with the book’s [model compression chapter](../../../books/vol1/10_model_compression/10_model_compression.qmd) and [TinyTorch’s quantized linear layer](../../../tinytorch/book/_listings/15_quantization/QuantizedLinear_forward.qmd). Trace one value through rounding, clipping, dequantization, and the matrix multiplication. Which steps change the prediction? Which step determines the arithmetic the processor executes?

## Start with a reference you can check

From the repository root, use the MLPerf EDU environment to fetch the official MLPerf Tiny float ResNet8 checkpoint and its CIFAR-10 evaluation images. Save the reference report and its provenance manifest.

```bash
cd mlperf-edu
uv sync --locked
uv run mlperf fetch --workload image-classification --profile max
MLPERF_EDU_IMAGE_CLASSIFICATION_PRECISION=float32 \
  uv run mlperf run --workload image-classification --profile max --device cpu \
  --output-dir submissions/quantization-reference
```

Reuse the checkpoint loader, image transform, and official 200 test indices from the reference runner. It takes raw RGB values in the range 0–255, as float32 tensors in NCHW order. Dividing by 255 changes the experiment. The reference report times repeated offline passes. Collect new paired samples for the camera’s single-image latency. [Workload contract](../../../mlperf-edu/registry/suites/vision/image-classification.yaml) · [Reference runner](../../../mlperf-edu/src/mlperf/runners/vision.py)

## Freeze the decision before testing

1. **Predict a bottleneck.** Name the operation you expect to improve and one reason the caller might see little benefit. State what trace event or timing comparison would change your mind.
2. **Choose the data.** Fetch the CIFAR-10 **training** split separately, for example with `torchvision.datasets.CIFAR10(train=True, download=True, root=...)`. Use a fixed seed to select 512 training images for calibration and another 128 for checking the export and debugging. Save their split-qualified IDs and image hashes, and check for overlap with the official evaluation images. Use the same raw-pixel transform throughout. [CIFAR-10 splits](https://www.cs.toronto.edu/~kriz/cifar.html)
3. **Define the hard slice.** For each image, average its RGB channels per pixel and compute the spatial standard deviation of those means. Fix the low-contrast threshold at the 25th percentile of this statistic on the calibration set. On the official test IDs, select every image at or below that threshold. Record the threshold, IDs, and slice size before examining predictions.
4. **Write down the release rule.** For this exercise, the candidate must meet the workload’s 85% overall top-1 gate, lose at most five percentage points of slice accuracy against the matched float model, and lower single-image p95 caller latency. These are acceptance criteria. Report uncertainty, and recommend further measurement if the sample cannot distinguish passing from failing. Keep the candidate and all scales frozen once you open the official test results.

## Build two engines from one checkpoint

Export the loaded float model in evaluation mode with input name `images`. Build the float baseline and the INT8 candidate in the **same runtime** on the **same device**. Match graph inputs and outputs, shapes, thread counts, optimization settings, and transfer policy. Record any effective precision change such as TF32. On the 128 debugging images, compare the exported float scores and top-1 labels with the reference runner using a numerical tolerance you declare in advance. Resolve mismatches before attributing a difference to quantization.

Produce a statically calibrated candidate. Use training images to estimate activation ranges, specify weight scales per output channel for supported convolutions, and record the quantization range, zero points, and rounding rule. Save the scales and exported graph. With one early convolution, record the fraction of debugging activations outside its calibrated range. Inspect an example that clips and the resulting error. If none clips, show the largest observed error and its input. TinyTorch’s teaching implementation rounds and dequantizes values before multiplying in floating point. It gives a control for numerical error. A deployment engine supplies execution evidence.

| Target | Implementation and dispatch check |
| --- | --- |
| NVIDIA GPU | Build the float TensorRT engine from the float graph. Build the INT8 engine from a second graph containing explicit quantize/dequantize (Q/DQ) nodes. Run both on the assigned GPU. Build with detailed profiling verbosity, save the engine layer information, and capture a separate profile. Locate the first convolution and one residual block in both runs. Cite their fused layer or kernel names, input formats, and conversion boundaries. Use “unknown” wherever the evidence leaves the arithmetic precision unresolved. [TensorRT quantization](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) · [TensorRT profiling](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html) |
| CPU laptop | Use ONNX Runtime’s CPU execution provider for both models. Pass calibration batches as dictionaries keyed by `images` to a `CalibrationDataReader`. Use `quantize_static` with `QuantFormat.QDQ` and per-channel weights. Enable session profiling and save the optimized model. Find the executed convolution operators, their provider, and any float fallback or conversion. Scope the release decision to that CPU and thread configuration. [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) · [Profiling tools](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html) |

If a target cannot execute the candidate, save the unsupported operator, device, and runtime message. Use the CPU path for a complete local comparison. A class with a staff-captured GPU packet can instead analyze its paired traces, raw timings, per-image predictions, and memory records. Identify which evidence you collected and which the instructor supplied. The instructor must supply the GPU recording for this route.

## Measure what the caller receives

| Measurement | What to collect |
| --- | --- |
| Quality | Run one scoring function over the same test IDs and dataset labels for both engines. Save ID, label, each top-1 prediction, and slice membership. Report correct/total, accuracy, and the paired difference for all images and for the slice. Count flips in each direction. Compute a paired interval by resampling image IDs together. Repeated timing passes add no new labeled images. An empty slice yields an unresolved gate. |
| Caller latency | Warm both engines on each batch shape, then turn profiling off. Time from a ready host tensor to a class ID returned to the host. Include input transfer, conversion, the forward pass, argmax, and result transfer. Synchronize outstanding device work before starting and at completion. Interleave matched runs on identical image orders, alternating which engine goes first. Retain each request time, run ID, and order. Report median and p95 in milliseconds and uncertainty for the p95 difference by resampling paired runs. Record model loading and calibration separately. |
| Memory | Count bytes in each deployable artifact, including external weight files and scales. In fresh processes, record the footprint before loading, after loading, and at peak during inference, with the measurement tool and scope. On GPU, include engine context, workspace, and live buffers where visible. On CPU, report process resident memory and its sampling limits. A weight-size calculation is a model estimate. Mark an unavailable runtime peak as unmeasured. |

Take one more measurement that could disprove your explanation. For a conversion-bound diagnosis, compare caller latency with a synchronized, device-resident forward pass. For a launch-bound diagnosis, repeat the matched comparison in batches of 32 and report both batch latency and images per second. Retain the single-image result as the release criterion. An unsupported kernel, a slowdown, a tie within uncertainty, or a quality regression can each justify keeping the float engine.

## Hand in a decision another pair can reproduce

Submit the dated prediction, conversion code and commands, data IDs and hashes, device and runtime versions, model hashes, scales, and raw evidence. Include one command that recomputes your tables. In a short release note, identify the decisive request timing, trace event, and slice result. Explain what would reverse the decision. A classmate should be able to reconstruct a reported accuracy directly from the saved predictions.

Code written with an assistant is welcome. You earn credit for your prediction, the controls that make the comparison fair, your interpretation of a specific trace event, and the recommendation you can defend. For individual credit, the instructor changes the batch size or camera input distribution. Predict the effect before inspecting the fresh run or staff-provided capture. Point to evidence that supports or overturns your prediction. A supported decision to keep the original earns full credit. [Course rubric](../assessment.md)
