# Measured tensor-parallel decode steps

Decode step times of Llama models in vLLM on 1 to 8 GPUs with tensor parallelism (TP), next to
MLSys·im's predictions. They come from two tests, on H100, H200 and A100 machines with NVLink, in
fp16. This folder has the summary tables. The [archive commit](https://github.com/prawalpokharel/cs249r_book/tree/138a9fb00a8d638064ee90805ae32dd150bfb371/mlsysim/paper/data)
has the plans, rules, predictions, scripts, per-run records and every result.

## Results

A decode step has a cost that does not shrink as GPUs are added. The fit is T(k) = a + b x P0(k) over
k = 2, 4 and 8 GPUs, where P0 is the time to read the weights at full memory bandwidth and a is the
fixed cost. Each point is weighted by 1/T². Batch 1, in ms, one value per run:

| Model | GPU | vLLM | Fixed cost a | GPU waits for the host | GPU time | GPU time per layer |
| --- | --- | --- | --- | --- | --- | --- |
| Llama-3.1-8B | H100 | 0.6.4.post1 | 2.76, 2.77 | 1.03, 1.05 | 1.73, 1.72 | 54, 54 µs |
| Llama-3.1-8B | H200 | 0.6.4.post1 | 2.90, 2.95 | 1.07, 1.11 | 1.83, 1.84 | 57, 57 µs |
| Llama-3.1-8B | A100 | 0.6.4.post1 | 3.48, 3.45 | 1.52, 1.49 | 1.96, 1.97 | 61, 61 µs |
| Llama-3.1-70B | H100 | 0.6.4.post1 | 5.58, 5.54 | 1.09, 1.10 | 4.49, 4.44 | 56, 56 µs |
| Llama-3.1-8B | H100 | 0.35.0 | 1.65, 1.66 | 0.04, 0.04 | 1.61, 1.62 | 50, 51 µs |
| Llama-3.1-70B | H100 | 0.35.0 | 4.35, 4.21 | 0.03, 0.04 | 4.31, 4.17 | 54, 52 µs |

- The runs in this table are from the second test and used CUDA graphs. Before an engine was measured, a
  check confirmed that each added decode step replays exactly one graph on every rank
  (`gpu-tp-followup/RULES.md` in the archive).
- In the first test, on vLLM 0.6.4.post1, a fixed cost fits 24 of 27 combinations of GPU, model and batch
  size. A constant fraction of peak bandwidth fits none (`tp_scaling.csv` in the archive).
- The newer engine removes the wait for the host and leaves the GPU time.
- In the profiles of 70B on 0.35.0, AllReduces are 20 to 22% of the fixed GPU time. Most of the rest is
  time in matrix multiply, attention and other kernels that does not shrink with TP. About 0.6 ms is idle
  time between kernels.
- The split into host wait and GPU time is descriptive in the last three rows, with no declared rule. The
  split by kind of kernel was chosen after the results were read.

## One time per layer

`ServingModel` has an optional time per layer, `layer_overhead_ms`, which is zero by default. The fixed
cost of 8B at batch 1 on the H100, divided by its 32 layers, gives a value for it. `layer_cost.csv` adds
this value to the `ServingModel` step split ideally over the GPUs, and compares the sum with steps
that did not set it. This comparison was also chosen after the results were read. Median error at batch
1, with the largest in parentheses:

| vLLM | `layer_overhead_ms` | Compared with | With it | `ServingModel` alone | With AllReduces only |
| --- | --- | --- | --- | --- | --- |
| 0.6.4.post1 | 0.086 | 13B and 70B on 2 to 8 GPUs of three types, 18 steps | 5.6% (16%) | 52% (85%) | 47% (72%) |
| 0.6.4.post1 | 0.086 | 8B on 2 to 8 H200s or A100s, 6 steps | 12% (19%) | 72% (88%) | 66% (75%) |
| 0.35.0 | 0.052 | 70B on 2 to 8 H100s, 10 steps | 7.3% (9.2%) | 33% (48%) | 30% (37%) |
| 0.35.0 | 0.052 | 8B on one H100, 2 steps | 0.4% (0.4%) | 25% (25%) | 25% (25%) |

The last column adds MLSys·im's AllReduce time. The fixed cost already has the AllReduces in it, so do
not add both. At larger batches these values are too low (batch 16 and 64 on 0.6.4.post1, batch 64 on
0.35.0).

Related results: [LIMINAL](https://arxiv.org/abs/2507.14397) fits a time per layer to the active GPU time
of vLLM on 8 H100s, over batches 1 to 128, and finds 95 to 138 µs. NVIDIA
[reports](https://developer.nvidia.com/blog/optimizing-for-low-latency-communication-in-inference-workloads-with-jax-and-xla/)
AllReduces at about 23% of the decode latency of Gemma2 on 8 H100s.

## Limits

- One machine for each GPU type in the first table. The wait for the host depends on the CPU: H100
  machines with another CPU model gave 1.33 and 1.45 ms for 8B. Those runs failed one of the checks.
- Offline batches of fixed size, Llama models, one node, two vLLM versions. 0.35.0 also has newer
  PyTorch, CUDA and NCCL versions.
- The questions, predictions and analysis of the second test were committed before its main runs. Three
  of its checks changed after the pilot runs. Under the checks as first written, no run would
  have counted for the split between host and GPU. The archive's `HISTORY.md` lists every change.

## Files

| File | What it has |
| --- | --- |
| `summary.csv` | First test: the step time of every configuration, the predictions and the board energy |
| `steps.csv` | Second test: step time, GPU time and host time of every configuration and run |
| `host_share.csv` | Second test: the fits behind the first table |
| `profiles.csv` | Second test: GPU time by kind of kernel |
| `layer_cost.csv` | The comparison in the second table |

In these files, `H100-A` is the H100 machine of the tables, `H100-B` the machines with another CPU
model, `v064` and `v035` the two vLLM versions, and `f1` the 8B fits on 0.6.4.post1. They are copies of
the archive's files. `tests/paper/test_tp_decode_data.py` recomputes both tables from them. The profiler
traces are too large for git and are available on request.
