# Predictions against public serving measurements

MLSys·im's prefill and decode predictions for Llama-3.3-70B FP8, next to public measurements from
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) by SemiAnalysis. The measurements are
official InferenceX results from its public API, from October 2025, with vLLM and TensorRT-LLM on H100,
H200, B200, MI300X and MI325X. They are used under Apache 2.0, and SemiAnalysis confirmed by email that
the license covers this data. Thanks to the InferenceX team. The study uses MLSys·im 0.3.3 at commit
cf0eee281e. The plan, the code and the predictions without a fitted input were frozen before the
comparison ran. The [archive commit](https://github.com/prawalpokharel/cs249r_book/tree/40aec19b3dfd49172733c459b6d213a35d16a8ba/mlsysim/paper/data/serving-and-kernels) has them, with every result.

## One GPU: H200, B200, MI300X and MI325X

82 configurations for time per output token (TPOT) and 70 for time to first token (TTFT). Ratios are
geometric means, and below 1 means the prediction is faster than the measurement. The H100 has no row
here, because its smallest InferenceX configuration uses 2 GPUs.

The plan left out some of the 96 one-GPU configurations: 6 used to fit the efficiency, 8 whose requests
do not all fit in memory, and for TTFT 12 where TensorRT-LLM delays prefills by design. On the last two
groups the as-shipped TTFT is far too low, at about 0.01 and 0.15 of the measurement.

| Inputs | TPOT, predicted / measured | Median error | TTFT, predicted / measured | Median error |
| --- | --- | --- | --- | --- |
| As shipped | 0.48 | 50% | 0.61 | 32% |
| With the time per layer | 0.62 | 34% | 0.61 | 32% |
| And uBenchX bandwidth | 0.74 | 17% | 0.61 | 32% |
| And efficiency fitted on serving data | 0.74 | 17% | 0.73 | 26% |
| And the prefills between decode steps | 0.93 | 6.9% | 0.73 | 26% |

- As shipped, the predictions leave out the time per layer, queueing and the prefills of other requests.
  They are faster than the measurement on every TPOT row.
- Two measured inputs, declared before the comparison, close most of the gap at low concurrency: 0.052 ms
  per layer from `../gpu-tp-decode` and the bandwidth from the mem_bw test of uBenchX, InferenceX's own
  microbenchmark suite. At concurrency 4 the median TPOT error is 4.5%.
- Every decode step is memory-bound, so the efficiency changes TTFT and leaves TPOT alone.
- The rest of the gap grows with concurrency, to a median error of 33% at 64 and 38% on the two rows at
  128. Part of it is the time per layer, which was measured at batch 1 and is too low at batch 64.
  Another part is the prefills that run between decode steps. Adding those brings the median error over
  all rows to 6.9%. That term is outside MLSys·im, and it uses the efficiency fitted on serving data.

## 2, 4 and 8 GPUs

The predictions split the work ideally and leave out the collectives. With the time per layer and uBenchX
bandwidth, the median TPOT errors are 21%, 29% and 35%. As shipped they are 59%, 71% and 82%.

## H200 and B200 with kernel-measured inputs

The last comparison takes bandwidth and fp8 efficiency from `../gpu-kernels`, so no input is fitted on
the InferenceX measurements. The time per layer is still the one from `../gpu-tp-decode`. The rules were
frozen before the kernels were measured. The comparison covers the rows on one H200 or B200, and each
cell is the median error:

| Metric | Rows | As shipped | With the time per layer | And uBenchX bandwidth | And efficiency fitted on serving data | Time per layer and kernel-measured inputs |
| --- | --- | --- | --- | --- | --- | --- |
| TPOT | 54 | 43% | 23% | 11% | 11% | 8.5% |
| Throughput per GPU | 54 | 74% | 28% | 13% | 13% | 8.9% |
| TTFT | 42 | 30% | 30% | 30% | 26% | 43% |

- For TPOT the kernel-measured inputs have a median error of 6.6% up to concurrency 16 and 28% from 32
  up, where the predictions are too fast, at 0.70 of the measurement. Only the measured bandwidth matters
  here.
- Against uBenchX the TPOT gain is small, and at concurrency 4 there is none (3.6% against 3.4%). The
  kernel-measured bandwidth is 6% lower on the B200 and 1% lower on the H200. That slows predictions
  that were too fast, so it may partly make up for the missing prefills.
- TTFT gets worse than as shipped. The measured efficiency is 0.61 to 0.64. The efficiency that fits TTFT
  is 0.37 to 0.57, and it also absorbs time outside the kernels.

## Limits

- One model, one precision, and engine versions from October 2025.
- The time per layer was measured with vLLM 0.35.0 on H100s in fp16, and is used unchanged for every
  engine and GPU here.
- The results of the first comparison, with the fitted efficiencies, were known when the second one was
  designed.
- At cf0eee281e the registry has no fp8 rate for the MI325X, so its predictions use the fp16 peak. The
  registry in MLSys·im 0.4.1 has one. With it, the first three rows of the one-GPU table give a TTFT of
  0.53 of the measurement and a median error of 44%. TPOT and the H200 and B200 table do not change.
- The kernel-measured GPUs are different machines from the ones InferenceX used.
- Rough ratios for some rows outside the study window had been seen before the freeze, so the as-shipped
  TPOT level was partly known in advance.

## Files

| File | What it has |
| --- | --- |
| `summary.csv` | Predicted over measured for every set of inputs except the kernel-measured one, by device and engine, by concurrency, by number of GPUs, and for the rows left out. Variant V1h uses 0.086 ms per layer, from an older vLLM version |
| `kernel_inputs.csv` | The H200 and B200 comparison with kernel-measured inputs, for all rows, up to concurrency 16 and from 32 |

The archive's `tools/build_tables.py` builds these files from its frozen results.
`tests/paper/test_kernel_and_serving_data.py` checks the tables above against them.
