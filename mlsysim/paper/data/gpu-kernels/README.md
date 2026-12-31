# Measured GPU kernels

MLSys·im predicts a kernel's time from two hardware numbers: memory bandwidth, and a compute rate scaled
by an efficiency. This study measures both on 28 rented GPUs of six types, then checks how well the
roofline predicts transformer kernels with the measured numbers. It uses MLSys·im 0.3.3 at commit
cf0eee281e. This folder has the summary tables. The [archive commit](https://github.com/prawalpokharel/cs249r_book/tree/40aec19b3dfd49172733c459b6d213a35d16a8ba/mlsysim/paper/data/serving-and-kernels) has the plan, rules,
predictions, scripts, per-run records and every result.

## In short

- With measured bandwidth and compute rates, the median time error on large matrix multiplies (1,024
  tokens and up) drops from 26% to 3.0%, and 99% of those points are within 25%.
- The same inputs do not predict attention. For prefill attention, none of the 120 points on the five
  data center GPUs is within 25%. For decode attention, 39% of all points are.
- The memory-or-compute label is right on nearly every point far from the knee, but so is a fixed cutoff
  of 256 tokens that knows nothing about the GPU. Near the knee the cutoff beats the registry prediction,
  and the measured inputs beat both.

## Bandwidth and compute rate

Medians over the cards. Read bandwidth is measured with `torch.sum` over 16 GiB. The fp32 to fp8
columns are efficiencies: the mean rate of square matrix multiplies of size 8,192 and 16,384, over the
registry rate.

| GPU | Cards | Read GB/s | Share of registry | fp32 | tf32 | bf16 | fp8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H100 | 5 | 3,124 | 93% | 0.74 | 0.70 | 0.69 | 0.65 |
| H200 | 5 | 4,260 | 89% | 0.75 | 0.68 | no entry | 0.64 |
| B200 | 5 | 6,210 | 78% | 0.88 | 0.64 | 0.62 | 0.61 |
| A100 | 7 | 1,770 | 87% | 0.97 | 0.84 | 0.88 | n/a |
| B300 | 3 | 6,160 | 77% | no entry | no entry | 0.62 | 0.60 |
| L4 | 3 | 262 | 87% | 0.30 | no entry | no entry | no entry |

- MLSys·im's default efficiency is 0.5. Every measured efficiency except the L4's is above it. The L4
  runs at its 72 W power cap and reaches 0.30 in fp32.
- The A100 has no fp8 support, so its fp8 cell is n/a.
- "No entry" means the registry has no rate for that precision, so `peak_for_precision` returns the
  device's `peak_flops`. On the B300 that is 2,250 TFLOP/s for fp32 and tf32, and the measured rates are
  66 and 722. `compute_rates.csv` has the measured rates beside the datasheet rates.
- The profiler's own kernel time gives the same read bandwidth to within 0.5% on every GPU where it
  recorded kernels. BabelStream's Dot, which reports its fastest iteration, is 1.2% lower to 7.4% higher
  than the read bandwidth.
- Kernels under 5 ms are timed as replays of a CUDA graph and longer ones with CUDA events. The plan had
  this line at 50 µs. It was moved after the first A100 pilot, where events read up to 3.1 times the
  kernel's own time.

## Memory-bound or compute-bound

The test uses the four weight matrices of a Llama-3-8B and 70B layer at 1 to 8,192 tokens (M). The
measured time is flat at small M and grows linearly at large M, and the knee is where the two meet.

- On points more than a factor of 2 in M from the measured knee, the registry prediction gives the right
  bound on 2,037 of 2,040. With the measured inputs it is right on all 2,040. This is the test the plan
  declared.
- On the 544 points closer to the knee, which that test leaves out, the registry prediction is right on
  369 (68%), and on 32 of the A100's 64. With the measured inputs it is right on 512 (94%).
- A fixed rule, memory-bound below 256 tokens and compute-bound from there up, is right on all 2,040 far
  points and on 480 (88%) of the 544 near ones. So the far points do not separate a good model from a
  simple guess. The 256 was chosen after seeing the data. A cutoff of 192 gets 2,038 and 424, and one of
  128 gets 2,015 and 311.
- The measured bound comes from a curve fitted to the same timings, not from a separate measurement of
  which resource was busy.
- The registry puts the knee too early on five of the six GPUs, at a median of 0.50 to 0.66 of the
  measured M. On the L4 it is at 0.98. With the measured inputs the median is 0.93 to 1.05.

## Time

Predicted against measured time, for kernels that were not used to measure the two inputs. The registry
predictions use MLSys·im's default efficiency of 0.5:

| Kernels | Points | Median error, registry | Median error, measured inputs |
| --- | --- | --- | --- |
| Matrix multiply, M up to 16 | 680 | 25% | 12% |
| Matrix multiply, M 32 to 768 | 1,360 | 25% | 19% |
| Matrix multiply, M from 1,024 | 544 | 26% | 3.0% |
| Prefill attention | 144 | 50% | 67% |
| Decode attention | 646 | 43% | 32% |

The two measured numbers are enough for large matrix multiplies. They are not enough for attention,
except on the L4 (8.4% for prefill and 3.6% for decode). On the other five GPUs both kinds take longer
than the two numbers allow. For prefill attention the higher measured efficiency shortens the prediction,
so the error grows.

## A100 power limits

The A100s came with two power limits. The 400 W cards match the registry's TDP. In tf32, fp16 and bf16
the best 400 W card has a lower efficiency than the worst 500 W card. On the largest matrix multiplies
in these precisions the 400 W cards take 9 to 13% longer, and their lower clock accounts for that to
within about 1%.

| Power limit | Cards | Read GB/s | fp32 | tf32 | fp16 | bf16 |
| --- | --- | --- | --- | --- | --- | --- |
| 400 W | 3 | 1,775 | 0.97 | 0.77 | 0.80 | 0.82 |
| 500 W | 4 | 1,770 | 0.97 | 0.85 | 0.88 | 0.90 |

The 500 W cards all came from one provider and the 400 W cards from the other, so only the clock
comparison ties the gap to the power limit.

The other GPUs each had one limit: 700 W on the H100 and H200, 1,000 W on the B200, 1,100 W on the B300
(the registry's TDP is 1,400 W) and 72 W on the L4.

## Later MLSys·im versions

These results use the registry at cf0eee281e. The registry in MLSys·im 0.4.1 also has tf32 and fp8
rates for the L4, and nothing else these tables use is different. With those rates:

- The L4's efficiency is 0.42 in tf32 and 0.43 in fp8.
- On the 544 points near the knee, the registry prediction is right on 383 (70%), and on 91 of the L4's
  96, up from 77.
- The registry knee on the L4 is at 1.01 of the measured M.
- The registry's median error on matrix multiplies from M 1,024 is 23%. The other rows of the time table
  read the same.

## Limits

- 3 to 7 cards of each type, from two cloud providers. Only the H100 and the A100 were measured on both.
- One software stack: PyTorch 2.13.0 with CUDA 12.9.
- Attention is PyTorch's `scaled_dot_product_attention`, so part of its error belongs to those kernels.
  On each of the H100, H200 and B200 it used its Flash backend for all but 2 of its 132 attention points.
  Those two ran on cuDNN, and the prefill one was faster (13.4 µs in bf16 on the H100, against 20.5 µs
  for the same size in fp16 on Flash).
- Two decode attention points do not fit in the L4's memory and were skipped, so decode attention has 646
  points.
- The registry predictions, the grid and the analysis were frozen before the main runs. Two of the three
  400 W A100 sessions, and the split by power limit, were added after the first A100 results.
- Copies ran 1.6 times slower inside a CUDA graph on the H200 and 2.2 times slower on the B200. This was
  found after the runs, so `copy_gbs` comes from the profiler's time for a direct copy. The B300
  has no profiler time, so its copy rate is from graph replays and may be too low. No other result uses
  it.
- Among the PyTorch kernels, read is not the fastest on every GPU. A copy is 1% faster on the H200, 3% on
  the B200 and 12% on the B300.
- The profiler recorded no kernels on the B300, so its times are not checked against it.

## Files

| File | What it has |
| --- | --- |
| `bandwidth.csv` | Read, triad, copy and BabelStream bandwidth of each GPU, and the uBenchX value where there is one |
| `compute_rates.csv` | Square matrix multiply rates, registry and datasheet rates, efficiency. `fp8_slowacc` is fp8 without fast accumulation |
| `knees.csv` | Measured and predicted knee of every matrix, model and precision |
| `labels.csv` | Points where the predicted bound matches the measured one, far from the knee and near it |
| `prediction_errors.csv` | Predicted over measured time for each GPU and kernel group |
| `a100_power_limits.csv` | The A100 results by power limit |
| `cards.csv` | Each card's provider, power limit, driver and telemetry. `flagged_share` is the share of timed points with a thermal or hardware slowdown. `power_cap_share` is the mean share of samples at the power cap |

The archive's `tools/build_tables.py` builds these files from its frozen results.
`tests/paper/test_kernel_and_serving_data.py` checks the tables above against them.

BabelStream numbers are based on BabelStream v5.0 with non-default array sizes. Its license asks that
results from runs outside its Run Rules be labeled this way.
[BabelStream](https://github.com/UoB-HPC/BabelStream) is by the University of Bristol HPC group. The
uBenchX values come from the mem_bw test of uBenchX, the microbenchmark suite of
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) by SemiAnalysis, under Apache 2.0.
