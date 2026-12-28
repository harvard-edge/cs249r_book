# Changelog

<!--
Format note
===========
Each release entry follows the structure below. The mlsysim-pypi-publish
workflow extracts the `## vX.Y.Z (YYYY-MM-DD)` section and wraps it with
install, links, and an "About MLSys·im" footer to produce the GitHub
Release body. Omit any section that has no entries for a given release.

    ## vX.Y.Z (YYYY-MM-DD) — Optional Short Theme

    [Narrative opening — 1–3 sentences describing the release.]

    ### Highlights
    [Optional; 2–4 bullets for feature+ releases.]

    ### Solvers, Models & Taxonomy
    ### Hardware Registry
    ### Workload & Model Registry
    ### CLI
    ### Python API
    ### Documentation
    ### Packaging & Dependencies
    ### Bug Fixes
    ### Internal

    ### Breaking Changes    (only if present)
    ### Security            (only if present)
    ### Deprecations           (only if present)

    ### Contributors
    - @profvjreddi
-->

## v0.4.1 (2026-12-28)

This patch corrects protected-memory sizing and shared-prefix storage. It adds
three equations and an exact model count alongside the existing size class.

### Python API

- `calc_critical_batch_tradeoff` returns the step and sample counts relative
  to their minima for a fixed training target (McCandlish et al., 2018).
- `calc_prefix_hit_rate` divides total reused prefix tokens by total input
  tokens across requests.
- `calc_fixed_priority_response_time` counts higher-priority releases until
  the response time converges or exceeds the deadline.
- `Models.Language.Llama2_7B.exact_parameters` gives 6,738,415,616 parameters
  from the published configuration. `parameters` retains the nominal 7B count.

### Bug Fixes

- 400G pluggable optics are now $500 and 10 W per module, with two modules per
  link. `OpticsPerModuleUsd` is new, `OpticsPerLinkUsd` is now $1,000, and
  `OpticsPluggable400G` is now 10 W. The 20,000 spine links of a 10,000-GPU
  cluster cost $20M and draw 400 kW, as Volume II states.
- The four SGX scenarios use the reported 98.041856 MB usable EPC within the
  128 MiB reservation. The weight shares change as follows.

  | Model | Precision | Previous share | New share |
  |---|---|---:|---:|
  | ResNet-50 | FP32 | 0.761659 | 1.042699 |
  | ResNet-50 | INT8 | 0.190415 | 0.260675 |
  | ResNet-18 | FP32 | 0.348687 | 0.477347 |
  | ResNet-18 | INT8 | 0.087172 | 0.119337 |

  ResNet-50 FP32 weights exceed the usable EPC even before activations.
- `ChatbotSharedSystemPrompt` uses 8 KV heads instead of 64. The KV width
  falls from 8,192 to 1,024. Unshared storage falls from 6,553.6 GB to
  819.2 GB and shared storage from 1,315.96288 GB to 164.49536 GB.
- `Gpt3ShardedUnlearning` uses the independent-trial probability functions.
  The untouched probability changes from 4.317124741065786e-05 to
  4.3171247410658195e-05 through floating-point rounding. Expected shards
  touched and daily retraining cost retain their previous values.
- The ring AllReduce description now gives the registered $50M cluster cost
  instead of $300M.

## v0.4.0 (2026-12-24)

This release corrects calculations across serving, training, networking, and
robotics, so some answers move. Recompute stored results when upgrading a
course exercise, experiment, or capacity plan from 0.3.3. **Bug Fixes** lists
each change that can alter a number.

### Highlights

- Every calculation, solver, and scenario documents its equation, its assumptions,
  and what it leaves out, with an example that runs in the tests.
- New guides start from a question: size a serving deployment, estimate cost per
  token, choose a training layout, or model your own machine.
- *How accurate is it?* compares the package with published measurements, and
  *Assumptions* lists the defaults that move an answer most.
- Results no longer depend on the unit an input is written in when a budget is
  met exactly.

### Hardware Registry

- Every device declares the numeric format of its headline rate
  (`ComputeCore.peak_precision`); `peak_precision_assumed` marks a format the
  vendor does not name (Apple A17 Pro, M2). Unknown format names are rejected.
- Corrected entries: Gaudi 3 BF16/FP8 1,678 TFLOP/s (Intel white paper Rev. 2
  and later); MI300X sparse FP16/BF16 and FP8/INT8 2,615; GB200 NVL72 13,392 GiB
  HBM; Cerebras CS-3 27 kW and a 150 GB/s MemoryX injection bound (twelve
  100 GbE ports; was 1.2 TB/s); d-Matrix Corsair rates in MXINT8 TOPS;
  DGX Spark 140 W (GB10 chip TDP); STM32F4 capacity is its 1 MiB flash;
  iPhone 15 Pro battery 12.7 Wh. Pixel 8 and Snapdragon 8 Gen 3 NPU rates are
  marked as estimates.
- Corrected against opened sources in the release audit: `Hardware.Tech.Memory.DDR4_3200`
  is one 64-bit channel at 25.6 GB/s (was 51.2, two channels); RoboTaxi storage
  is 256 GB (was 256 GiB); B300 lists NVLink 5.0 at 1,800 GB/s bidirectional.
- Added the A100 80 GB PCIe card, per-stack HBM1, HBM3E, and HBM4 interfaces,
  TensorCores per TPU v4 chip, compute dies per B200, and the DGX H100 height
  in rack units.

- Corrected from vendor documents: DRIVE Thor memory bandwidth 273 GB/s
  (was 546) and 256 GB storage; HGX H100 EPYC host memory bandwidth 921.6 GB/s for
  two sockets (was one); Harmonic Drive CSG-17-50 peak torque 44 N·m,
  CSG-20-100 rated torque 52 N·m, and the CSG input inertias; AK80-9 inertia,
  resistance, and peak current; Spot mass; Ouster OS1-64 range on a 10% target.
- Added FP8, INT8, and FP32 rates for MI325X, INT8 for B300 and A100 PCIe, and
  TF32 for A100 PCIe. These requests used to return the FP16 rate.
- `Meta_Llama3_16K_H100` uses RoCE, the network Llama 3 405B trained on.

### Workload & Model Registry

- AlexNet `feature_map_elements` is 932,264, from the channel widths of the
  cited paper (was 733,032, the TorchVision variant). AlexNet estimates limited
  by memory traffic rise by up to 27%, and its saved training activations
  rise by the same share.
- GPT-2 Small records its 1,024-token context and cites the OpenAI release
  report for 124M parameters.
- Stable Diffusion v1.5 costs 677.4 GFLOP per denoising step (was 20), from
  the 338.7 GMAC U-Net count in arXiv:2305.15798.
- Diffusion Policy (Push-T) has 278M parameters (was 16M).
- Added ResNet-50 ImageNet top-1 accuracy (torchvision V1 weights).
- Added language models: OPT-175B, BLOOM-176B, Megatron-Turing NLG 530B, GPT-J 6B,
  T5-11B, DistilBERT, Mistral 7B, Mistral-7B-Instruct-v0.2, and Qwen2.5-7B-Instruct.
- Added robot policies: RT-2 (PaLI-X 55B and 5B), pi0, GR00T N1 2B, and the two
  Helix systems. `EmbodiedWorkload.action_rate` records a published action rate.
- Added evaluation sets: SWE-bench Verified and Lite, MMLU, and HumanEval; plus the
  BridgeData V2 sample rate, the full Speech Commands v2 size, and the number of
  source datasets in Open X-Embodiment.
- Added the Franka Research 3 arm, HBM stacks per P100, TPU v4 chips per cube, and
  the compute doubling time of notable models since 2010.

### Python API

- `HardwareNode.peak_for_precision` looks up the requested format and its
  `_dense` alias before any 16-bit proxy, and `strict=True` returns only a
  rate registered for that format (else None, never a proxy or exception).
- `WeightStreamingModel.solve(compute_precision=...)` names the compute
  ceiling separately from the storage format.
- `Engine.solve` checks an execute-in-place MCU's training state against SRAM;
  LoRA keeps the frozen base weights in flash.
- `record_solve` runs a solver and saves the result with its inputs, their
  sources, and any warnings; `replay_record` runs the saved inputs again.
- `ParallelismOptimizer.solve(accept=...)` searches only layouts that meet a limit.
- `DSE` constraints accept a unit, as in `latency <= 50 ms`. A bare threshold
  raises when candidates report the metric in different units.
- `Pipeline.run` warns about an input no stage accepts.
- `NetworkRooflineModel.solve` takes `batch_size` and `seq_len`.
- `Sourced` values, and the fleets and fabrics that hold them, can be copied
  and pickled.
- Functions that need SciPy name the `mlsysim[opt]` extra when it is missing.
- `PlacementOptimizer.solve(regions=None)` tries every registered grid.
- `ServingModel` rejects cached or chunked prefill with bidirectional attention;
  `TargetMaskModel` rejects a response with no token before it; `ModelCallModel`
  rejects negative token counts; `Engine.solve` explains a string argument.
- `HierarchicalAllReduceModel` rejects a single GPU; `calc_sprt_boundaries`
  rejects error rates that make its boundaries cross;
  `calc_break_even_acceptance` rejects a policy that never succeeds.
- Every solver result survives a JSON round trip. Infinite values are written as
  the string `"Infinity"`; they used to become null. Saved Celsius
  temperatures load with the Pint releases that Python 3.10 and 3.11 install.
- The source archive includes every file that its own tests read.
- `import mlsysim` parses its notation files with libyaml when available.

### CLI

- The CLI writes UTF-8 on legacy output streams so tables render without encoding errors.
- `mlsysim --version` prints the version, and `optimize` names its objective and unit.
- `optimize placement` tries every registered grid (it tried three), accepts
  `--region`, and bills energy at the utilization the job reaches, as `eval` does.
- `optimize parallelism` prices communication the way `eval` does, without
  overlap, so both commands report the same step time for one layout.
- The text scorecard prints latency, throughput, and utilization.
- `eval` rejects flags that a plan file would override, validation errors name
  the field, and bracketed names print as written.
- `zoo` fits an 80-column terminal.
- `optimize parallelism` honors the plan's limits on step latency, throughput,
  and MFU, and exits with code 3 when no layout meets them.
- JSON output lists the warnings a command raised, such as a precision that ran
  at another format's rate.
- An unknown model or hardware name suggests near matches and a YAML file.
- Plan files reject a repeated key and a true or false where a number belongs.
  Both used to change or drop a limit without a message.
- `eval` on one device warns when generating text at the plan's context length
  would need more KV cache than fits; its scorecard covers one forward pass.
- `serve -o json` no longer rounds `tokens_per_sec` and `memory_utilization`.

### Bug Fixes

These corrections change results.

**Serving**

- `ServingCapacityModel` reports a deployment infeasible when one request at
  `max_seq_len` does not fit on a replica, and rejects an `output_tokens`
  longer than the request.
- `BatchingOptimizer` uses the queue convention of `ServingCapacityModel`, so
  both report one P99. An infeasible search returns an infinite P99, not 0 ms.
- `ServingCapacityModel` charges prefill for the prompt only. It used to include
  the reply, which does not exist yet, and could ask for one replica too many.
- `BatchingOptimizer` prices decode and memory with the KV cache of the finished
  request, prompt and reply. It used to stop at the prompt and overstate the batch.
- `ServingModel` reads the KV cache of earlier tokens during prefill, which slows
  short follow-ups to a long cached prefix and chunked prefill of long prompts. It
  warns when a request is longer than the model's context.
- `ChunkedPrefillModel` charges no decode step when nothing is decoding.
- `ServingCapacityModel` sets the P99 by a request at the 99th percentile of length
  when `mean_request_tokens` says that lengths vary. It used the mean length, which
  understated the P99. `tail_request_latency` reports that request's run time.
- `ServingCapacityModel` counts the memory pages of a fixed-length reply in full when
  prompts vary. It could admit slightly more requests than memory holds.
- `calc_expected_paged_kv_tokens` rejects a mean longer than the context,
  `calc_passive_compliance_stiffness_bound` rejects a negative delay, and
  `calc_octree_depth` no longer returns a negative depth.
- `ServingCapacityModel` checks that the longest request fits in whole memory pages, and
  the batching trace describes a fixed-length reply.
- `NoisyNeighborScenario` no longer loses a sequence when the memory divides exactly.
- Scenarios find a device's rate under any name the registry uses for the format, so
  `KvDecodeBatchScenario` works on H200, L4 and V100.

**Training and memory**

- `CompressionModel` reports quantization speedup as the ratio of the two
  Roofline times. It ignored the baseline format's compute rate.
- Diffusion inference reads the weights once per denoising step in `Engine`,
  `EfficiencyModel`, and `CompressionModel`.
- `TrainingMemoryModel` divides the pipeline buffer over the tensor-parallel
  ranks under sequence parallelism (0.2 to 0.6% of memory in typical layouts).
- `ReliabilityModel` uses a fleet's declared `mtbf_hours`.
- `TrainingRunModel` defaults to FP16, like the other solvers (was FP8).
- `CheckpointModel` caps the stall at the whole interval.
- `SeriesFailureModel` warns when a job leaves much of a node unused, because it then
  understates the risk from parts that a node shares.
- `CompressionModel` notes in `constraint_trace` when the device registers no rate
  for the target format.
- `CompressionModel` rejects pruning every weight. It reported 100x at sparsity 1 and
  1000x at 0.999.
- `CompressionModel` gives 2:4 pruning its speedup at exactly 50% sparsity only, and
  sweep labels name the quantization group size.
- L4 has TF32, FP8, and INT8 rates; those requests used to return the FP16 rate.
- H100 PCIe has FP8 and INT8 rates; both used to return the FP16 rate.

**Networks and distributed training**

- `MoERoutingModel` sends one rank's share of the payload, matching
  `DistributedModel`, which now caps routing imbalance at the expert count.
- `TensorParallelCommModel` counts four AllReduces per layer in a training
  step (two forward, two backward) by default; it counted two.
- `NetworkRooflineModel` compares a whole batch with its gradient exchange.
  It compared one token, so every fleet came out network-bound.
- `TopologyModel` raises on an unknown topology instead of using fat-tree values.
- `DistributedModel` with expert parallelism synchronizes the weights that every
  expert rank copies (attention, embeddings, LoRA adapters). It used to skip them,
  which made a single-replica run look free of gradient traffic.
- `DistributedModel` and `MoERoutingModel` send expert traffic over the node's own
  links when the group fits in one node. They always used the fabric.
- `NetworkRooflineModel` reports throughput in sequences per second; it reported
  steps per second.
- `DistributedModel` charges the per-layer launch cost of an uneven pipeline once per
  layer. Twelve layers on eight stages used to be billed as sixteen.
- `TopologyModel` counts the links that an even split of a ring or 3D torus cuts. Both
  bisection figures double: beta is `4/N` for a ring and `4*N**(-1/3)` for a torus. The
  bandwidth between two nodes never exceeds the link rate.

**Robotics and real time**

- `calc_zero_failure_mission_count` counts missions from their total exposure
  under a constant hazard rate. Its rare-event approximation asked for one
  mission too few in some plans: 299 instead of 300 at 0.01 failures per hour.
- Scenarios report no capacity instead of a negative count: the largest batch under a
  deadline or in memory, and the GPUs lent to training. `ClusterExpansionScenario` bases
  its speedup target on whole devices. An inference longer than its period, and a ring
  whose vectors do not match its workers, raise an error.
- `calc_scurve_rest_to_rest_time` says that a move which just reaches its
  acceleration limit reaches it.
- `calc_accumulator_headroom` stops at the largest signed sum. It counted one
  product too many when the products filled the register exactly.
- `ThermalBurstModel` reports a zero horizon when the soaked start is already
  over the limit, and lidar timing rejects rates in rpm or rad/s.
- `calc_periodic_burst_peak_rise` stays correct when switching is much faster
  than the thermal time constant.
- `ReplayBufferModel` rejects rates in rpm or rad/s, and
  `calc_belief_error_bound` rejects negative allowances.
- `calc_canfd_frame_bits` charges the CRC delimiter, and a stuff bit that
  follows BRS, at the data rate, where ISO 11898-1:2015 sends them. An 8-byte
  frame is 32 nominal plus 115 data bits (was 34 plus 113), 55.0 us at 1/5 Mbps.
- A task that uses its whole deadline, distance, or memory now fits in every unit.
  0.1 ms + 0.2 ms against 0.3 ms used to miss the deadline, and the same case in
  microseconds met it.
- `StoppingBudgetModel` reports the right ramp delay when the robot stops before it
  reaches full deceleration.
- Robot stopping, lease, spill and jerk checks, McNemar limits, and other yes/no results
  give the same answer at an exact tie in any unit.
- `StoppingBudgetModel.ceiling_lead_time` uses the braking curve at the speed ceiling.

**Statistics and evaluation**

- Counts that divide exactly no longer round one short or one over. This
  affects thermal off-times, replay-buffer slots, conformal ranks and minimum
  counts, top-p nucleus sizes, break-even counts, and requests in flight.
- `calc_wilson_clean_runs` returns the smallest count that meets its bound.
- `calc_clopper_pearson_interval` rejects fractional counts, and
  `calc_injection_exposure` rejects shares outside 0 to 1.
- `calc_injection_exposure` and `calc_pass_at_k_unbiased` keep very small
  probabilities, and exposure accepts arrays. `calc_pass_at_k_unbiased` and
  `calc_pass_pow_k_unbiased` reject impossible counts.
- `DistributedModel` reads the weights once per pipeline microbatch and accumulation
  step, for every kind of model. One read per optimizer step made short-sequence
  pipelines look too fast. `Engine.solve` takes `microbatch_count` for the same purpose.
- LoRA training counts the adapters among the weights it reads. Splitting an image
  model across devices no longer charges it the memory of full training.
- ZeRO stages now shrink the training state of image and other non-Transformer models.
  They were ignored. A recommender's optimizer state follows its declared table
  entries, and the trace says when saved activations are not counted.
- `ParallelismOptimizer` sizes a recommender the same way, so it no longer skips layouts
  that fit.
- `DistributedModel` charges tensor- and expert-parallel groups the slower fabric when
  nodes cannot hold whole groups. Groups of 6 on 8-accelerator nodes used to pay only the
  in-node link, though one group in four spans nodes.
- `ParallelismOptimizer` breaks ties by step time.
- Compression sweeps label 62.5% pruning as 62.5%, not 62%.
- `mlsysim serve` reports no token rate for a batch that does not fit in memory. A plan with
  one accelerator warns that it covers a forward pass, and a plan with a missing block names it.
- Training estimates count one weight and one gradient value per parameter, even when a
  model also declares a stored size. Solvers used to disagree for such models.
- A recommender's weights take its table entries times the bytes of the precision you ask
  for. `DLRM` used to be 100 GB, its FP32 size, at every precision. Evaluated at the
  default FP16 it is now 50 GB. Its `model_size` field is unchanged.
- The dense LLM pretraining scenario leaves spare nodes idle. It used to fail when the
  fleet held more than a whole number of replicas.
- `CheckpointModel` sizes a recommender from its table entries. It used to fail.
- A plan file that gives `accelerators_per_node` without a node or accelerator count is
  rejected. It used to run as a single device. So is a zero bandwidth, which used to be
  replaced by a default, and one accelerator on 8-accelerator nodes.
- `ComparisonRow` shows a 1.49 times gain as `1.49x`, not `1x`, and calls a multiple of
  zero undefined.
- In the distributed-training lab, full activation checkpointing now costs a forward
  pass, and uneven microbatches no longer retain more samples than the replica holds.
  Its helpers name the right link when groups span nodes, and reject fleets too small
  for one pipeline or with an unpaired node.
- `ServingModel` reports no decode stall when decode runs on its own device.
- `TailLatencyModel` returns an infinite wait for a queue exactly at capacity and
  reports how far demand exceeds it; utilization used to stop at one.
- `KingmanQueueModel` reports no wait ratio when nobody waits.
- `FailureTriageModel` breaks equal remainders in the order given.
- A missing value (NaN) no longer counts as over a limit in drift and clearance checks.
- `calc_first_horizon_below` no longer returns the step that only equals the threshold.
- `KingmanQueueModel` accepts a queue without variability, `PrunedSearchTreeModel`
  rejects a depth of zero with a clear message, `calc_membership_tpr_ceiling` accepts
  any privacy budget, and a design-space search raises when a metric has a unit for
  only some candidates.
- `calc_earliest_schedule` handles long dependency chains given in any order.
- `SequentialCanaryModel` no longer asks for one failure too many when the evidence
  reaches the boundary exactly.

**Inputs, units, and errors**

- Zero speed, no retries, a perfect check, and stages that never run return results
  instead of a division error.
- `StorageAmplificationModel` counts a partly edited passage as edited,
  `AnnFootprintModel` rejects more centroids than a code can name, and `ConservedBudgetModel` rejects a child that overspends.
- Grid search never selects a point whose cost is NaN.
- `DSE` converts each metric to one unit before ranking.
- YAML files reject integers such as `01024`, which YAML reads as octal.
- `EconomicsModel` and `CheckpointModel` warn when a price or a storage rate
  is missing from the registry. Unknown regions, compression methods, and
  sparsity types raise.
- Zero tokens, a zero token price, and voxel sizes that share a result key now raise a
  clear error in the solvers that divide by them or index by them.
- `EfficiencyModel` rejects an unknown `workload_type`, `SimulationConfig` rejects
  unknown fields and impossible values, and undefined statistics say why.

### Documentation

- The input-pipeline tutorial uses ImageNet's average image size (115 KB, was
  500 KB) and times a training step instead of a forward pass.
- The site opens with a *Find your task* page. New guides cover serving
  deployments, cost per token, training layouts, and your own hardware or model,
  each with controls that rerun the numbers.
- New pages list the assumptions behind each estimate and what changed between
  releases. The accuracy page compares estimates with published measurements.
- `ServingCapacityModel` says that its plan assumes continuous batching.
- The site build fails when a page publishes a warning, a crash, or a raw object, and
  the tests run the Python blocks and `mlsysim` commands that the documentation prints.
- `examples/03_heterogeneous_cluster` is now `03_multi_node_cluster`, which is what it models.
- The CLI reference and engineer guide examples run as written.

### Breaking Changes

- `Scenarios.ResNet50Fp32AdamBatch512` is replaced by
  `Scenarios.ResNet50Fp32AdamBatch1024`. Code that names the old scenario raises
  `AttributeError`.
- `Engine.solve` and `DistributedModel` now count the feature maps an image model
  keeps for the backward pass. Training memory rises by the batch size times the
  model's `feature_map_elements` times the bytes per value, and a batch that
  0.3.3 reported as feasible can now fail the memory check. ResNet-50 in FP16 at
  batch 1,024 needs about 23.9 GB, so it no longer fits a 16 GiB T4.
- `calc_inverted_pendulum_fall_time` with `theta_0` and `theta_fall` returns the
  exact time of the linearized fall, `tau_0 * acosh(theta_fall / theta_0)`. It
  used the shortcut `ln(2x)`, which is 5% long at a ratio of 2 and 2.36 times
  long at 1.05. The timescale returned without angles is unchanged.
- Solvers now reject inputs they used to accept: a node count below one, a
  negative checkpoint interval or data rate, a quantization target wider than
  the source, and a zero arrival rate in `BatchingOptimizer`. Wrong argument
  types raise `TypeError` with the expected type.
- `DistributedModel` reduces `microbatch_count` to the replica's local batch,
  with a warning. A slot with no sample did no work, yet it shortened the
  modeled pipeline step.
- Training estimates warn when `seq_len` exceeds the model's context. The
  default of 2,048 tokens is above the context of BERT-Base.

### Packaging & Dependencies

- Package metadata lists Python 3.14 and both the Apache-2.0 and bundled font licenses.

### Deprecations

- Accessing `Systems.Fabrics.InfiniBand_GXDR` now warns callers to use `InfiniBand_GDR` before 0.5.0 removes the alias.

## v0.3.3 (2026-12-18)

This release corrects calculations that affect memory fit, time to first
token, training work, and fleet sizing. Recompute stored results when
upgrading a course exercise, experiment, or capacity plan from 0.3.2.

### Modeling corrections

- A prefill chunk takes at least the time to read its active weights on
  the prefill device. This bound matters for short and mostly cached
  prompts. The first generated token arrives at the end of prefill.
  Replica sizing now uses the time to complete an entire batch of requests.
- Training memory separates saved activations from pipeline transfer
  buffers. Each buffer holds one microbatch. The revised accounting changes
  the memory-fit conclusion for the paper's Llama 3 405B example.
- Transformer training distinguishes a registry FLOP count for a whole
  sequence from one for a single token. Hardware calculations consult the
  rate registered for the requested precision. Parallel layout searches
  use that precision when testing memory fit.
- Queue waits retain the difference between arrival and service rates near
  saturation. Reliability and reviewer-panel calculations retain small
  probabilities that previously rounded to zero.
- Reported ZeRO traffic excludes the rank's own shard. Overlap between
  compute and communication is limited by the time spent on backward compute.
  Step timing keeps the gradient AllReduce overlap proxy at every ZeRO
  stage; it does not time the parameter AllGather after the update
  (stages 1 and 2) or the on-demand parameter gathers (stage 3) separately.
- The data-parallel AllReduce can overlap only the backward compute of the
  last nonempty microbatch of an optimizer update, including uneven
  microbatches and gradient accumulation.
- Energy accounting distinguishes missing power data from a specified
  zero-watt device. Check `PerformanceProfile.energy_available` before
  using batch energy. When energy is unavailable, Python reports NaN
  joules and JSON reports `null`. Carbon accounting distinguishes emissions
  from operating equipment and emissions attributed to its manufacture.

### Other behavior changes

- Rate formatters convert Pint quantities to the requested output units.
  Percentage formatters preserve small nonzero probabilities and small gaps
  from 100 percent. An explicit precision that erases either distinction
  raises an error. Integer and unscaled count formatters preserve exact
  integer inputs beyond binary floating-point precision.
- Data-parallel communication is no longer divided by the number of
  gradient-accumulation steps, because the node step already covers every
  microstep. Step times with accumulation rise accordingly.
- Parallel layout searches can pick different layouts. Hidden
  communication is capped by backward compute, the objective is scaling
  efficiency times node MFU, and an error in one candidate now propagates
  instead of being skipped.
- Tensor-parallel collectives charge their startup once per microbatch, and
  full recomputation adds the two forward collectives.
- KV-cache sizing uses the model's own cache layout. Models with latent
  attention, such as DeepSeek-V3, now size their compressed cache instead of
  raising an error.
- Sustainability and economics models raise an error for an accelerator
  without a TDP instead of substituting the H100's. The distributed solver
  rejects more pipeline stages than layers and congestion or straggler
  factors below 1.
- An infeasible serving result reports an active batch size of 0, and the
  SLO headroom ratio is infinite when the queue is unstable.
- `calc_fleet_tco` treats a Pint duration by its physical length in any
  unit, so `Q_(1, "year")` is a 365.25-day year, the same as 12 months.
  A bare number of years still means 365-day years.
- `CheckpointModel` sizes an AdamW checkpoint like Adam, sizes `"none"`
  (weights only) like SGD, and raises an error for an optimizer name it does
  not know. Previously AdamW and misspelled names were sized as SGD, under a
  third of the Adam checkpoint.
- A hardware entry can declare the numeric formats its silicon executes
  (`compute.supported_precisions`). TPU v1 declares INT8 and INT16 (a
  quarter of the INT8 rate), so asking it for FP16 raises an error instead
  of running at its 92 TOPS integer rate. `CompressionModel` treats only the
  declared formats as hardware-supported, and `Engine.sweep` skips the
  undeclared ones as it skips configurations that do not fit in memory.
  The paper's hardware table labels rates given in TOPS rather than
  presenting them as TFLOP/s, and its FP16 column falls back to BF16 before
  the generic peak (Untether speedAI240 showed its FP8 rate).
- `InferenceScalingModel` reports NaN energy for a device without a stated
  power, matching the other solvers, instead of 0 J.
- `assert_qty_close` scales its relative tolerance with the expected value
  alone. A floor at 1 display unit let a factor-of-two error pass when the
  display unit was large (2 pJ passed as 1 pJ in joules). A zero
  expectation now needs `abs_tol`.

### Hardware Registry

- AWS Trainium2 now matches the AWS Neuron per-chip table: 667 BF16/FP16
  TFLOP/s (was 380), 1,299 FP8 TFLOP/s (was 760), 181 FP32 TFLOP/s, and
  2.9 TB/s HBM bandwidth (was 2.4), and 2,563 sparse TFLOP/s.
- The modeled scaling efficiencies of the 175B reference job are 0.81 at
  1,024 GPUs (was 0.83) and 0.51 at 8,192 GPUs (was 0.57).

### Training, serving, and capacity estimates

- Sparse Transformer training uses the parameters active per token for
  arithmetic. All stored parameters still count toward the resident
  weights. MoE routing counts shared weights once and scales dispatch
  with the effective expert count. State-space sequence training charges
  every recurrent step.
- A pipeline stage spends time on tensor-parallel collectives as well as
  its local computation. Filling and draining the pipeline counts the
  layers on each stage. Transformer LoRA gradient synchronization now
  uses the same adapter count as gradient memory.
- The DeepSeek-V3 registry entry distinguishes query/key projection width,
  value projection width, and compressed KV-cache width. Serving estimates
  use those dimensions. Use the registry entry for DeepSeek-V3 because
  the generic Hugging Face importer cannot infer MLA parameter counts.
- Weight-only decode selects the compute peak for the requested precision.
  An explicit compute-rate override still takes precedence. Serving
  capacity planning compares admitted batch sizes against the latency
  target and chooses the fewest replicas that satisfy it.
- Hugging Face imports matching the
  [published DeepSeek-V3 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json)
  retain the projected attention widths, compressed KV geometry, and
  registry's main-model parameter counts. Incomplete and unrecognized MLA
  configurations report which fields prevent a match.

### Scorecards and statistical estimates

- Distributed scorecards flag modeled per-accelerator training state that
  exceeds memory capacity. Design-space searches apply the same feasibility
  check to a scorecard object, its nested dictionary, and its flat export.
  Solver pipelines pass training options through to single-node estimates.
- Poisson tails and exponential importance-sampling estimates retain small
  probabilities across a wider numerical range. Zero-failure trial budgets
  use the target failure rate directly. A paired comparison reports
  `pairs_if_gain_holds=None` when the observed difference is at or below
  the noninferiority margin.
- Temperature sampling accepts extreme finite logits. Nucleus sampling
  checks that the supplied probabilities sum to one and preserves the
  entire distribution when `top_p=1`.

### Command line and documentation

Fleet plans pass their sequence length through to the calculation. The CLI
reports an infeasible batching search through its exit status, and the
combined registry listing emits a single JSON document. The
documentation opens with an executable roofline example and identifies
which benchmark comparisons supply an efficiency assumption. The paper,
tutorials, and code examples use the corrected calculations.

### Contributors

- @arashmparsa: reported the Trainium2 compute and bandwidth figures (#2228)
- @prawalpokharel: GPU energy data checks for the paper (#2218, #2219) and the
  measured fixed cost of tensor-parallel decode for Benchmark 2b (#2237)
- @profvjreddi

## v0.3.2 (2026-11-25)

This patch release adds measured-energy and time-shifting models contributed by
the community, corrects hardware specifications, and replaces the remaining
heuristics with first-principles models. Calculated values can change where a
heuristic was replaced or a specification corrected; review downstream numbers
before updating prose, figures, or tables.

### Solvers, Models & Taxonomy

- `TemporalShiftModel` estimates the emissions saved by moving a job to a
  lower-carbon window.
- A calibrated GPU power model with waiting costs, fitted to measured GPU energy
  across boards, workloads, and the H200.
- `CompressionModel` can use measured accuracy curves (opt-in) instead of an
  assumed curve.
- The remaining heuristic estimates are replaced with first-principles models,
  covered by a first-principles regression suite.

### Hardware Registry

- The T4 carries its FP32 and INT4 rates.
- `labeled_capacity`, so shares divide by a device's printed capacity label.
- GB200 rack peaks and grid provenance are aligned with their sources; book
  data that ended in 2024 is refreshed with verified 2025–26 values.

### Internal

- Physics, solvers, unit formatters, and registries are audited.

### Contributors

- @prawalpokharel: carbon-aware time shifting (#2193), measured GPU energy and
  the calibrated power model (#2198), measured accuracy curves for
  `CompressionModel` (#2207), and the paper's measured-energy evaluation (#2216)
- @Shakhtar-Sankur: T4 FP32 and INT4 rates (#2192)
- @Nishitha-Rajesh: TTFT-excluded decode inter-token latency for the paper's
  Benchmark 2 (#2186)
- @profvjreddi

## v0.3.1 (2026-11-04)

This release corrects training units of work and serving resource accounting,
shares accounting across public APIs, and makes calibration documentation
reproducible. Numerical outputs can change even though call signatures remain
compatible.

### Bug Fixes

- Transformer single-device training scales FLOPs and utilization accounting
  by sequence length, consistent with distributed training.
- Speculative serving includes draft KV memory; disaggregated serving checks
  the prefill device as well as the decode device.
- Serving and continuous batching share compute/memory roofline accounting and
  layer overhead. Large batches can become compute-limited. Speculative
  verification counts the work of the proposed tokens and the bonus-token
  distribution, preserving the target model's compute floor.
- Training-memory helpers agree on AdamW and reject unknown optimizer names.
- Shared input validators reject non-finite values; activation accounting checks
  sequence length, batch, geometry, and element width.
- Scaling-model budgets normalize FLOP prefixes before computing parameter and
  token allocations; equivalent work expressed in FLOP or TFLOP gives the same result.
  Budgets and explicitly requested model sizes must be finite and positive.
- Weight-streaming prefill counts query-head attention work independently of
  grouped KV heads. VLA evaluation, decoder-family models, and mobile-manipulator
  intent latency fall back to the
  canonical FP16 peak when no precision-specific override is registered. Serving,
  continuous-batching prefill, and weight streaming honor explicit attention-head
  widths instead of always deriving width from the model hidden dimension.
- Quantity serialization uses canonical unit names and full-precision ASCII
  exponents instead of display superscripts. Public model and lab-record roundtrips
  preserve fractional dimensions on all supported Pint versions. Serialized unit
  strings change (for example, `ms` becomes `millisecond`); human-facing formatting
  and physical values are unchanged.
- Disjoint-write probability returns zero when valid write sets cannot fit
  without overlap, and rejects invalid cardinalities. Short-circuit check
  accounting rejects unequal or empty probability/cost sequences, out-of-range
  probabilities, and negative or non-finite costs.
- Deadline policies launch only complete rounds that fit the budget and account
  for at most one conditional revision. Zero-success policies report infinite
  per-success cost; undefined cost ratios report NaN. Admission compares decimal
  time inputs before floating-point rounding, preserving exact deadline boundaries.
- DSE rejects malformed constraints, unsupported comparison operators, and
  nonnumeric or non-finite thresholds before evaluating any candidates. Unknown
  objective and constraint metric paths raise on the first affected feasible result.
- Gripper-transfer scenarios return a typed geometry/force result instead of
  invoking an unrelated prefill calculation with nonexistent inputs.

### Documentation

- Organize scenario definitions, named configurations, and result schemas by
  modeling domain while preserving existing imports, registry names, and
  serialized class identities. This reorganization does not change equations
  or defaults.
- Add domain navigation to the scenario reference and a contributor walkthrough
  connecting named inputs, equations, result schemas, and behavior tests. Existing
  reference URLs and the alphabetical index remain available.
- Generate the calibration report from executable anchor configurations and
  distinguish calibration, family sanity ranges, and formula checks.
- Document model scope, installation, package ownership, validation, and the
  separate review required for downstream prose and numerical changes.
- Define a domain-based organization and NumPy docstring convention published
  through the existing Quarto/quartodoc API reference. Training-work and serving
  examples execute in tests; their source keys are checked against the paper.
- Discover calculation documentation targets from the package, including solver
  entry points, and check equation, assumption, exclusion, source, and example
  sections instead of relying only on a hand-maintained shortlist.

### Packaging & Dependencies

- Include development scripts and tests in the source distribution.
- Install lint/build tools through the development extra; use the selected
  Python interpreter consistently in development commands.

### Internal

- Share decode, optimizer-state, attention-product, KV-storage, and decoder-weight
  accounting instead of maintaining divergent implementations. Preserve distinct
  causal-prefill, rectangular-attention, MLA, and active-expert conventions.
- Add physical-boundary and cross-API regression tests and calibration/lint gates.
  Independent operation, storage, transfer-schedule, queue, and energy accounts
  complement same-implementation consistency checks.
- Enforce scoped NumPy docstring validation, Ruff formatting, scientific contract
  sections, source keys, and executable examples through one documentation command.

### Numerical Compatibility

Review training throughput/energy, large-batch serving capacity, speculative
latency, near-capacity feasibility, prefixed compute budgets, and grouped-query
weight-streaming prefill and explicit-head-width models before adopting changed
outputs in textbook prose,
figures, labs, or published benchmark tables. Deadline-policy results change
when fewer than two rounds fit or when more than two were previously reported;
the registered two-round `DeadlineBoundRepairPolicies` result is unchanged.
Existing gripper scalar properties are unchanged; `.result` now succeeds.
Invalid short-circuit sequences and disjoint-write cardinalities now raise
`ValueError` instead of truncating work or failing later. Invalid DSE constraints
now raise before search instead of being ignored; supported comparisons retain
their previous filtering and ranking behavior.

Public call signatures remain compatible, but returned values and invalid-input
behavior can change. Use the downstream impact comparison to identify affected
consumers and review their explanations separately. The raw bandwidth floor
remains a separate analytical bound. This release does not claim a universal
error tolerance against hardware measurements.

## v0.3.0 (2026-10-25)

MLSys·im 0.3.0 reorganizes the package around nested registries and a dedicated
`mlsysim.engine` layer, adds Physical AI and agentic modeling (embodied
platforms, sensors, actuators, robotics and drivetrain physics), and corrects
several distributed-training, serving, and hardware-registry numbers. It
removes a number of top-level convenience imports, so code written against
0.1.1 needs the import updates listed below.

> **PyPI note:** 0.1.2 and 0.2.0 were tagged but never published to PyPI, so
> on PyPI 0.3.0 directly follows 0.1.1. If you are upgrading from the PyPI
> 0.1.1 release, the v0.1.2 entry below also applies to you.

### Breaking Changes

**Top-level imports.** The following names are no longer importable from the
top-level `mlsysim` package. Import them from their defining module instead.

| 0.1.1 import | 0.3.0 import |
|---|---|
| `from mlsysim import Workload, TransformerWorkload, CNNWorkload` | `from mlsysim.models.types import Workload, TransformerWorkload, CNNWorkload` |
| `from mlsysim import HardwareNode` | `from mlsysim.hardware.types import HardwareNode` |
| `from mlsysim import Fleet, Node, NetworkFabric` | `from mlsysim.systems.types import Fleet, Node, NetworkFabric` |
| `from mlsysim import DeploymentTier` | `from mlsysim.systems.types import DeploymentTier` |
| `from mlsysim import PerformanceProfile` | `from mlsysim.engine.engine import PerformanceProfile` |
| `from mlsysim import SystemEvaluator, SystemEvaluation` | `from mlsysim.engine.evaluation import SystemEvaluator, SystemEvaluation` |
| `from mlsysim import SimulationConfig, load_config` | `from mlsysim.engine.config import SimulationConfig, load_config` |
| `from mlsysim import SingleNodeModel` (and every other solver or optimizer class) | `from mlsysim.solvers import SingleNodeModel` |
| `from mlsysim import Infra` | `from mlsysim import Infrastructure` (`Infra.Grids`, `Infra.Racks` become `Infrastructure.Grids`, `Infrastructure.Racks`; `Infra.Quebec` becomes `Infrastructure.Grids.Quebec`, likewise `US_Avg`, `Poland`) |
| `from mlsysim import infra` (subpackage) | `from mlsysim import infrastructure` |
| `from mlsysim import Applications` | `from mlsysim import Scenarios` (`Applications.Doorbell` becomes `Scenarios.SmartDoorbell`, `AutoDrive` becomes `AutonomousVehicle`, `Workstation` becomes `LocalTraining`, `Frontier` becomes `FrontierTraining`, `Chatbot` becomes `ChatbotServing`, `KWS` becomes `KeywordSpotting`) |
| `from mlsysim import Archetypes` | `from mlsysim import Scenarios` (same mapping as `Applications`; `Archetypes.Cloud_V100` becomes `Scenarios.FrontierTraining`, `Archetypes.TinyML_M7` becomes `Scenarios.SmartDoorbell`) |
| `from mlsysim import show` | `import mlsysim.show` or `from mlsysim import show` still works as an explicit submodule import; it is no longer imported eagerly |
| `mlsysim.viz` attribute access without import | `import mlsysim.viz` (top-level `plot_roofline` and `plot_evaluation_scorecard` are unchanged) |
| `from mlsysim import ureg` | Unchanged; `ureg` is still exported (now from `mlsysim.core.units`) |
| `from mlsysim import Tiers` | Removed, no replacement registry. The `DeploymentTier` type remains in `mlsysim.systems.types`. |
| `from mlsysim import sim` (`Persona`, `BaseSimulation`, `SystemLedger`, ...) | Removed, no replacement. |
| `from mlsysim import constants` / `mlsysim.core.constants` | Removed. Units and `Q_` live in `mlsysim.core.units`; physical constants in `mlsysim.physics.constants`; specs in the registries. |

**Moved modules.** `mlsysim.core.engine`, `mlsysim.core.solver`,
`mlsysim.core.evaluation`, `mlsysim.core.scenarios`, and `mlsysim.core.config`
moved to `mlsysim.engine.*`. Use `mlsysim.solvers` as the stable import path
for solver classes. `mlsysim.core.defaults` is removed (see Internal).

**Registry paths.** Flat registry aliases are removed; use the nested paths.

| 0.1.1 | 0.3.0 |
|---|---|
| `Hardware.H100`, `H200`, `B200`, `A100`, `V100`, `T4`, `MI250X`, `MI300X`, `Gaudi2`, `Gaudi3`, `TPUv5p`, `TPUv6`, `Trainium2` | `Hardware.Cloud.<same name>` |
| `Hardware.NVL72` | `Hardware.Cloud.GB200_NVL72` |
| `Hardware.CerebrasCS3` | `Hardware.Cloud.Cerebras_CS3` |
| `Hardware.DGXSpark`, `Hardware.MacBook` | `Hardware.Workstation.DGX_Spark`, `Hardware.Workstation.MacBookM3Max` |
| `Hardware.Jetson` | `Hardware.Edge.JetsonOrinNX` |
| `Hardware.iPhone`, `Hardware.Snapdragon` | `Hardware.Mobile.iPhone15Pro`, `Hardware.Mobile.Snapdragon8Gen3` |
| `Hardware.ESP32`, `Hardware.Himax` | `Hardware.Tiny.ESP32_S3`, `Hardware.Tiny.HimaxWE1` |
| `Hardware.Networks.*` | `Systems.Fabrics.*` |
| `Models.GPT2`, `GPT3`, `GPT4`, `Llama2_70B`, `Llama3_8B`, `Llama3_70B` | `Models.Language.<same name>` |
| `Models.ResNet50`, `MobileNetV2`, `AlexNet` | `Models.Vision.<same name>` |
| `Models.WakeVision` | `Models.Tiny.WakeVision` |
| `Models.DLRM` | `Models.Recommendation.DLRM` |
| `Models.Mamba_2_8B` | `Models.StateSpace.Mamba_2_8B` |
| `Models.StableDiffusion_v1_5` | `Models.GenerativeVision.StableDiffusion_v1_5` |
| `Systems.Cloud`, `Edge`, `Mobile`, `Tiny`, `Systems.Tiers` | Removed; use the `Hardware.*` entries directly |

**Behavior changes.**

- `Hardware.TPUv4` and `Hardware.Cloud.TPUv4` were aliases of TPU v5p in
  0.1.1. `Hardware.Cloud.TPUv4` is now a distinct TPU v4 record (275 TFLOP/s,
  32 GiB), so results computed against it change. To reproduce 0.1.1 numbers,
  use `Hardware.Cloud.TPUv5p`; the flat `Hardware.TPUv4` alias is removed.
- `Engine.solve` raises `ValueError` for an unknown `precision` name instead of
  silently using FP16 byte widths.
- `Infrastructure.FacilityCooling.UptimeSurvey2022Average` is removed; use
  `Infrastructure.FacilityCooling.Typical` (now 1.55).
- `ContinuousBatchingModel.solve()` and `ServingCapacityModel.solve()` rename
  `seq_len` to `max_seq_len`.
- `ContinuousBatchingResult.memory_fragmentation_pct` is replaced by
  `paged_internal_fragmentation` and `static_internal_fragmentation`
  (fractions in [0, 1]). New fields: `static_max_active_requests`,
  `static_throughput_tokens_per_sec`, `static_kv_cache_size`, and
  `mean_request_tokens`.
- `Metadata` accepts only `provenance` (the `source` and `source_url` fields
  are dropped); `TraceableConstant` is removed in favor of `sourced()`.

### Physical AI & Embodied Modeling

- **Embodied, Sensors, and Actuators registries (`mlsysim.Embodied`,
  `mlsysim.Sensors`, `mlsysim.Actuators`).** `Embodied` covers
  `Vehicle.UberATG_VolvoXC90`, `Vehicle.Robotaxi`, `AMR.LogisticsAMR`,
  `AMR.WarehouseAMR`, `Manipulator.Panda`, `Quadruped.Spot`,
  `Humanoid.Atlas`, `Humanoid.Unitree_H1`, and `Drone.DJI_Matrice`, with mass,
  velocity, braking, sensing latency, and power envelopes. `Sensors` covers
  `Camera`, `IMU`, and `LiDAR`; `Actuators` covers `FramelessMotor`,
  `HarmonicDrive`, `HubMotor`, `QuasiDirectDrive`, `Servo`, and the composed
  `PandaClassJoint`. Provenance states what is sourced: the Panda record is a
  datasheet; Spot, Atlas, Unitree H1, and the DJI Matrice 350 RTK are
  estimates that link their spec pages and name the unsourced fields; the AMR
  and robotaxi are estimated class profiles.
- **Robotics physics (`mlsysim.physics.robotics`).** Closed-form models for
  stopping and safety envelopes (`calc_safe_stopping_distance`,
  `calc_max_permitted_velocity`, `calc_watchdog_lease_bound`,
  `calc_cbf_qp_orthogonal_projection`), contact and impact
  (`calc_kinetic_energy`, `calc_transient_impact_force`,
  `calc_tripwire_contact_force_accumulation`), robot buses
  (`calc_canfd_bus_utilization`, `calc_ethercat_cycle_time`), perception and
  mapping budgets (`calc_teleop_ingestion_budget`,
  `calc_tsdf_voxel_grid_budget`), validation statistics
  (`calc_clopper_pearson_zero_failure_bound`, `calc_zero_failure_sample_size`),
  and dynamics such as reflected inertia, seam torque, inverted-pendulum fall
  time, and action-chunk cadence. Each docstring has a `Source:` line that
  cites a checked reference or names the formula as a modeling assumption.
- **Drivetrain braking physics (`mlsysim.physics.drivetrain`).** Checks a
  requested deceleration for a wheeled base against three independent
  ceilings: traction (`calc_traction_deceleration_limit`,
  `calc_required_friction`), tip-over (`calc_tipover_deceleration_limit`,
  `calc_max_cg_height_ratio`), and drive torque
  (`calc_drive_torque_deceleration_limit`), plus `calc_drive_voltage_headroom`.
  `calc_braking_limits` combines them and reports the binding ceiling.
- **Physical AI SI units (`mlsysim.core.units`).** Exported `millimeter`/`mm`,
  `newton`/`N`, `volt`/`V`, `millivolt`/`mV`, `ampere`/`A`,
  `milliampere`/`mA`, `ohm`, `milliohm`, `radian`/`rad`, and `hertz`/`Hz`.
- **Provenance catalog (`mlsysim.core.provenance_catalog`)** carries the
  sources and datasheets behind the embodied platforms and parameters.

### Solvers, Models & Taxonomy

- Added the `mlsysim.Agents` registry (`Coding.SWE_Bench_Runner`,
  `Deliberation.TreeSearch`, `MultiAgent.SupervisorWorker`,
  `Interactive.StreamingVoice`); the four agent profiles are illustrative
  teaching assumptions.
- Added `mlsysim.physics.agents`: trajectory step time and reliability,
  Pareto trajectory-length tail, radix prefix-cache latency, test-time compute
  cost, multi-agent coordination overhead, speedup, and optimal concurrency.
- `ContinuousBatchingModel` derives static and paged capacity from a
  request-length distribution instead of assuming static batching reaches 60%
  of the paged batch. Static allocation reserves `max_seq_len` per request;
  paged allocation holds `ceil(S/p)` blocks averaged over exponential request
  lengths capped at `max_seq_len` with mean `mean_request_tokens`. Page size
  now changes fragmentation and capacity even when the context divides evenly
  by the page size, and `speedup_vs_static` compares memory-bound decode
  throughput at the two concurrencies. Provenance cites Kwon et al. (2023)
  Fig. 2 (20.4% to 38.2% of KV memory holds token states under contiguous
  pre-allocation).
- `ServingCapacityModel` accepts `mean_request_tokens` and evaluates base
  latency at the mean request length.
- Added `calc_capped_exponential_scale` and `calc_expected_paged_kv_tokens` to
  `mlsysim.physics`.

### Hardware Registry

- `Hardware.Cloud.TPUv4` records its inter-chip interconnect (ICI) as 300 GB/s
  per direction, six links at 50 GB/s (Jouppi et al. 2023, Table 4), and its
  provenance carries the paper's actual title.
- `Hardware.Cloud.TPUv3`: peak 123 TFLOP/s per chip (BF16) and TDP 450 W per
  chip (Jouppi et al. 2020, CACM, Table 3), replacing 105 TFLOP/s and 250 W;
  ICI 280 GB/s per direction, four links at 70 GB/s (Jouppi et al. 2023,
  Table 4); `release_year` 2018. Provenance points to the CACM article
  (DOI 10.1145/3360307).
- `Hardware.Cloud.TPUv2`: peak 46 TFLOP/s per chip (BF16) and TDP 280 W per
  chip (Jouppi et al. 2020, CACM, Table 3), replacing 45 TFLOP/s and 200 W;
  `release_year` 2017. Provenance points to the CACM article.

### Workload & Model Registry

- `Models.Language.GPT3` reference run is 10,000 V100 GPUs for about 14.8 days
  (Patterson et al. 2021, Table 4), replacing 1,024 accelerators for 25 days,
  which implied more than 100 percent MFU. It gains
  `training_hardware_label: V100`.
- `Models.Language.GPT4` reference duration is 100 days (SemiAnalysis 2023
  estimate of 90 to 100 days on about 25,000 A100s), matching its
  `training_gpu_days` anchor.
- `TransformerWorkload` validates that `training_accelerators_ref` times
  `training_days_ref` agrees with `training_gpu_days` within 1 percent when all
  three are set.
- `Scenarios.FrontierTraining` keeps its 8,192-H100 fleet; its description now
  states that this is the H100 restatement of a GPT-4-class run.

### Infrastructure & Systems Registry

- Each `Infrastructure.FacilityCooling` tier cites its own primary source:
  liquid-cooled 1.06 (NREL ESIF), best air-cooled 1.12 (Microsoft design PUE,
  2022), industry average 1.55 (Uptime 2022) and 1.58 (Uptime 2023, display
  name "Industry Average (2023)", formerly "Legacy"), simple air 1.5 (LBNL
  small server rooms, 2013), state of the art 1.10 (Google fleet TTM,
  Q4 2023). `FacilityCooling.Typical` is 1.55 (Uptime 2022), replacing 1.40.
- Added `Infrastructure.Pricing` (`Cloud`, `Storage`, `Labeling`, `Fleet`,
  `Capital`).
- `Node` gains `psu_redundancy` (M in an N+M supply), `psu_rating`, and
  `max_power`, validated so that the N required PSUs can carry `max_power`.
  The new `series_psus` property counts the PSUs whose single failure stops
  the node. Defaults leave custom nodes unchanged.
- `Systems.Nodes.DGX_H100` (six 3.3 kW PSUs, 4+2, 10.2 kW max),
  `DGX_A100` (six 3 kW PSUs, 3+3, 6.5 kW max), and `DGX_B200` (six 3.3 kW
  PSUs, 5+1, 14.3 kW max) record their supplies from the NVIDIA user guides.
  `ReliabilityModel` now sums `series_psus` rather than `psus_per_node`, so
  node MTBF on these three rises from 4,285.7 h to 4,687.5 h and every fleet
  built on them (including `Clusters.Training_1K_A100`, `Lab_64_A100`, and
  `Meta_RSC_A100_16K`) gains 9.4 percent in fleet MTBF. `HGX_H100_EPYC`,
  `GrandTeton_H100`, `Kempner_H100_4GPU`, and custom nodes keep the
  non-redundant two-PSU default.

### Bug Fixes

- `CompressionModel` measured every ratio against a hard-coded FP32 baseline,
  so INT4 always reported 8x compression, even for FP16/BF16-served models.
  `solve`, `candidate`, and `sweep` now take `baseline_precision` (default
  `"fp32"`, so existing results are unchanged); pass `"fp16"` for FP16/BF16
  models (INT4 = 4x). `CompressionResult` and `CompressionCandidate` record
  the baseline, and the Wall 13 equation reads `r = b_base/b`.
- `DistributedModel` tensor parallelism: a training step now pays 4 separate
  AllReduces per layer (two forward, two backward; Shoeybi et al. 2019, p.4),
  each with its own ring latency term, instead of 2 priced as one collective of
  twice the size. The bandwidth term of `tp_communication_latency` doubles and
  the latency term quadruples.
- `DistributedModel` local step: it priced the whole unsharded model on one
  accelerator with one token per sequence, so multi-billion-parameter
  transformers fell to PCIe offload bandwidth and every TP/PP/DP split looked
  alike. The step is now one model-parallel replica: step FLOPs
  (`inference_flops * seq_len * local_batch`, 3x for training, 4x with
  recomputation) shared across `tp * pp * ep` accelerators, with feasibility
  from `TrainingMemoryModel` under the same sharding, recomputation, and 1F1B
  in-flight microbatches. Tensor-parallel communication covers one pipeline
  stage's layers; the pipeline bubble is added as `compute * b / (1 - b)`;
  `effective_throughput` multiplies by the DP replica count.
- `DistributedModel` data-parallel AllReduce: each rank now holds a `tp * pp`
  shard, a node holds `accelerators_per_node // (tp * pp * ep)` ranks, and the
  collective is an intra-node ring, a fabric ring, or hierarchical
  accordingly. Previously gradients were sized over TP only and the ring was
  split by accelerators per node.
- `SensitivitySolver` returned all-zero sensitivities with `peak_flops` named
  as binding when the configuration did not fit in memory. `SensitivityResult`
  now carries `feasible`; an infeasible baseline reports
  `binding_constraint="memory_capacity"` with the Memory Wall failure in
  `constraint_trace`.
- `ParallelismOptimizer` drops candidates whose replica does not fit once
  activations are counted, prices pipelined candidates with one-sample
  microbatches, takes `seq_len` and `activation_recomputation`, and names the
  memory remedies when nothing fits.
- `TrainingMemoryModel` now divides activations by the tensor-parallel degree
  when `sequence_parallel=True` (the default; Korthikanti et al. 2023).
  `tp_size=1` results are unchanged.
- `WeightStreamingModel.wafer_memory_utilization` divided GB by GiB without
  reducing units, overstating utilization by 7.4%.

### Documentation

- Website tutorials and landing pages use canonical nested registry paths
  (`Hardware.Cloud.*`, `Models.Language.*`, and so on), enforced by the CI
  gate `test_doc_registry_paths.py`.
- Added Zoo pages for Platforms, Datasets, Literature, and Ops; documented
  `Infrastructure.Pricing` and the provenance audit workflow.
- Documented the physics module layout, formatting helpers, and import surface
  in `api-stability.md` and `contributing.qmd`.

### Packaging & Dependencies

- Version bumped to `0.3.0` across `pyproject.toml`, `mlsysim/__init__.py`,
  and `CITATION.cff`.
- Raised dependency floors: `numpy>=2.0` (was 1.24), `pint>=0.24.4`,
  `pydantic>=2.10.5`, `typer>=0.25.1`, `rich>=15.0.0`. The floors match the
  Pyodide bundles used by the browser labs.
- New `mcp` extra; `full` now includes it. The `labs` extra no longer pulls in
  `plotly`.

### Internal

- Book-facing provenance converged on `Provenance` + `Sourced` (`sourced()`
  factory). Appendix lineage and `audit_provenance` use one type, audit
  registry paths, and reject stale `defaults.*` references.
- Removed duplicate `GPU_UNIT_COST_*` constants (use
  `Hardware.Cloud.*.unit_cost`).
- Removed `mlsysim.core.defaults`; its contents moved to `Literature`,
  `Systems`, `Infrastructure`, `Ops.Monitoring`, and `core.calibration`
  (solver and engine parameters only).

### Contributors

- @profvjreddi

## v0.1.2 (2026-05-17) — CLI & Website Release Polish

Patch release focused on first-run usability for students, instructors, and
automation, plus a backward-compatible serving-model extension for current
LLM inference scheduling practice and three small first-order modeling additions.

### Solvers, Models & Taxonomy

- `ServingModel.solve()` now accepts optional `prefill_chunk_tokens` to estimate
  a chunked-prefill stall proxy. The default remains unchunked and preserves
  existing TTFT/ITL behavior.
- `ServingResult` now reports `prefill_chunks`, `prefill_chunk_time`, and
  `decode_stall_bound` so users can reason about Sarathi-Serve-style decode
  stall bounds without replacing the two-phase serving model or implementing a
  full scheduler.
- Added `TrainingMemoryModel` for per-accelerator training memory breakdowns:
  weights, gradients, optimizer state, activations, and communication buffers.
- Added `ServingCapacityModel` to compose serving latency, continuous-batching
  capacity, and tail-latency queueing into a first-pass replica estimate.
- Added `MoERoutingModel` and `DistributedModel.solve(...,
  moe_routing_imbalance_factor=...)` for first-order MoE hot-expert routing
  sensitivity.

### CLI

- `-o/--output` now works both globally and after subcommands, so documented
  examples such as `mlsysim eval Llama3_8B H100 -o json` and
  `mlsysim zoo hardware -o json` are executable as written.
- `mlsysim serve` now exposes `--prefill-chunk-tokens` and includes chunked
  prefill metrics in JSON/text output when the option is provided.
- `mlsysim audit -o json` now emits a single JSON object instead of mixing
  human-readable banners into stdout.
- `mlsysim schema -o json` is accepted for consistency; schema output remains
  JSON by design.

### Documentation

- Clarified CLI output-flag placement in the CLI reference.
- Added website math documentation for chunked prefill and prefill/decode
  interference, grounded in Sarathi-Serve, Splitwise, and DistServe.
- Updated website citation snippets and instructor version-pinning guidance for
  the 0.1.2 release.
- Added tutorial-style documentation for training memory, serving capacity, MoE
  routing imbalance, validation boundaries, and efficiency calibration.
- Updated the paper text and math documentation so all new modeling additions
  are documented with verified references.
- Removed experimental internal automation docs from the public site so the release
  documentation stays focused on student and community workflows.
- Updated MLSysBook browser wheel references to `mlsysim-0.1.2-py3-none-any.whl`.

### Packaging & Dependencies

- Version bumped to `0.1.2` across `pyproject.toml`, `mlsysim/__init__.py`,
  and `CITATION.cff`; `date-released` updated to `2026-05-17`.

### Internal

- Added CLI contract tests for command-local output flags and audit JSON purity.
- Added solver tests for optional chunked prefill behavior and validation.
- Added solver tests for training memory accounting, serving capacity planning,
  and MoE routing imbalance.
- Removed an unused solver import so `ruff check .` is clean.
- Verified `quarto render docs` completes for the full MLSys·im website.
- Verified package tests, website render, paper build, and book unit tests
  against the updated wheel/version references.

### Contributors

- @profvjreddi

## v0.1.1 (2026-04-24) — Paper Title Correction

Metadata-only patch release. No code or API changes; safe drop-in
replacement for 0.1.0. Corrects the paper title cited in three places
to match the actual title of the companion paper.

### Documentation

- **Paper title corrected** across `CITATION.cff`, the BibTeX snippet in
  `README.md`, and the reference docstring in `mlsysim/core/walls.py`.
  Was: *"A Composable Analytical Framework for Machine Learning Systems."*
  Now: *"MLSys·im: First-Principles Infrastructure Modeling for Machine
  Learning Systems."*

### Packaging & Dependencies

- Version bumped to `0.1.1` across `pyproject.toml`, `mlsysim/__init__.py`,
  and `CITATION.cff`; `date-released` updated to `2026-04-24`.

### Contributors

- @profvjreddi

## v0.1.0 (2026-04-01)

**Initial release** of MLSysim — the first-principles analytical modeling engine for ML systems.

### Core Framework
- 22-wall taxonomy organizing every constraint that bounds ML system performance
- 20+ analytical solvers (Models, Solvers, Optimizers) covering all 22 walls
- Pint unit system with dimensional analysis throughout
- TraceableConstant pattern — key defaults carry citations for every assumption
- Pipeline composer for chaining solvers with `explain()` and `run()`
- 3-tier evaluation scorecard: Feasibility → Performance → Macro/Economics
- Design Space Exploration (DSE) engine with constraint evaluation

### Hardware Registry
- 15+ accelerators: V100, A100, H100, H200, B200, GB200 NVL72, MI300X, TPUv5p, T4, Cerebras CS-3, Jetson Orin NX, ESP32-S3, nRF52840, Himax WE-I Plus, DGX Spark, MacBook M3 Max, iPhone 15 Pro, Pixel 8
- Full precision support: FP32, TF32, BF16, FP16, FP8, INT8, INT4
- Multi-level memory hierarchy: HBM + SRAM + Flash (TinyML)
- Hardware specs include manufacturer datasheet references where available

### Model Registry
- GPT-2/3/4, LLaMA-2/3 (7B/8B/70B), BERT Base/Large, ResNet-50, MobileNetV2, AlexNet, Mamba, Stable Diffusion v1.5, DS-CNN, WakeVision
- HuggingFace model importer for custom workloads

### Analytical Models
- **SingleNodeModel**: Roofline analysis with SRAM/flash-aware bandwidth selection
- **DistributedModel**: 4D parallelism (DP/TP/PP/EP) with correct activation-based TP communication, gradient accumulation, straggler effects
- **ServingModel**: Prefill/decode with attention O(S²), batch amortization, speculative decoding, disaggregated serving
- **ContinuousBatchingModel**: PagedAttention with KV cache compression
- **WeightStreamingModel**: Cerebras-style with prefill/decode phases
- **TailLatencyModel**: Erlang C (M/M/c) with log-space computation for large clusters
- **ReliabilityModel**: Compound MTBF with correlated failures, goodput ratio
- **CheckpointModel**: Distributed writing with filesystem bandwidth limits
- **SustainabilityModel**: Energy-proportional power, embodied carbon, PUE/WUE/carbon intensity
- **EconomicsModel**: Amortized CapEx, infrastructure multiplier, maintenance
- **CompressionModel**: Quantization (FP8/INT8/INT4) + pruning (unstructured/structured/N:M) with inference speedup
- **ScalingModel**: Chinchilla compute-optimal scaling
- **TopologyModel**: Ring, torus, fat-tree, dragonfly bisection analysis
- **SensitivitySolver**: Numerical partial derivatives for binding constraint identification
- **SynthesisSolver**: Inverse Roofline for hardware spec derivation
- **ParallelismOptimizer**, **BatchingOptimizer**, **PlacementOptimizer**: Design-space search

### CLI
- `mlsysim eval` — evaluate workload on hardware
- `mlsysim zoo` — explore hardware/model registries
- `mlsysim schema` — export solver schemas
- `mlsysim optimize` — design-space search
- `mlsysim audit` — system audit

### Testing
- 367 tests, 100% pass rate
- Direct formula unit tests with known-answer validation
- Solver suite covering all major models
- Physics bounds validation across all hardware
- Wall taxonomy completeness tests
- Pipeline composition tests

### Packaging & Tooling
- Standard nested package layout (`mlsysim/mlsysim/...`) so `pip install -e .` works out of the box without the prefix-add `sources` rewrite that broke the editables backend
- Wheel and sdist contain only the package and project metadata (no `tests/`, `docs/`, `examples/`, `paper/`, `vscode-ext/`)
- Project-wide ruff configuration: `[tool.ruff]` block in `pyproject.toml` with sensible per-file ignores for `__init__.py` re-export patterns, `core/constants.py` unit-registry star imports, and tests/examples idioms; `ruff check .` reports zero issues
- Real bug fixes uncovered by lint cleanup: removed unused `BaseModel` import in `core/solver.py`, fixed `Fleet` shadowing bug in `sim/simulations.py`, narrowed three bare `except:` clauses to specific exception types, and added missing speculative-decoding ITL assertion in `tests/test_sota.py`
