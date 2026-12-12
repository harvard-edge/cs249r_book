# Which performance labs belong beside MLSysBook?

**Recommendation.** Pilot four chapter-sized investigations, beginning with input starvation, then FlashAttention, quantization, and a late worker in distributed training. A student who completes them should be able to look at an unfamiliar run, choose between competing explanations, and defend a change or a decision to keep the baseline. The questions get harder. Did the device get its inputs? Which exact implementation ran? Did a faster or smaller representation change the answer? Which worker delayed the others? That is enough intellectual range to test the teaching approach in one term.

The next investment should depend on what students can do independently and what an instructor can afford to repeat. Deadline serving is the strongest general-course follow-up. Structured sparsity serves an advanced optimization elective. Prefix reuse and observation age extend the investigation into the central units of Volumes III and IV, a completed agent trajectory and an action taken on an observation of a particular age. These later cases need their own teaching partners and evidence. [Chapter-by-chapter decision map](chapter-map.md)

## Who would use the labs?

| Adopter and learners | A feasible first adoption | What the learner should be able to do afterward |
| --- | --- | --- |
| Instructor of an undergraduate or early graduate ML systems course. Students know Python, tensor shapes, and a training loop; they may have no GPU at home. | Teach input starvation after Data Engineering. Open a timeline together, then assign a second trace for individual interpretation. Add attention when students know a matrix product and softmax. | Identify the dependency behind an idle period, test a rival cause, and connect a local improvement to more useful work completed. |
| Instructor of a model optimization or graduate systems course. Students already know inference quality metrics, numerical tolerance, and basic benchmarking. | Assign the attention and quantization pair. The first asks for equivalent output; the second makes the allowed quality loss an explicit deployment decision. | Explain when two implementations solve the same problem, when they change quality, and which service metric would justify switching. |
| Distributed training instructor, campus cluster teaching fellow, or practitioner running an onboarding session. Learners can explain a synchronous optimizer step. | Assign the offline packing case, then the two-rank incident. Reserve one documented GPU pair or analyze matched staff traces on a laptop. | Distinguish waiting for a peer from slow communication and identify what an interconnect benchmark can establish. |
| Agent systems or physical AI instructor with an existing task harness or studio. Learners understand task acceptance or timestamp alignment respectively. | After the pilot, adapt one advanced case to an existing course. Require a task oracle for agents or a qualified replay and aligned clocks for perception. | Trace a systems change through to an accepted task or a fresher observation, and identify claims the evidence cannot support. |

## Why start now?

The book already provides the parts that are expensive for an instructor to assemble. Its browser Co-Labs elicit a prediction; TinyTorch has a profiler and a quantization module; MLPerf EDU defines workloads, quality checks and portable grading artifacts. The attention prototype has archived Metal evidence, and the collective worksheet ships its data. An instructor can begin with a chapter and a working baseline, then spend class time arguing about a decision. Staff still have to qualify the CUDA cases and find out whether students transfer the method. [Co-Labs](../../labs/README.md) · [TinyTorch profiling](../../tinytorch/guide/modules/14_profiling.qmd) · [MLPerf EDU classroom sequence](../../mlperf-edu/site/labs/index.qmd)

Two developments make that decision a reasonable course objective. A coding agent can produce a candidate patch. A framework can also choose a kernel at runtime, so even a correctly written call leaves the executed path open until the learner inspects it. In this pilot, pairs may use an assistant to implement a proposed change. Each learner must identify the relevant event on a fresh trace, defend the control, and say what evidence would reverse the decision. The pilot will test whether learners benefit; these tools alone establish no learning gain. [GitHub coding agent](https://docs.github.com/en/copilot/concepts/agents/coding-agent/about-coding-agent) · [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

A university that wants students to implement kernels from scratch already has advanced course models. NVIDIA’s Teaching Kits already offer accelerated-computing labs. MLSysBook can test a different adoption decision. Can a general systems instructor take **one chapter and one investigation** without also adopting a kernel programming course, buying a GPU for each learner, or writing an assessment from scratch? A second instructor's ability to run and grade a single case is part of the proposed handoff. [Stanford CS336 systems assignment](https://github.com/stanford-cs336/assignment2-systems) · [NVIDIA Teaching Kits](https://developer.nvidia.com/teaching-kits)

## How the whole book shapes the choice

Volume I studies one machine. Following a sample from the input pipeline to an encoder exposes a bottleneck a trace can settle. Quantization then introduces the harder judgment that a resource gain may cost accuracy on a small but important slice. Volume II moves the unit of analysis to the fleet. Collectives earns the last pilot slot because it forces students to inspect another worker before assigning blame. We would defer deadline serving for one term. An independent arrival generator and a calibrated service are substantial setup, and the first pilot already tests whether a local improvement survives at a wider boundary.

The later books change what counts as success. In Volume III, an agent can decode faster and still complete fewer valid tasks because tools dominate or it retries. In Volume IV, a fast inference on an old frame still produces an old observation at dispatch. A GPU timeline can contribute to either diagnosis. An independent task acceptance check or timestamped replay is what makes the result relevant to the chapter. The chapter map therefore distinguishes direct evidence from conceptual links and records chapters with no natural fit. A GPU exercise would poorly serve a chapter centered on governance, human oversight, or release authority. [Coverage and editorial criteria](chapter-map.md)

| Candidate | What transfers to a different workload | Teaching cost and selection |
| --- | --- | --- |
| Input starvation | Following a missing dependency across CPU and GPU | Existing image workload and a legible timeline. A staff-injected delay and a resident-input control make a good first lab. |
| FlashAttention | Separating dispatch, mathematical equivalence, memory allocation, and application benefit | Existing notebook lowers authoring cost. Backend eligibility and counter access need qualification. Make this the first sponsor demonstration after the instructor verifies the accelerator. |
| Quantization | Setting a quality guardrail and measuring the system that would actually ship | A small classifier gives a labeled outcome and reproducible baseline. Pin calibration data, the target backend, and the low-contrast slice. Teach this before another speed-only example. |
| Late-worker collectives | Distinguishing local duration from a cross-rank cause | A laptop worksheet already lowers the entry cost. The dual-device booking adds a dependency but buys a new kind of diagnosis. Retain a matched trace as the access fallback. |
| Deadline serving | Measuring all arrivals, timeouts, and correct on-time completions | Broadest next use after the pilot; qualify the load generator before allocating a classroom session. |
| Structured sparsity | Separating quality loss from hardware execution gains | Useful after quantization. Kernel and shape eligibility, packing and sparse hardware restrict classroom reach; offer as an elective. |
| Prefix reuse | Connecting a cache decision to accepted tasks | A fixed agent, tool replay and independent oracle are prerequisites. Recruit an agent-course adopter before building a live case. |
| Observation age | Following a deadline through input queues to a control decision | Software replay is portable. Assess a physical consequence only with a qualified station and a studio instructor. |

For a first offering, use the existing laptop preparation, reserve one live appointment per pair per case, and have course staff qualify the reference image before enrollment. An hour per appointment is a **planning assumption**. The dry run must measure installation, data staging, queue time, profiling and handoff on the actual allocation. If setup consumes the appointment, stage inputs and images in advance or use the matched trace for diagnosis. Keep fresh measurement as a separate learning objective where live seats are available. [Resource model and alternative schedule](resources.md)

## What the pilot must establish

A runnable notebook proves that a workload executes. Evidence of learning requires a student's independent decision on a case they have not practiced. Before teaching, staff freeze comparable entry and exit traces, the grading criteria, and the threshold for expanding the pilot. Pairs submit their prediction, the patch, matched raw records, quality checks and a reversal condition. Individuals defend a fresh case. The proposed threshold is for at least 75 percent of assigned learners to demonstrate all four criteria. Count missed submissions, distinguish live from replay routes, and report entry scores as well as exit scores. A small one-cohort trial can inform revision; causal claims about AI assistance would require a different study. [Scoring and proposed decision rule](assessment.md)

A faculty lead chooses the chapter and the transfer task; the fellow qualifies and preserves environments, schedules pairs, grades evidence, and records staff time. Publish an instructor key that accepts a correct negative result. Ask a second instructor to reopen the reference evidence and grade the same anonymized record. Review their scoring disagreements, access failures, time spent setting up, and consumed GPU-hours before deciding whether to expand, revise a case or teach it by trace replay. The resource request buys the time to learn these costs. [Proposed responsibilities and effort](resources.md)

## Pilot sequence

### Input starvation

**Can a loader change keep the GPU busy?** Start here because a student can see the gap between batches before learning to identify an individual GPU kernel. Read Volume I *Data Engineering* and *ML Frameworks*. Check that the student can distinguish loading, transfer, and computation in one training step.

Adapt the existing ResNet exercise. Tag decode, collation, transfer, and forward. Compare the original loader, the same samples preloaded on the device, and a single loader change justified by the trace. Hold sample IDs, order, transforms, weights and training objective fixed. Time warmed iterations with profiling off. Turn profiling on separately to locate the gap. Ask whether increasing worker count still helps with cached inputs.

**Evidence and credit.** Submit labeled events, whole-run examples per second, an output or update check, and the cached-input result. Full credit requires connecting the change to the limiting stage and identifying a condition under which preloading impractically large inputs would distort the conclusion. CPU staging or a supplied timeline supports diagnosis. A claim about a CUDA idle interval requires a captured GPU timeline. The ResNet workload exists. The injected input delay, resident-input control, and portable trace assignment are proposed. [Existing ResNet exercise](../../mlperf-edu/examples/lab1_optimization.py)

### FlashAttention

**Does attention need a different kernel?** Read Volume I *Training*, *Hardware Acceleration*, and *Benchmarking*. Students predict how the materialized score matrix scales, then identify what PyTorch actually ran. They hold the attention contract fixed and compare the explicit implementation, dispatched scaled dot-product attention, and eligible forced backends at several shapes. They repeat the winning comparison inside the same encoder block.

**Evidence and credit.** Require a toleranced comparison to the reference, paired unprofiled timings, a backend trace, and a shape at which the decision could reverse. The student earns credit for distinguishing allocated bytes, modeled traffic, and counter-measured device traffic. The notebook and Metal example exist. The proposed CUDA qualification establishes what the assigned hardware supports. [Worked assignment](attention/assignment.md) · [Notebook](attention/attention_bottleneck.ipynb) · [Existing run archive](attention/example-metal-traces.zip)

### Quantization

**Would you deploy the INT8 classifier?** Read Volume I *Model Compression* and *Benchmarking*. Students must be able to distinguish calibration, validation, and final test sets. They compare floating-point inference with a calibrated lower-precision candidate on the same checkpoint and held-out examples, then repeat the comparison on a predeclared low-contrast slice. A software reference isolates quantization error. A packed implementation on eligible hardware lets them test the execution decision.

**Evidence and credit.** Submit held-out quality counts, paired prediction disagreements, actual model storage including scales, dispatch evidence, and timing for the same batch shapes. An implementation that dequantizes into ordinary floating-point operators can establish a numerical effect. To claim an integer-kernel speedup, identify the executed kernel and time the full workload against the deployed floating-point control. The classifier and reference teaching modules exist. The paired assignment, reference runs, and CUDA calibration are proposed. [Worked assignment](quantization/assignment.md) · [TinyTorch module](../../tinytorch/book/15_quantization.qmd)

### Late-worker collectives

**Should we tune the network or repair a late producer?** Read Volume II *Collective Communication* and *Distributed Training*. Start with the existing laptop worksheet. It computes the packing break-even point under stated schedule assumptions using the published NCCL observations. Students then identify where a two-rank training job with a delayed input batch first diverges. Compare all ranks with the same placement, payload, dtype and gradient order, a matched bare AllReduce, and a repair that removes the identified delay.

**Evidence and credit.** Submit rank timelines with an alignment method, the first divergent event, numerically matched gradients or optimizer updates, and unprofiled step times. Grade the explanation of why one rank can report a long collective even when the link is healthy. An offline packet permits the same interpretive decision. CPU/Gloo can show late arrival. A fresh NCCL run on a documented GPU pair would test the device path. The live two-rank case and its matched replay packet are proposed. [Existing collective worksheet](collectives/collective_case.ipynb)

## Extensions after the pilot

### Deadline serving

**Which batching policy serves the most correct requests on time?** After Volume II *Inference at Scale*, students who understand queues replay the same timestamped requests through a single replica. Compare immediate dispatch with bounded batching under quiet and bursty arrivals. Grade on scheduled arrivals, queue residence, service time, rejections, timeouts and correct, on-time completions over an identical observation window. A policy that drops more work can look faster by measuring only completions. CPU replay supports the scheduling argument. GPU service latency requires a run on the named device. An independent arrival driver and batching service are proposed additions. [MLPerf EDU harness](../../mlperf-edu/src/mlperf/harness.py)

### Structured sparsity

**Should we pack pruned weights?** After Volume I *Model Compression*, students who can implement a mask first compare the original and pruned model on held-out labels. They then run the same pruned weights in dense and supported packed formats. Count packing cost, serialized bytes including metadata, full-task quality, and amortized latency across batch sizes. Full credit requires separately identifying the quality effect of pruning and the execution effect of representation. A laptop can check masks and quality. A packed-kernel claim requires eligible hardware and dispatch evidence. This elective is proposed. [Chapter](../../books/vol1/10_model_compression/10_model_compression.qmd)

### Prefix reuse

**Does caching let an agent finish more accepted tasks?** After Volume III *KV Cache* and *Tool Calling*, students who can read a multi-turn trace replay identical requests with prefix reuse on and off while holding within-turn decoding fixed. Change one early prefix token in a control. Check requests with an independent task oracle. Grade on cache hits and reused tokens, time to first token, tool waits and accepted tasks per unit time. A high hit rate can coexist with unchanged completion time when tools dominate. The book has trace-based labs. A live inference-engine case is proposed. [Volume III companions](../../labs/vol3/README.md)

### Observation age

**Which frame should the controller receive?** After Volume IV *Perception* and *Placement*, students who can align timestamps replay identical camera arrivals under contention through FIFO and latest-frame queues. Track observation age at dispatch, frame drops, deadlines and inference time. Grade on identifying when faster model execution leaves stale input in the queue, and on stating what physical claim the replay permits. A replay supports software timing. Physical validation requires a qualified station, aligned instrumentation, and the studio's procedures. The chapter companions and studio plans exist. This instrumented case is proposed. [Physical AI studio](../../labs/vol4/README.md) · [Station reference](../../labs/vol4/labs/station-reference.md)
