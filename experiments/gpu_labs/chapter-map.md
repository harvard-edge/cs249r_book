# Where the performance labs fit in the four books

Start with the chapter whose engineering decision the student can defend. An instructor teaching Model Compression can assign the quantization case on its own. A systems course can sequence the four proposed pilot cases. Students find the producer that leaves a GPU idle, discover which attention backend actually ran, decide whether lower precision preserves enough task quality, then explain how one late worker slows a synchronized step. Each case adds a new reason that an apparently faster implementation might fail to help the user.

The existing chapters, browser Co-Labs, TinyTorch profiler, and MLPerf EDU assignments give instructors predictions, runnable workloads, and quality checks to build on. The performance assignment adds a comparison on identified hardware and a decision supported by a trace. A student may use AI to propose a patch. For individual assessment, give the student a fresh trace and ask which event supports their diagnosis, which competing explanation remains plausible, and what would change their recommendation. [Browser Co-Labs](../../labs/README.md) · [TinyTorch profiler](../../tinytorch/src/14_profiling/14_profiling.py) · [MLPerf EDU assignments](../../mlperf-edu/site/labs/index.qmd) · [Assessment](assessment.md)

## Choose a case

| Stage | Case | What the case contributes |
| --- | --- | --- |
| Pilot | [Input starvation][input-starvation] | Diagnose idle gaps with a device-resident input control. Transfer the diagnosis to a fresh input trace. |
| Pilot | [FlashAttention][flashattention] | Identify the executed backend, check agreement, and test whether the operator gain survives inside an encoder block. |
| Pilot | [Quantization][quantization] | Compare a floating-point baseline with a low-precision candidate against held-out labels. Inspect actual execution, quality, and cost. |
| Pilot | [Late-worker collectives][late-worker-collectives] | Compare rank timelines and a bare collective at equal payload. Check the training update after the repair. |
| Extension | [Deadline serving][deadline-serving] | Adds a time-stamped arrival stream and deadlines. Grade correct, on-time completions under load. |
| Extension | [Structured sparsity][structured-sparsity] | Adds pruning and hardware-specific packing. Isolate their quality and execution effects with separate controls. |
| Extension | [Prefix reuse][prefix-reuse] | Extends the timing boundary from a model call to a multi-turn task with an independent acceptance test. |
| Extension | [Observation age][observation-age] | Extends the timing boundary from model execution to the age of a frame at dispatch. Station evidence is needed for claims about physical actuation. |

**Implementation.** The proposal branch started with a runnable [attention notebook](attention/attention_bottleneck.ipynb), a [worked Metal run](attention/example-metal.html), and an [offline collective worksheet](collectives/collective_case.ipynb) built around a published NCCL sweep. These support a laptop introduction. A CUDA FlashAttention claim needs evidence of the backend that ran on the particular GPU. The live late-worker case needs distinct rank traces and an update check. The tables describe teaching scope and proposed assessment artifacts. The [case portfolio](portfolio.md) tracks implementations and outstanding classroom qualification.

## Read the map

**Direct** means the case can test a central chapter claim with the stated evidence. **Conceptual** means an instructor can reuse a result for discussion or transfer practice. **No natural fit** identifies chapters whose central question requires a different experiment. A direct fit with a proposed extension still requires building or qualifying that extension.

The crosswalk follows all 71 numbered teaching chapters, including each introduction and synthesis chapter. It excludes front matter, unnumbered part introductions, appendices, references, glossaries, and study sheets. The HTML and PDF Quarto configurations agree on chapter order in all four volumes. Each row links to the chapter source and uses its displayed title. The pilot column below is a subset of the direct-fit column.

| Volume | Chapters | Direct with a pilot | Direct with any case | Conceptual | No natural fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| I | 16 | 6 | 7 | 7 | 2 |
| II | 17 | 4 | 5 | 5 | 7 |
| III | 20 | 0 | 3 | 7 | 10 |
| IV | 18 | 0 | 2 | 8 | 8 |
| **All volumes** | **71** | **10** | **17** | **27** | **27** |

Volumes I and II support a sequence in single-machine and distributed performance. Volume III’s strongest extension measures whether reusing a prefix helps finish an accepted task. Volume IV’s strongest extension measures whether a frame is still fresh at dispatch. Courses on persistent agent state, governance, or physical safety need evidence those exercises do not produce.

## Volume I · Introduction to Machine Learning Systems

Chapter order follows the [Quarto contents](../../books/config/_quarto-html-vol1.yml).

| Chapter | Fit | Case | What an instructor can assess |
| --- | --- | --- | --- |
| [01 · Introduction](../../books/vol1/01_introduction/01_introduction.qmd) | Conceptual | [Input starvation][input-starvation] | Use a host/device timeline to explain how data preparation limits a working model. This illustrates one bottleneck in the chapter’s broader account of ML systems. |
| [02 · System Paradigms](../../books/vol1/02_system_paradigms/02_system_paradigms.qmd) | Conceptual | [Quantization][quantization] | Compare weight footprints against a stated device budget. A result on one accelerator leaves the other deployment regimes open. |
| [03 · ML Lifecycle](../../books/vol1/03_ml_lifecycle/03_ml_lifecycle.qmd) | Conceptual | [Quantization][quantization] | Trace one precision change from the model artifact to its quality check and deployment measurement. Retraining and operation over time are outside the case. |
| [04 · Data Engineering](../../books/vol1/04_data_engineering/04_data_engineering.qmd) | Direct | [Input starvation][input-starvation] | Test whether the input path can sustain the consumer. Mark decode, batch, and transfer intervals and compare examples per second against a device-resident control with the same samples. |
| [05 · Neural Computation](../../books/vol1/05_nn_computation/05_nn_computation.qmd) | Conceptual | [Quantization][quantization] | Compare predictions on fixed inputs after a change in numerical representation. Use the mismatches to discuss inference arithmetic. |
| [06 · Network Architectures](../../books/vol1/06_nn_architectures/06_nn_architectures.qmd) | Conceptual | [FlashAttention][flashattention] | Use the same query, key, and value tensors to distinguish the attention operation from its implementation. Submit an output-error comparison. Comparing architectures would require a second model. |
| [07 · ML Frameworks](../../books/vol1/07_frameworks/07_frameworks.qmd) | Direct | [FlashAttention][flashattention] | Determine which kernel the framework dispatches. Pair the recorded backend or explicit fallback with the operator trace and an output-equivalence check. |
| [08 · Model Training](../../books/vol1/08_training/08_training.qmd) | Direct | [Input starvation][input-starvation] | Determine whether a training step waits on its next batch. Submit the producer/consumer timeline and the unprofiled step or whole-run timing before and after one input change. |
| [09 · Data Selection](../../books/vol1/09_data_selection/09_data_selection.qmd) | No natural fit | — | Data selection changes which examples reach training. The input lab holds sample identity and order fixed to isolate delivery cost. |
| [10 · Model Compression](../../books/vol1/10_model_compression/10_model_compression.qmd) | Direct | [Quantization][quantization] · [Structured sparsity][structured-sparsity] | For quantization, submit the held-out quality change alongside bytes and latency. For sparsity, compare original and pruned quality, then time the same pruned weights in dense and packed formats. |
| [11 · Hardware Acceleration](../../books/vol1/11_hw_acceleration/11_hw_acceleration.qmd) | Direct | [FlashAttention][flashattention] | Test when fusing attention changes performance on the assigned device. Identify the dispatched implementation and compare latency and peak allocation across shapes. A DRAM-traffic claim needs device counters. |
| [12 · Benchmarking](../../books/vol1/12_benchmarking/12_benchmarking.qmd) | Direct | [FlashAttention][flashattention] | Test whether a kernel-level conclusion survives a change in benchmark scope. Submit paired timing samples for the operator and enclosing block with hardware, shapes, and correctness tolerance. |
| [13 · Model Serving](../../books/vol1/13_model_serving/13_model_serving.qmd) | Direct | [Deadline serving][deadline-serving] | Select a batching window under a deadline. Report arrival-to-completion latency, timeouts, and correct on-time completions per second on the same arrival stream. |
| [14 · ML Operations](../../books/vol1/14_ml_ops/14_ml_ops.qmd) | Conceptual | [Deadline serving][deadline-serving] | Turn the case’s late or rejected requests into a candidate operational alert. Supply the numerator, denominator, and observation window. A production rollout needs separate evidence. |
| [15 · Responsible Engineering](../../books/vol1/15_responsible_engr/15_responsible_engr.qmd) | No natural fit | — | The cases lack a population, a governance decision, or an energy and lifecycle assessment against which to evaluate responsible deployment. |
| [16 · Conclusion](../../books/vol1/16_conclusion/16_conclusion.qmd) | Conceptual | [Input starvation][input-starvation] · [Quantization][quantization] | Use the before/after timeline and quality–footprint comparison to explain one interaction between data, algorithm, and machine in a final synthesis. |

## Volume II · Scaling Machine Learning Systems

Chapter order follows the [Quarto contents](../../books/config/_quarto-html-vol2.yml).

| Chapter | Fit | Case | What an instructor can assess |
| --- | --- | --- | --- |
| [01 · Introduction](../../books/vol2/01_introduction/01_introduction.qmd) | Conceptual | [Late-worker collectives][late-worker-collectives] | Use the difference between worker arrival times to explain how a local delay propagates to a synchronized step. The proposed live case covers one node. |
| [02 · Compute Infrastructure](../../books/vol2/02_compute_infrastructure/02_compute_infrastructure.qmd) | Direct | [Quantization][quantization] | Test whether reduced precision improves sustained throughput on the assigned accelerator. Submit actual execution dtype or backend, observed throughput, memory footprint, and held-out quality. |
| [03 · Network Fabrics](../../books/vol2/03_network_fabrics/03_network_fabrics.qmd) | Conceptual | [Late-worker collectives][late-worker-collectives] | Use a matched bare collective and the documented node topology to challenge a link-saturation diagnosis. A claim about fabric topology or cross-node bandwidth needs a separate network run. |
| [04 · Data Storage](../../books/vol2/04_data_storage/04_data_storage.qmd) | Conceptual | [Input starvation][input-starvation] | Use stage timestamps and the device-resident control to bound how much throughput the input path costs. Isolating distributed storage would require storage instrumentation. |
| [05 · Collective Communication](../../books/vol2/05_collective_communication/05_collective_communication.qmd) | Direct | [Late-worker collectives][late-worker-collectives] | Use per-rank arrival times and a payload-matched bare AllReduce to separate collective waiting from incurred transfer time. The existing offline worksheet supplies a separate message-size comparison. |
| [06 · Distributed Training](../../books/vol2/06_distributed_training/06_distributed_training.qmd) | Direct | [Late-worker collectives][late-worker-collectives] | Test how one late producer affects synchronous data parallelism. Submit both rank timelines, an unprofiled step time, and a gradient or parameter-update agreement check at fixed global batch. |
| [07 · Fault Tolerance](../../books/vol2/07_fault_tolerance/07_fault_tolerance.qmd) | No natural fit | — | A worker that arrives late still completes the step. Checkpoint recovery, restarts, and lost work require a failure-and-recovery exercise. |
| [08 · Fleet Orchestration](../../books/vol2/08_fleet_orchestration/08_fleet_orchestration.qmd) | No natural fit | — | Resource admission and placement across competing jobs require a scheduler and job mix. The collective case fixes rank placement. |
| [09 · Fleet Efficiency](../../books/vol2/09_performance_engineering/09_performance_engineering.qmd) | Direct | [Late-worker collectives][late-worker-collectives] | Test whether removing a rank stall changes useful training progress. Account for accepted updates and elapsed step time with the same global batch and update check. |
| [10 · Serving at Scale](../../books/vol2/10_inference/10_inference.qmd) | Direct | [Deadline serving][deadline-serving] | Compare quiet and bursty arrivals under the same request deadline. Submit per-request outcomes, tail latency, and accepted on-time throughput for both batching policies. |
| [11 · Edge Intelligence](../../books/vol2/11_edge_intelligence/11_edge_intelligence.qmd) | Conceptual | [Quantization][quantization] | Use the footprint and quality comparison to evaluate one constraint on an edge deployment. Claims about adaptation or device energy require an edge workload and local measurements. |
| [12 · ML Operations at Scale](../../books/vol2/12_ops_scale/12_ops_scale.qmd) | No natural fit | — | Fleet operations needs model versions, routing, rollout, and rollback across replicas. A single-replica measurement supplies none of that evidence. |
| [13 · Security & Privacy](../../books/vol2/13_security_privacy/13_security_privacy.qmd) | No natural fit | — | The cases provide no threat model, attack evaluation, or privacy budget for a fleet. |
| [14 · Robust AI](../../books/vol2/14_robust_ai/14_robust_ai.qmd) | No natural fit | — | Fixed held-out examples guard a lab’s workload contract. They do not test robustness under distribution shift or environmental change. |
| [15 · Sustainable AI](../../books/vol2/15_sustainable_ai/15_sustainable_ai.qmd) | No natural fit | — | Timing and peak memory do not establish energy use or emissions. The portfolio has no energy-metered comparison with a declared accounting boundary. |
| [16 · Responsible AI](../../books/vol2/16_responsible_ai/16_responsible_ai.qmd) | No natural fit | — | Fairness and accountability require subgroup outcomes and governance evidence beyond the performance workloads. |
| [17 · Conclusion](../../books/vol2/17_conclusion/17_conclusion.qmd) | Conceptual | [Late-worker collectives][late-worker-collectives] · [Deadline serving][deadline-serving] | Use a rank timeline and an arrival log to contrast scaling constraints for training and serving. State where each single-node observation stops transferring. |

## Volume III · Agentic Machine Learning Systems

Chapter order follows the [Quarto contents](../../books/config/_quarto-html-vol3.yml).

| Chapter | Fit | Case | What an instructor can assess |
| --- | --- | --- | --- |
| [01 · Introduction](../../books/vol3/01_introduction/01_introduction.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Use a completed multi-turn task to distinguish a faster invocation from an accepted outcome. Submit both timing boundaries and the acceptance result. |
| [02 · The Foundation Model](../../books/vol3/02_foundation_model/02_foundation_model.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Compare the first-token timing of identical requests with reuse enabled and disabled. Separate prefill work from decode and tool time inside a model invocation. |
| [03 · Test-Time Compute](../../books/vol3/03_test_time_compute/03_test_time_compute.qmd) | No natural fit | — | The case fixes the model and task. Inference-time search needs alternative candidate-generation budgets and verifier outcomes. |
| [04 · Context Engineering](../../books/vol3/04_context_engineering/04_context_engineering.qmd) | Direct | [Prefix reuse][prefix-reuse] | Test whether the organization of the context preserves a reusable prefix. Pair the tokenized prefix and reused-token count with first-token latency for an early-prefix edit. |
| [05 · KV Cache Management](../../books/vol3/05_kv_cache/05_kv_cache.qmd) | Direct | [Prefix reuse][prefix-reuse] | Compare cross-turn reuse on and off with within-turn decoding unchanged. Submit reused-token counts, matched requests, first-token latency, and the result of an early-prefix edit. |
| [06 · Long-Term Memory](../../books/vol3/06_long_term_memory/06_long_term_memory.qmd) | No natural fit | — | Persistent retrieval needs a record written and recovered across sessions. A cached token prefix supplies neither a retrieval decision nor a persistent-memory evaluation. |
| [07 · Tool Calling](../../books/vol3/07_tool_calling/07_tool_calling.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Attribute elapsed task time to model and tool spans. Tool wait can explain a small end-to-end gain, while tool schema, retries, and effects need separate tests. |
| [08 · Agent Sandboxes](../../books/vol3/08_sandboxes/08_sandboxes.qmd) | No natural fit | — | A sandbox exercise must test isolation, permissions, or containment. The task’s tool time cannot establish those properties. |
| [09 · Agent Security](../../books/vol3/09_security/09_security.qmd) | No natural fit | — | The cache comparison does not exercise hostile input, trust boundaries, or unauthorized tool effects. |
| [10 · The Agent Harness](../../books/vol3/10_agent_harness/10_agent_harness.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Use the trajectory trace to locate model calls, waits, and termination at the acceptance check. The fixed harness offers no comparison of continuation policies. |
| [11 · Durable Execution](../../books/vol3/11_durable_execution/11_durable_execution.qmd) | No natural fit | — | Durability requires a persisted trajectory and a resume after interruption. Reusing a prefix on a live worker cannot verify restart behavior. |
| [12 · Failure Recovery](../../books/vol3/12_failure_recovery/12_failure_recovery.qmd) | No natural fit | — | Recovery after partial external effects requires an injected failure and evidence of compensation or reconciliation. |
| [13 · Agent Evaluation](../../books/vol3/13_evaluation/13_evaluation.qmd) | Direct | [Prefix reuse][prefix-reuse] | Apply the independent task acceptance test to both policies. Submit per-task verdicts and accepted tasks per unit time, retaining failed attempts in the denominator of elapsed time. |
| [14 · Operating Agents](../../books/vol3/14_agent_operations/14_agent_operations.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Use model-call and tool spans to explain a slow trajectory in a trace review. Production incident detection and staged release need operational evidence. |
| [15 · Trajectory Curation](../../books/vol3/15_trajectory_curation/15_trajectory_curation.qmd) | No natural fit | — | Corpus curation requires examples, labels, and split decisions. The reuse experiment keeps the task set fixed. |
| [16 · Trajectory Fine-Tuning](../../books/vol3/16_fine_tuning/16_fine_tuning.qmd) | No natural fit | — | No case trains on serialized trajectories or evaluates a fine-tuning update. Inference cache reuse cannot test loss masking or training-batch construction. |
| [17 · Reinforcement Learning from Verifiable Rewards](../../books/vol3/17_rlvr/17_rlvr.qmd) | No natural fit | — | The cases do not update a policy using verifiable rewards or compare outcomes before and after such an update. |
| [18 · Multi-Agent Coordination](../../books/vol3/18_multi_agent/18_multi_agent.qmd) | No natural fit | — | Synchronized GPU ranks have no delegation or task ownership. Agent coordination needs distinct agents, handoffs, and a shared task outcome. |
| [19 · Agent Economics](../../books/vol3/19_agent_economics/19_agent_economics.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Compare total time per accepted task with the change in model-call time. A monetary cost-per-accepted-task claim also needs prices and accounting for all chargeable resources. |
| [20 · Conclusion](../../books/vol3/20_conclusion/20_conclusion.qmd) | Conceptual | [Prefix reuse][prefix-reuse] | Use a paired trajectory and its acceptance receipt to revisit where a local optimization helps the complete task. Other state and action boundaries remain discussion topics. |

## Volume IV · Physical AI

Chapter order follows the [Quarto contents](../../books/config/_quarto-html-vol4.yml).

| Chapter | Fit | Case | What an instructor can assess |
| --- | --- | --- | --- |
| [01 · The Causal Boundary](../../books/vol4/01_boundary/01_boundary.qmd) | Conceptual | [Observation age][observation-age] | Distinguish a newly computed output from a fresh observation by annotating capture and dispatch on one replay. A physical effect needs separate station evidence. |
| [02 · The Physical Body](../../books/vol4/02_body/02_body.qmd) | Conceptual | [Observation age][observation-age] | Budget elapsed time from a captured frame to dispatch. This covers measurement freshness among the body’s budgets. Plant dynamics and energy require their own instrumentation. |
| [03 · The Cognitive Brain](../../books/vol4/03_brain/03_brain.qmd) | Conceptual | [Observation age][observation-age] | Compare model duration with the age of its input at dispatch. The timing decomposition illustrates one cost of a fresh policy evaluation. |
| [04 · The Nervous System](../../books/vol4/04_nervous/04_nervous.qmd) | Conceptual | [Observation age][observation-age] | Read capture cadence, queue waits, and missed software deadlines from the replay. The control processor’s isolation and hard timing guarantees need station-level evidence. |
| [05 · Physical Data](../../books/vol4/05_data/05_data.qmd) | Conceptual | [Observation age][observation-age] | Identify which captured observation reaches dispatch under each queue policy. Use frame IDs and timestamps to discuss temporal alignment before pairing observations with action labels. |
| [06 · Policy Training](../../books/vol4/06_training/06_training.qmd) | No natural fit | — | Closed-loop policy learning requires environment interaction or demonstrations and a training outcome. The observation replay keeps the model fixed. |
| [07 · Closed-Loop Evaluation](../../books/vol4/07_evaluation/07_evaluation.qmd) | No natural fit | — | A recorded input stream cannot react to a policy’s action. Software timing alone cannot grade a closed-loop task or establish a physical success rate. |
| [08 · Sensor Perception](../../books/vol4/08_perception/08_perception.qmd) | Direct | [Observation age][observation-age] | Replay the same arrivals through FIFO and latest-frame policies. Submit capture-to-dispatch age, dropped frames, and deadline misses under the same contention condition. |
| [09 · Spatial Memory](../../books/vol4/09_memory/09_memory.qmd) | Conceptual | [Observation age][observation-age] | Use a dated frame to propose when a stored observation should expire. Map uncertainty, coordinate transforms, and belief updates need an estimator. |
| [10 · Grounded Intent](../../books/vol4/10_intent/10_intent.qmd) | No natural fit | — | Grounding requires checking a proposed goal against the scene and task contract. Timestamping frames does not evaluate a proposed goal. |
| [11 · Trajectory Planning](../../books/vol4/11_planning/11_planning.qmd) | No natural fit | — | Trajectory planning requires generating a replacement and checking its dynamic feasibility and continuity. The recorded pipeline stops at dispatch timing. |
| [12 · Safety Enforcement](../../books/vol4/12_enforcement/12_enforcement.qmd) | No natural fit | — | A freshness threshold can reject stale software input. Physical stopping and constraint enforcement require a tested gate, plant state, and actuation evidence. |
| [13 · Workload Placement](../../books/vol4/13_placement/13_placement.qmd) | Direct | [Observation age][observation-age] | Test whether shared-resource contention consumes the dispatch budget. Compare the same arrivals under controlled load, partition model time from queueing, and report age and deadline misses for each policy. |
| [14 · Supervisory Intervention](../../books/vol4/14_intervention/14_intervention.qmd) | No natural fit | — | Operator takeover requires a human or a stated response model, an authority transfer, and a confirmed machine state. The replay contains no intervention. |
| [15 · Adversarial Verification](../../books/vol4/15_verification/15_verification.qmd) | Conceptual | [Observation age][observation-age] | Use an intentionally backlogged stream and an explicit maximum-age oracle for one software fault trial. Record the injected condition, drop or dispatch decision, and timestamp evidence. |
| [16 · Deployment Release](../../books/vol4/16_release/16_release.qmd) | No natural fit | — | Release requires a physical operating envelope and evidence for its release criteria. An offline timing report can inform a review but cannot authorize deployment. |
| [17 · Responsible Physical AI](../../books/vol4/17_responsibility/17_responsibility.qmd) | No natural fit | — | Responsibility requires an accountable decision-maker, oversight evidence, and consequences of an action. The camera replay ends before a physical action. |
| [18 · Engineering Physical AI](../../books/vol4/18_frontier/18_frontier.qmd) | Conceptual | [Observation age][observation-age] | Use a replayed stale frame to identify which timing claim transfers to another machine and which claim would require a qualified station trial. |

[input-starvation]: portfolio.md#input-starvation
[flashattention]: portfolio.md#flashattention
[quantization]: portfolio.md#quantization
[late-worker-collectives]: portfolio.md#late-worker-collectives
[deadline-serving]: portfolio.md#deadline-serving
[structured-sparsity]: portfolio.md#structured-sparsity
[prefix-reuse]: portfolio.md#prefix-reuse
[observation-age]: portfolio.md#observation-age
