# ML Systems Performance Labs

A proposed companion to the Machine Learning Systems books. Give students a working ML system, authority to change it, and a decision their measurements have to support. A lab ends when the student can explain what limited the workload, whether a change preserved its output, and where the recommendation stops applying.

Read the [portfolio recommendation](portfolio.md) for the intended learners, rationale, and course adoption choices. The [two-page sponsor draft](nvidia-proposal.pdf) summarizes the proposed partnership.

## Try the two prototypes

| Open | What happens on your laptop | Question to answer |
| --- | --- | --- |
| [Volume I · Does attention need a different kernel?](attention/attention_bottleneck.ipynb) | Run actual PyTorch attention on CPU, Apple Metal, or CUDA. The notebook checks outputs, times paired runs, and exports profiler traces. The NVIDIA Flash comparison probes the assigned runtime. | Which implementation ran, and does a change in attention latency matter to its enclosing encoder block? |
| [Volume II · Should a training job pack its gradients?](collectives/collective_case.ipynb) | Analyze the book’s published, single-node eight-H100 NCCL sweep offline using Python’s standard library. The original CSV is embedded and checked against its digest. | How much copying, waiting, and lost overlap can a packed reduction absorb before its estimated advantage disappears? |

For a first look without installing anything, open the [worked attention example on Apple Metal](attention/example-metal.html). Its [evidence archive](attention/example-metal-traces.zip) includes both the isolated operator and the enclosing encoder block. Each Chrome trace can be opened in [Perfetto](https://ui.perfetto.dev/).

Open either notebook in JupyterLab or the notebook editor in VS Code. For Colab, use **File → Upload notebook** and upload the file. The attention notebook needs PyTorch, NumPy, and a Python kernel. Select a GPU runtime for CUDA, run the preflight, and save the evidence ZIP before disconnecting. The collectives worksheet works with a CPU runtime. Its calculated schedule comparisons use published operation times. A fresh multi-GPU run is a separate experiment. [Colab FAQ](https://research.google.com/colaboratory/faq.html)

The proposal’s [editable Typst source](nvidia-proposal.typ) includes the compute-budget calculation.

## Where it fits in the book

The browser Co-Labs already ask students to predict, compare, and defend decisions. TinyTorch builds a profiler and teaches how operators work. MLPerf EDU already runs controlled inference and training assignments, checks quality, records hardware, and packages grading evidence. For a performance lab, start with one of those workloads, introduce a plausible diagnosis that could be wrong, and give students the data needed to distinguish explanations. A short reading points to the relevant chapter before class. Its Co-Lab supplies a prediction, and the executable lab tests it on an identified machine. [Co-Labs](../../labs/README.md) · [TinyTorch profiler](../../tinytorch/src/14_profiling/14_profiling.py) · [MLPerf EDU classroom sequence](../../mlperf-edu/site/labs/index.qmd)

### Proposed pilot and instructor materials

Teach input starvation, FlashAttention, quantization, then late-worker collectives. The first case teaches students to follow idle time on a timeline. Attention and quantization then test how kernel choice and numerical representation affect a user's workload. Collectives adds a second rank that can change the cause of an apparent bottleneck. Deadline serving, structured sparsity, prefix reuse, and observation age are extensions for a later offering.

| If you are deciding… | Start here |
| --- | --- |
| Whether to fund the pilot | [Two-page sponsor draft](nvidia-proposal.pdf) and [resource request, access tiers, and assumptions](resources.md) |
| Which investigation belongs in a course | [Ordered portfolio with workloads, controls, and evidence](portfolio.md) and [four-volume chapter map](chapter-map.md) |
| What students would actually do | [FlashAttention assignment](attention/assignment.md) and [quantization assignment](quantization/assignment.md) |
| How to grade when AI can write the patch | [Pair investigation, individual transfer task, and grading rubric](assessment.md) |

The proposed pilot combines experiments from the first two volumes. The chapter map records which later chapters can use those experiments directly, which supply a related concept, and where another teaching method fits better. Each volume can use its own starter and a short introduction to the trace format.

## Infrastructure worth building

1. **A workload and a way to change it.** Maintain plain Python implementations with a small notebook front end and a terminal command that executes the same experiment. Give each case a pinned environment, a quick CPU input, a calibrated GPU input, a correctness oracle, and an unfamiliar follow-up workload. The self-contained pilot trades a longer notebook for portability. Extract shared instrumentation when the second live case uses it.
2. **An evidence package instructors can reopen.** Save versions, device and topology, input and code hashes, measurement scope and units, raw synchronized samples, a trace, quality checks, and a short decision. Separate unprofiled timing from trace capture. Preflight CUDA execution, device events in the trace, and optional Nsight Compute counters separately. Start with PyTorch Profiler, use Nsight Systems for host/device and rank timelines, then introduce Nsight Compute when a question needs hardware counters. Reuse MLPerf EDU’s [fingerprints](../../mlperf-edu/src/mlperf/fingerprint.py), [manifests](../../mlperf-edu/src/mlperf/manifest.py), and [assignment contracts](../../mlperf-edu/src/mlperf/assignment.py). [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html) · [NVIDIA counter permissions](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)
3. **A trace library and a compute appointment.** Provide downloadable raw reference runs with GPU model, driver, workload, topology, capture command, and redistribution terms. Separate student-run evidence from supplied traces and model predictions. Offer a queued or booked session for students to collect fresh evidence. Pilot the image on the exact allocation, publish tested shapes, cache dependencies, cap job lifetime, and persist or download results. Capture multi-node cases centrally if an instructor teaches network effects.
4. **An instructor kit and a maintenance owner.** Add a chapter/slide link, learner starter, instructor key with competing diagnoses, evidence validator, and a small transfer case. An LMS can accept the exported files. A TA should rerun the reference cases whenever the framework, driver, or classroom card changes. A routine CPU smoke run and scheduled GPU qualification catch broken paths between offerings. Using AI to draft patches or propose bottlenecks fits the exercise. A student earns credit by tracing the effect, preserving the workload contract, and explaining a fresh case.

## Notebook hosts and related work

| Option | Role in a book adoption | First check |
| --- | --- | --- |
| Local JupyterLab / VS Code | Main authoring and student entry point. The same files work in a familiar editor with a local or assigned remote kernel. CPU and Apple Metal cover output checks and local experiments. | Inspect the hardware that ran the code. Use a CUDA host for CUDA kernel evidence and a suitably configured host for device counters. [VS Code notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) |
| Consumer Colab | Short public single-GPU experiments. A student can upload a standalone notebook. | Assigned hardware and availability vary. Export receipts. Google restricts distributed workers on the free tier. [Colab FAQ](https://research.google.com/colaboratory/faq.html) |
| Native marimo / molab | The most relevant alternative to test for Co-Lab authors. A native Python workload can have a marimo front end. molab offers hosted NVIDIA GPUs and coding-agent integration. | Validate the course’s sharing settings, capacity, and profiler access. Browser-only marimo/WASM can teach predictions and inspect exports. [molab](https://marimo.io/blog/reintroducing-molab) · [WASM guide](https://docs.marimo.io/guides/wasm/) |
| Campus course cluster or reserved cloud | Default for a graded class. Provide a consistent image, staggered GPU slots, a dual-GPU host, storage, and staff access. Harvard’s academic computing service is a candidate to approach. | Confirm teaching allocation, topology, counter permissions, peak concurrent seats, retention, and billing. Reserved cloud capacity can incur charges while idle. [Harvard Academic Computing](https://atg.fas.harvard.edu/academic-computing) · [Colab Enterprise reservations](https://docs.cloud.google.com/colab/docs/reservations) |

Stanford CS336 already teaches profiling, Triton FlashAttention, and distributed training. GPU MODE gives developers kernel problems and a leaderboard. NVIDIA’s Deep Learning Institute (DLI) already co-develops accelerated computing and generative AI teaching kits. A faculty member adopting MLSysBook should be able to assign one small, chapter-specific case to students who know Python and grade their explanation on a second workload. That is the contribution this project can test. [Stanford CS336](https://cs336.stanford.edu/) · [GPU MODE problems](https://github.com/gpu-mode/reference-kernels) · [NVIDIA Teaching Kits](https://developer.nvidia.com/teaching-kits)

## One-term pilot

**Qualify the exercise.** An author and performance engineer qualify the single-device and dual-device cases on the target classroom image. They verify output checks, operator and kernel visibility, trace portability, and the end-to-end cost of a student attempt. A teaching fellow tests the laptop-only path. Arrange the dual-GPU node before promising a live collective section.

**Teach and evaluate.** Trial the single-machine cases first, then the late-worker case. Use equivalent unfamiliar workloads before and after the unit. Score the diagnosis, cited trace events, correctness, and the student’s response when the workload changes. Track setup failures, unavailable backends, GPU-hours, and TA intervention. Record the cohort and missing submissions so an instructor can interpret the result.

**Decide on expansion.** The teaching team should be able to reproduce the reference runs, grade a supported decision to keep the baseline, and teach a student who arrives without a discrete GPU. Review student transfer and the measured access burden with the partner before funding additional volumes.

Ask the NVIDIA contact for a DLI curriculum counterpart, a technical reviewer familiar with Nsight/NCCL, reserved access for custom code, and sponsorship for a teaching fellow to own the assignments and qualification. The [resource request](resources.md) distinguishes the proposed allocation from NVIDIA’s published educator offerings. Confirm local rates, custom-code capacity, and distribution terms with the host and sponsor before booking.
