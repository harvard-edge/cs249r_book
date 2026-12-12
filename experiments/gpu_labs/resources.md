# Resources for a one-term NVIDIA teaching pilot

We propose a class of 24 students working in 12 pairs. We ask NVIDIA to sponsor a teaching fellow for the term, provide or underwrite **80 provisional GPU-hours** for custom notebooks, and nominate a performance engineer to review the exercises. We would also welcome an introduction to the Deep Learning Institute (DLI) university curriculum team. The MLSysBook faculty lead would oversee the pilot, and the host university would enroll students and collect their submissions. The partners would agree on a class date, host, and funding.

## Classroom reservations

A GPU-hour is one GPU assigned for one hour. A pair needs a single device for each of the input pipeline, attention, and quantization labs. For the collective lab, both GPUs must be on the same host at the same time. Reserve an hour per pair per case, including setup, unprofiled timing, a short trace capture, and export. The dry run will establish how long these tasks actually take.

| Use | Proposed reservation | GPU-hours |
| --- | --- | ---: |
| Three single-GPU labs | Each of 12 pairs books one hour for each lab | 36 |
| Collective lab | Each pair books the dual-GPU host for one hour | 24 |
| Staff qualification | Test the course image, run the instructor keys, and capture reference traces | 12 |
| Repeats | Reserve capacity for failed sessions and makeups | 8 |
| **Pilot total** | **One cohort** | **80** |

An example schedule uses four single-GPU seats in three one-hour waves per lab. One dual-GPU host needs twelve one-hour appointments for the collective lab, which can be spread across the week. The two host configurations can be booked on different dates. Students prepare inputs and inspect their exported traces on laptops, freeing the GPUs for the next pair.

Use a campus allocation or a provider reservation with a course-managed login. Before committing, the operator should quote the single-GPU and dual-GPU **node-hour** rates, the minimum reservation, charges for idle capacity, and storage and transfer charges. Ask the university for its loaded hourly teaching-fellow rate. These quotes determine the cash request and the value of any in-kind contribution.

For a different enrollment, allow five student GPU-hours per pair at the assumed session length, then add staff and repeat time. If the dry run requires 90 minutes per case, the same cohort would need **110 GPU-hours**, holding the two allowances fixed. Run this command in this directory to reproduce both estimates from the [proposal’s budget variables](nvidia-proposal.typ).

```sh
typst eval --root . '{ import "nvidia-proposal.typ": learners, pairs, single, dual, staff, retry, total; (learners: learners, pairs: pairs, single: single, dual: dual, staff: staff, retry: retry, total: total, longer_sessions: (single + dual) * 1.5 + staff + retry) }'
```

## People, equipment, and handoff

| When | Who and proposed effort | What they hand over |
| --- | --- | --- |
| Before enrollment | The faculty lead owns the learning goals. The teaching fellow prepares the four assignments. Budget eight fellow hours per week for twelve weeks across the term (96 person-hours). The host operator qualifies the image. | A pinned CUDA/PyTorch environment, student accounts or course-issued sessions, and a staff run on each target configuration. Each pair must be able to save a trace and reopen it on a laptop. |
| Before live GPU sessions | Request a two-hour technical review from an NVIDIA performance engineer, covering the course image, profiler permissions, and reference traces. | A reviewed reference run per case. Record the GPU model, software versions, attention backend, quantized operator and dtype, and dual-GPU topology where applicable. |
| During and after class | The fellow schedules the pairs, grades their diagnoses on an unfamiliar trace, and records retries and actual use. Request a one-hour post-pilot curriculum review with the faculty lead and an NVIDIA university curriculum contact. | A reusable instructor key, traces cleared for redistribution, and a pilot report with completed and missed submissions, diagnostic errors, actual GPU-hours, and a recommendation for the next cohort. |

The classroom image must permit students to run custom code and capture a host/device timeline. Use Nsight Systems to match a gap in GPU work to input or transfer activity and compare the two ranks’ timelines. Run a bare NCCL collective at the same payload and placement to give the class an interconnect reference. Time the final comparisons with profiling disabled. Staff can capture optional hardware counters on an approved host if the classroom runtime restricts counter access. [Nsight Systems](https://developer.nvidia.com/nsight-systems) · [NCCL Tests](https://github.com/NVIDIA/nccl-tests) · [NVIDIA counter-permission guidance](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)

If reservations fall through, run the single-GPU sessions on a qualified campus machine in smaller waves. For the collective case, the class can analyze the [existing NCCL worksheet](collectives/collective_case.ipynb) or a staff-captured two-rank trace. The report should distinguish students who collected a live trace from those who diagnosed a supplied trace. The [attention prototype](attention/attention_bottleneck.ipynb) also supports laptop preparation while staff qualify the GPU backend.

## Fit with NVIDIA’s published programs

NVIDIA co-develops Teaching Kits with university faculty. Its Accelerated Computing kit covers host/device transfers and multi-GPU systems, which makes the DLI curriculum team a plausible reviewer and adoption partner. Teaching Kit members can receive codes for self-paced DLI courses subject to program approval and limits. The proposed custom-notebook reservations and teaching-fellow support would require a separate agreement. NVIDIA’s open-source courses provide a precedent for downloadable materials. The partners would agree on distribution of the new assignments and traces. [DLI Teaching Kit Program](https://developer.nvidia.com/teaching-kits) · [NVIDIA Open Source Courses](https://www.nvidia.com/en-us/training/open-source/)

As checked December 10, 2026, NVIDIA’s U.S. Academic Grant Program page says applications are closed. Its published criteria concern research proposals and include a full-time faculty applicant at an accredited institution that awards research doctorates. We propose a direct teaching collaboration and would seek a named curriculum contact before arranging a class. [NVIDIA Academic Grant Program](https://www.nvidia.com/en-us/industries/higher-education-research/academic-grant-program/)
