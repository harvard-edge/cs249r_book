#set document(title: "ML Systems Performance Labs", author: "MLSysBook", description: "A proposed teaching collaboration for NVIDIA")
#let ink = rgb("#182A32")
#let teal = rgb("#095E63")
#let muted = rgb("#46616B")
#let light = rgb("#E9F3F2")
#set page(paper: "us-letter", margin: (top: 0.86in, bottom: 0.76in, x: 0.78in),
  header: [#set text(font: "Avenir Next", size: 9pt, fill: muted, weight: "semibold")
    MLSysBook #h(1fr) NVIDIA collaboration proposal · Discussion draft
    #v(4pt)#line(length: 100%, stroke: 0.6pt + rgb("#A8BCBE"))],
  footer: [#line(length: 100%, stroke: 0.6pt + rgb("#A8BCBE"))
    #set text(font: "Avenir Next", size: 9pt, fill: muted)
    Machine Learning Systems #h(1fr) #context counter(page).display() / 2])
#set text(font: "Avenir Next", size: 11.3pt, fill: ink)
#set par(leading: 0.68em, spacing: 9pt, justify: false)
#let title(body) = block(below: 9pt)[#text(font: "Georgia", size: 29pt, fill: ink, body)]
#let sub(body) = block(above: 11pt, below: 4pt)[#text(size: 14pt, weight: "bold", fill: teal, body)]
#let boxnote(body) = block(fill: light, inset: (x: 12pt, y: 10pt), width: 100%, stroke: (left: 2pt + teal), body)
#let cite(url, body) = link(url, text(fill: teal, body))
#let learners = 24
#let pairs = calc.div-euclid(learners,2)
#let single = pairs * 3
#let dual = pairs * 2
#let staff = 12
#let retry = 8
#let total = single + dual + staff + retry

#title[ML Systems Performance Labs]
A student replaces an attention routine with a fused kernel. The model still gives the right answer. Did the change help the person waiting for the result? Answering that question requires a workload, a trace, and a defensible comparison.

#sub[The teaching opportunity]
The Machine Learning Systems books teach readers to predict where a system will spend time. Slides and browser-based Co-Labs help instructors teach those predictions. TinyTorch students build a framework and a profiler. MLPerf EDU supplies executable workloads, quality checks, and assignments on controlled benchmarking. We propose a companion series in which students use those foundations to diagnose an unfamiliar running system and decide which change to ship.

#sub[Four investigations for a first course trial]
#set table(inset: (x: 7pt, y: 5pt), stroke: (x: none, top: none, bottom: 0.45pt + rgb("#C5D2D3")))
#table(columns: (1.12fr, 2.45fr), align: (left, left),
  table.header([*Book and case*], [*What the student must establish*]),
  [I · Feed the GPU], [Find the gap between batches in an image workload. Change a loader or transfer step and retime the entire run.],
  [I · Attention memory], [Compare explicit and fused attention on the same inputs. Identify which backend ran and when a kernel gain matters to a transformer block.],
  [II · A late worker], [Use per-worker timelines and a bare collective to distinguish a late input batch from a slow interconnect. Check that the training update survives the repair.],
  [II · A delivery deadline], [Replay the same arrivals through an inference service. Choose a batching window by counting correct responses that reached the caller on time.],
)

#sub[What students turn in]
A prediction, the original and changed code, the raw run record, an annotated trace, and a recommendation on a second workload. An unchanged system can earn full credit if the measurements justify keeping it. A coding assistant may suggest the patch. The student must identify where its effect appears and what evidence would reverse the decision.

#sub[What NVIDIA would make possible]
A class needs access to comparable GPUs at the same time, with permission to collect timelines. An engineer who knows Nsight and NCCL can help instructors interpret a surprising result and publish a reference trace other universities can teach. The result would give NVIDIA’s university partners a short assignment they can adopt alongside a textbook chapter.

#pagebreak()
#title[What the partnership would deliver]
#boxnote[*Decision requested.* Sponsor a one-term pilot in the first two volumes. We seek funding for a teaching fellow, reserved GPU access for custom notebooks, and technical review from an NVIDIA performance engineer. We would welcome an introduction to the Deep Learning Institute’s university curriculum team.]

#sub[Classroom compute]
Students open a Jupyter notebook on a laptop, run correctness checks, and inspect traces there. A scheduled GPU session supplies CUDA measurements. Pairs rotate through single-GPU slots and one shared dual-GPU node. Public readers can bring their own GPU or try a hosted notebook. Course staff retain a downloadable reference run for students whose hardware cannot execute a case.

For planning, assume #learners students working in pairs, one GPU-hour per pair for each of three single-GPU investigations, and one hour per pair on two GPUs for the collective investigation. This gives #single single-GPU hours and #dual GPU-hours on the dual-GPU node. Allowing #staff hours for staff qualification and #retry for repeats gives a provisional *#total GPU-hours*. A dry run would establish actual time, peak seats, profiler access, and hosting costs before reservation.

#sub[Work and handoff]
*Before class,* the MLSysBook team would author and test the assignments, pin the environment, and build the evidence checks. An NVIDIA reviewer would help qualify kernel dispatch, profiler permissions, and the dual-GPU topology. The design includes a path that needs no student cloud account.

*During class,* the teaching fellow would run the pilot and record setup failures, time on hardware, and student diagnoses. An unfamiliar trace before and after instruction would test whether students can locate the limiting stage, rule out an alternative, and preserve correctness. Both missed diagnoses and ineffective optimizations belong in the report.

*After class,* we would deliver the notebooks, instructor keys, reusable traces with redistribution permissions, and a report on learning and resource use. Results would guide expansion to agent workloads and the existing physical AI studio. Publication would use terms agreed for the original lab materials.

#v(3pt)
#text(size: 9pt, fill: muted)[The proposed teaching collaboration builds on #cite("https://mlsysbook.ai/")[MLSysBook], NVIDIA’s faculty #cite("https://developer.nvidia.com/teaching-kits")[Teaching Kits] and its #cite("https://www.nvidia.com/en-us/training/open-source/")[Open Source Courses].]
