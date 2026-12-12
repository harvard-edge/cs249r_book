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
An ML systems student can ask a coding assistant to replace an attention routine. Did the expected kernel run? Did it preserve the answer and improve the time a user waits? Students in our proposed labs would learn to defend that decision on a workload they have never seen.

#sub[Who would use them, and why now?]
For instructors teaching undergraduate or early graduate ML systems, the book already supplies chapter readings, browser-based predictions, and executable workloads through TinyTorch and MLPerf EDU. The proposed labs bridge prediction and deployment. Students start with a running system, change one thing, and decide from the evidence whether to ship it. A learner who knows Python and tensor operations can start with a laptop. Faculty can adopt a single case alongside its chapter.

#sub[Four decisions for the first course]
#set table(inset: (x: 7pt, y: 5pt), stroke: (x: none, top: none, bottom: 0.45pt + rgb("#C5D2D3")))
#table(columns: (1.02fr, 2.5fr), align: (left, left),
  table.header([*Book and case*], [*Decision and evidence*]),
  [I · Feed the GPU], [Should we change the input pipeline? Compare a tagged loader with a resident-input control. Check for a shorter idle gap and more correct examples processed per second.],
  [I · FlashAttention], [Should we change attention backends? Identify the executed operator, check the output, and time both the kernel path and its enclosing encoder block at two workload shapes.],
  [I · Quantization], [Should we deploy INT8? Compare against a floating-point classifier using held-out labels. Require evidence of low-precision execution, acceptable quality, and lower latency at the caller.],
  [II · A late worker], [Should we tune communication or fix an upstream delay? Compare rank timelines with a bare AllReduce at the same payload, then verify the repaired training update.],
)

#sub[Where the investment starts]
The attention notebook already has paired timings and an archived Apple Metal trace. A laptop worksheet uses a published eight-H100 NCCL sweep. These provide a place to start. The pilot would add a qualified CUDA path, the remaining assignments, and a matched trace set that students can analyze without booking a GPU.

#sub[What a student hands in]
Pairs may submit AI-assisted patches. Each learner must also diagnose a fresh trace independently, name a competing explanation, and choose a test that could reverse the recommendation. A sound decision to retain the baseline earns full credit. The instructor scores the prediction, controlled comparison, trace interpretation, and judgment.

#pagebreak()
#title[One term, from prototype to classroom]
#sub[What each partner would provide]
#boxnote[*We ask NVIDIA* to fund a teaching fellow for one term, reserve #total GPU-hours for custom student code, and nominate technical and university curriculum reviewers. The proposed fellow appointment is eight hours a week for twelve weeks at the host institution’s approved rate.]

*MLSysBook* would supply a faculty lead, chapter material, and baseline workloads. The fellow would own the notebooks, reference runs, student support, and grading keys. We request a two-hour NVIDIA technical review before class and a one-hour curriculum review after the trial. The handoff gives university instructors assignments they can teach on their own equipment or with a trace archive.

#sub[The compute request]
For planning, #learners students work in #pairs pairs. Each pair gets one hour on one GPU for each of three cases (#single GPU-hours) and one hour on a two-GPU node for collectives (#dual GPU-hours). Staff qualification (#staff GPU-hours) and repeats (#retry GPU-hours) bring the request to *#total GPU-hours*. These are allocation assumptions. The dry run would establish device eligibility, reservation concurrency, and actual consumption before the class books its slots.

CPU or Metal covers local correctness checks. A shared archive supports trace interpretation on any laptop. We would reserve CUDA hardware for backend and timing claims, and a documented pair of GPUs on the same node for NCCL. Students can complete the course with a laptop and the scheduled laboratory sessions.

#sub[Milestones and release decision]
*Prepare.* The fellow and technical reviewer pin the runtime, qualify shapes and profiler permissions, and collect a reference run and a deliberately ambiguous case. A second instructor must reopen the evidence and reproduce each graded result or select the documented replay path.

*Teach.* Students record predictions, compare controlled alternatives, then defend an individual decision on an unseen workload. Staff record baseline and exit performance, missing submissions, setup failures, and GPU use. The report distinguishes live runs from supplied traces.

*Hand off.* Deliver four assignments, reference bundles with redistribution clearance, grading keys, and a cohort report including null results and access failures. Recommend expansion if at least 75 percent of assigned students demonstrate all four criteria on the unseen case and the TA can complete the offline route. Later investigations would follow prefix reuse through a complete agent task, and observation age through a physical AI control cycle.

#v(3pt)
#text(size: 9pt, fill: muted)[NVIDIA’s #cite("https://developer.nvidia.com/teaching-kits")[DLI Teaching Kits] already pair university courses with hands-on labs. Its #cite("https://www.nvidia.com/en-us/training/open-source/")[Open Source Courses] provide a precedent for reusable materials. Custom compute, sponsorship, and distribution terms would be agreed for this project.]
