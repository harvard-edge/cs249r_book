# Grading a GPU performance decision

Students may use a coding assistant to write the patch, configure the profiler, or suggest a diagnosis. Pairs submit one reproducible comparison. Each student then defends a decision on an unfamiliar workload. A well-supported decision to keep the baseline earns full credit.

## Pair investigation

Before opening the profiles, submit a dated prediction. Name the limiting stage, the change you propose, the direction you expect the whole workload to move, and an observation that would change your mind. Keep this prediction when revising your explanation.

Submit the baseline and candidate code or diff, the commands, and the run manifest. Identify the device, software versions, inputs and measurement boundaries. Point to an event in each raw trace by file, rank or stream, event name and time range. Report the quality check and the repeated, paired timings collected with profiling off. Give units and variation. Distinguish your own runs, instructor captures, and modeled quantities. If the result surprises you, give a competing explanation and use a control to decide between them. If the available evidence cannot decide, identify the missing measurement.

| Investigation | What makes the comparison informative? |
| --- | --- |
| Input starvation | Match samples, order, model and outputs. Locate the previous batch’s last kernel, the next batch’s readiness and the next kernel launch. Check whole-run throughput. A run with inputs already on the device tests whether the input path caused the gap. |
| FlashAttention | Match Q, K, V, shape, dtype and masking. Show which operator ran, its output error and its effect on the enclosing encoder block. The backend requested in code alone cannot establish dispatch. |
| Quantization | Compare floating-point and calibrated INT8 ResNet8 on the same held-out CIFAR-10 images. Calibrate on separate training images. Apply the brief’s quality limits to the official evaluation subset and its predeclared low-contrast slice. Check which operators ran and include conversion or fallback costs in inference timing. |
| Late-worker collectives | Align rank traces for the same training step. Compare gradient-ready events, collective entry and completion against a bare collective at the same payload and placement. Check the optimizer update and whole-step time. |

Two examples for graders, both hypothetical. A student finds a faster attention operator, but the uncertainty interval for the paired block-time difference spans zero. Full credit is available for keeping the baseline, explaining the uncertainty and identifying what further timings could resolve. A student sees a long AllReduce on one rank and blames the network. Ask when its peer produced the gradient. A late producer can lengthen the first rank’s wait even when the bare collective time is unchanged.

## Individual transfer and scoring

Give each student a fresh case with one changed condition, such as a different sequence length or a delay on another rank. Release the case description first and collect the prediction. Then release the profiles and timing records. Ask the student to choose a change or keep the baseline, locate the decisive evidence, and explain what would reverse the decision. An instructor asks one follow-up about an event the student cited. Accept a spoken, written, or accessible equivalent response from the student.

Use the same criteria for feedback on the pair investigation and to grade each individual transfer independently. Mark each row **demonstrated**, **partial**, or **missing**. Partial means the student completes only part of the described action. Missing means the action is absent or the cited evidence contradicts the claim.

| Criterion | Demonstrated |
| --- | --- |
| Prediction | Commits to a mechanism, an expected whole-workload effect and a falsifying observation before the reveal. An incorrect prediction can earn full credit. |
| Comparison | Identifies the change and matched conditions, checks correctness against the brief, and flags any failed quality check in the decision. |
| Trace evidence | Locates the relevant events in both runs, explains their dependency, and checks the proposed effect against the unprofiled timings. |
| Judgment | Reconciles the prediction with the observations, addresses a competing explanation, and specifies a condition under which the recommendation would change. |

## Access and pilot decision

For the trace-only route, staff supply the same baseline and candidate code, manifests, raw timelines, unprofiled samples and quality checks as the GPU route, including the control and unseen case. Students analyze those files on a laptop, label their source, and submit the same decisions for the same credit. The Apple Metal archive supports practice with attention and encoder traces. A CUDA dispatch question needs a qualified CUDA capture. The collectives worksheet supplies operation times. A late-worker diagnosis needs paired rank timelines. Qualify those case packets before assigning them. [Apple Metal evidence archive](attention/example-metal-traces.zip) · [Collectives worksheet](collectives/collective_case.ipynb)

**Proposed pilot thresholds, to fix before teaching.** Give equivalent unfamiliar cases before and after the unit and counterbalance their order. Score both with the rubric above. Propose expansion if at least 75% of assigned learners demonstrate all four criteria on the individual exit case and a teaching fellow can complete every trace-only task on a laptop without a GPU account. Report counts by criterion and route, alongside missing submissions, assistance and setup failures. Count missing exit submissions in the assigned denominator. Show paired changes for learners who completed both cases and report unchanged or lower scores. If either threshold is missed, revise the case or access path and repeat the pilot before expanding.
