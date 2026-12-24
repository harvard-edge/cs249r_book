# Facilitator guide

## Purpose and limits

Find where learners lose track of object identity, dependencies, storage,
representation, or timing boundaries. The pilot evaluates the complete
Diagram/Step through explanation in its chapter. Explore sometimes adds values,
narration, or a worked case; the two views are not matched experimental
stimuli. Results cannot isolate motion’s causal effect or establish a general
learning gain. A small convenience sample can identify problems worth fixing.

Recruit learners who resemble the chapter’s intended readers, including people
new to the mechanism. Ask whether they have seen these particular animations.
Participation is optional; explain that the interface is being evaluated and
that uncertain answers are useful. Use anonymous codes and omit identifying
details from notes. Record experience, device, browser, and prior exposure.
Do not record audio or video without the participant’s permission.

## Assignment

Assign schedules before seeing performance. Pair A with E, B with F, C with G,
and D with H when possible. Each pair has the same topic order and opposite
first views. A through D begin with Diagram; E through H begin with Explore.
Topic order rotates through the task list. An incomplete pilot need not fill
every schedule; report which schedules actually ran and do not imply balance
that was not achieved.

Keep the same device and chapter version throughout a session. Use the kit’s
links rather than a different deployed website. Confirm that Diagram and
Explore open in the expected state. Record accidental early switches, outside
help, technical failures, and unfinished tasks; do not silently exclude them.
Participants can stop at any point and download partial responses.

## Session script

1. Explain: “We are testing the explanation, not you. Say what you expect and
   point out anything that is hard to follow. It is fine not to know.”
2. Start the assigned schedule. Let the learner read the short context and
   answer the prediction before opening the figure. Clarify vocabulary if
   necessary, but record that help and do not teach the answer.
3. Have the learner open the first assigned view and read the nearby
   introductory paragraph. Keep access to prose consistent across views.
   Observe where attention goes. Do not point to the relevant box or timer.
4. Return to the study tab and answer the transfer question before opening the
   second view. Preserve that first-view response; do not correct it yet.
5. Inspect the second view, then ask for the causal explanation and specific
   clarity/confusion notes. Ask the learner to find Next, pause during motion,
   expand the animation, and return with Escape. Record help and failed attempts.
6. Use a neutral follow-up when needed: “What led you to that answer?” or
   “Which part of the diagram are you referring to?” Avoid leading prompts.
7. Download the responses. Keep observer notes separate from learner answers.
   Only after the task is complete should the facilitator explain a misconception.

The new chapter tab can obscure the study page, especially on phones. Observe
that friction separately from animation comprehension. Opening a link is not
proof that the learner inspected it; clicks and wall-clock timestamps are not
attention or task-duration measurements.

## Answer guide

Score the initial prediction, first-view transfer, and final explanation
separately. Use **incorrect or unsupported**, **partly explained**, or
**causally explained**. Quote the evidence for each judgment. These questions
have different difficulty; do not add their scores into a learning-gain total.
The final explanation follows exposure to both views and is not an independent
test of the second view.

| Mechanism | Evidence of a causal explanation | Misconception to record |
|---|---|---|
| Convolution | The window selects different input values; the same filter weights form a new dot product for a distinct output cell. Overlap reuses input positions, not a previously computed output value. | The filter changes at each position, or an output is copied instead of computed. |
| KV cache | Earlier token records remain for an active request. A completed request’s private cache can be released after its last readers finish; surviving histories remain. Freed capacity may permit growth or admission, but does not guarantee that every target fits. | All requests share one history; appending replaces earlier records; rejection commits an over-budget allocation; finishing one request erases survivors. |
| Quantization | INT8 operands feed an INT32 partial sum. The complete reduction precedes conversion to the output scale/range and the declared activation. Stored integers depend on their scales. | An INT8 multiply requires an INT8 accumulator; the first partial sum is already the final output; a stored integer alone is the real value. |
| Asynchronous timing | Host return only establishes the illustrated call boundary. The synchronized host interval includes waiting through completion; device events delimit elapsed time between positions on the stream. The drawing does not measure milliseconds. | Host return proves device completion; the event interval covers arbitrary work outside its event boundaries; drawing width is a measured latency. |

Do not demand arithmetic that the question does not ask for. Distinguish an
incorrect mechanism from an unfamiliar term or an inability to find a control.
If a diagram appears inconsistent with the answer guide, flag it for technical
review rather than persuading the learner to accept the guide.

## Observation sheet

For each task, record the following in local notes alongside its anonymous
session code and figure key:

- Prior familiarity and whether the assigned view order was followed.
- Exact misconception or uncertain claim, with the learner’s words.
- Object or transition where the learner lost track of state.
- Whether explanation, arithmetic, or controls displaced attention from motion.
- Control discovery, pause success, speed adjustment, and expanded-view return.
- Assistance given, technical interruption, and whether the task was completed.
- One proposed revision tied to the observed problem, not to aesthetic preference.

## Decide what to change

Fix a technical contradiction or a blocked essential control immediately.
When confusion recurs across learners, inspect that transition in the original
chapter before changing it. Prefer a clearer object label, retained reference
state, smaller causal step, or better pause point over more narration. Keep a
static figure when motion contributes no identifiable understanding.

Report actual participant and task counts, prior exposure, schedule coverage,
misconceptions, assistance, and incomplete sessions. Calculate any totals in
code from the records. Preserve contrary feedback and report a helpful change
as a pilot observation rather than a proven learning improvement. Do not fill
missing sessions with agent personas or generated answers.
