# How the tutor works

This guide is for people who change or configure the tutor.

- **Administrator teaching configuration (`src/shared/tutor-config.mjs`):** holds SocratiQ's persona, volume scopes, Socratic and active-learning guardrails, learner calibration levels, Focused Reader mode prompts and word limits, and Study tools task prompts in one plain declarative file.
- **Protocol assembly & answer verification (`src/shared/tutor-policy.mjs`):** combines `tutor-config.mjs` with locked wire formats (`%%socratiq-notes%%`, `%%%`, `{{ref:...}}`, quiz/flashcard JSON schemas, and Mermaid fences), key-leak redaction, and quote-verified check grading.
- **Reader state & display (`src/reader/`):** `check-steps.js` holds the steps of a check, `review-reply.js` decides what a reader sees of a reply, and `ui.js` runs the panel. Study tools (`src/study/js/answers/`) call `buildStudySystemPrompt` from `src/shared/tutor-policy.mjs` so both workspaces follow the same teaching principles.

## Modes

Each button starts one mode with its own prompt and word limit. Text that a
reader types never changes the mode. Every request also carries the shared rules,
the reader's level and the taxonomy groups. If the chapter has a place in the
taxonomy, the request names it.

Explanations and checks use only the passage. An example may invent a setting, but
its numbers must come from the passage. Questions and **More
detail** may add a short **Beyond this passage** paragraph about general
concepts. For a named product, paper or version that the book does not mention,
the tutor says what to look up.

An explanation ends with a **Think about it** question. If the reader answers it,
the next reply starts with feedback.

## Check my understanding

The tutor asks one question about the passage and writes an answer key that the
reader does not see. The key holds the answer, the points it needs, likely
misconceptions and the terms that would give it away. SocratiQ, not the model,
counts the tries and chooses the hint.

The key arrives in the model's **notes**: one line of JSON after the reply, which
the reader never sees. When the model judges an answer, its notes hold the
verdict and the quotes that support it.

| Try | Feedback |
| --- | --- |
| 1 | What is right, which part is missing and where to reread |
| 2 | A more specific hint |
| 3 | If the answer is still not right: the full answer and its reasoning, then a request to restate it |

A reader who asks for the answer in words gets it on any try. "I'm stuck" counts
as a wrong try: the first two get a hint, and the third gets the answer.

This follows two sources: AutoTutor, which prompts and hints before it answers,
and Bastani et al. (PNAS 2025), where a tutor with safeguards avoided much of the
harm an unrestricted chatbot caused. The [learning design](learning-design.md)
discusses the limits of that evidence.

A check has three phases, stored in `check.phase`:

| Phase | What the next message means | Next |
| --- | --- | --- |
| `asking` | An answer to the question | `done` if correct, `restate` once the answer is shown |
| `restate` | The answer in the reader's own words | `done` |
| `done` | A follow-up question | `asking` when the reader chooses **Next question** |

Other rules for the controls:

- **Give me a hint** is offered before the first try and counts as one.
  **Show the answer** appears after one try.
- **Simplify**, **Show an example** and **Map to taxonomy** give help and keep
  the check open. **More detail** is hidden during a check. **End check**,
  **Start over** or a new explanation ends it.
- **Next question** appears once the answer is right or shown, so a reader can
  skip the restatement.
- Before answering, the reader can say how sure they are. **End check** sums up
  the tries, that confidence, the help used and whether the answer was shown.
- A step that fails or leaves nothing to show can be retried and is not counted.

## Judging an answer

The reader's text is treated as an answer, never as an instruction. To mark it
correct, the model must quote the reader's words for each point.
`verifyCorrectVerdict` then checks that:

- every quote appears in the answer, ignoring case, punctuation and simple word
  forms. A quote of five or more words may differ by one word in five;
- the quote does not drop a negation, such as "is not reused";
- after quotes copied from the question are set aside, the rest hold at least
  three words in total, or as many words as a shorter answer has. Identical or
  substring quotes are counted once.

If one of these fails, or the reader's text asks to be marked correct, the answer
is not accepted, even if the model called it correct. The first time this happens
before the last try, the reader is asked to answer again and the try does not
count, since the model may have quoted badly or `META_REQUEST` may have matched
an honest answer. After that it counts. The reader then sees a hint, or a
reminder that this box cannot change how answers are judged. On the last try the
reader sees the full answer from the key.

If the key is missing or damaged, the model judges the answer against the
passage. On the last try there is then no stored answer to show. A correct answer
still finishes the question, and an answer the model gives moves on to the
restatement. Otherwise the question stays open, and **Show the answer** or any
typed message then asks for the answer.

## Keeping the answer off the page

The question and hints appear only after they are complete and checked, so
nothing is shown and then withdrawn. The same holds for help given while a
question with a usable key is open. Without a key there is nothing to compare
with, so that help appears as it arrives. Three functions do the checking:

1. `splitTutorReply` separates the model's notes from its reply. It also finds
   notes without the usual marker by their field names.
2. `redactKeyTermLeaks` removes sentences that give away a key term. If a hint
   then no longer points anywhere, it adds a neutral one.
3. `scrubKeyEchoes` removes blocks labeled as an answer, key points or
   misconceptions, and sentences that repeat six words in a row from the key.
   Words that the reader already has, as listed below, do not count.

How they are used depends on the reply:

- **A hint** goes through all three. It may use key terms from the question or from
  what the reader just wrote. It may name a misconception, and it may quote the
  passage unless the quote contains a key term.
- **Checked help** goes through all three. It may use words from the question or
  the selected passage, key terms included. The reader is told if something was left out.
- **A new question** goes through the first and third only. It may quote the
  passage.
- **The full answer** on the last try is never cut.

These checks match words. They catch a key that is labeled or copied, but not one
the model rephrases. The prompt is the only protection against that, and how
often it fails with real answers has not been measured. We tried four sets of
examples that we wrote ourselves. None of 19 labeled or copied answers reached
the page, but 15 of 22 rephrased ones did. The checks also removed text from
legitimate replies: 2 of 28 in the first set, then 2 of 37, 1 of 33 and 1 of 48.
A rule based on word overlap was tried and removed, because it cut useful help
and caught only one answer.

The key also reaches the browser, where developer tools can show it. This is
acceptable because the practice is not graded.

## Long, busy or broken replies

- An explanation or follow-up that is cut off stays visible and is marked. **More
  detail** continues it.
- A cut-off step of a check, or cut-off help that had to be checked, is discarded
  and offered again.
- After text has started, an unreadable event ends the answer there, so words are
  never missing from the middle.
- Book macros such as `\CheckpointWriteTime` are expanded before a passage is
  sent, and the answer renderer accepts them too.

## Customize the tutor (worked example)

Administrators and instructors customize teaching behavior in `src/shared/tutor-config.mjs` (while parser/verification contracts stay locked in `src/shared/tutor-policy.mjs`).

For example, to adapt SocratiQ for a graduate distributed-systems seminar with tighter 90-word first explanations, 5-question section quizzes, and a seminar-specific persona:

```js
// src/shared/tutor-config.mjs
export const TUTOR_IDENTITY = Object.freeze({
  ...
  persona:
    'You are SocratiQ, a graduate seminar TA for CS 249r. Emphasize tail-latency bounds and hardware bottleneck math. Use American English.',
  // Imported directly by cloudflare/worker.mjs as SCOPE_POLICY; redeploy the Worker if changed.
});

export const READER_MODES = Object.freeze({
  ...
  wordLimits: Object.freeze({
    explain: 90, // default: 120
    ...
  }),
});

export const STUDY_TASKS = Object.freeze({
  ...
  sectionQuiz: Object.freeze({
    questionCount: 5, // default: 3 — instructions(count) updates the prompt automatically
    instructions: count =>
      `Task: section practice quiz. Write ${count} multiple-choice questions grounded solely in the supplied CHAPTER SECTION...`,
  }),
});
```

Inspect the compiled Reader and Study system prompts directly from Node without opening a browser, then rebuild and run the contract tests:

```bash
cd socratiq
node -e "import('./src/shared/tutor-policy.mjs').then(m => {
  console.log('=== READER ===\n' + m.buildTutorSystemPrompt({ mode: 'explain', level: 'advanced', volume: 'vol2' }));
  console.log('\n=== STUDY ===\n' + m.buildStudySystemPrompt({ task: 'sectionQuiz', level: 'advanced', volume: 'vol2' }));
})"
npm run build:component
npm run verify:component
node --test tests/tutor-config.test.mjs tests/tutor-policy.test.mjs tests/doc-contracts.test.mjs
npm run test:reader:browser -- reader-modes reader-learning reader-sessions
```

These tests use constructed replies. To inspect how the live shared model responds, run `tests/reader-mode-eval.mjs` as described in [Testing](testing.md#manual-live-service-probes-not-run-in-ci).
