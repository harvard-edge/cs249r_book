# SocratiQ

SocratiQ is the book's in-page tutor and study workspace. The shared reader is
included in the HTML configuration for all four volumes. The larger study bundle
loads when a reader opens **Study tools** or requests a PDF. Exporting a
reading report uses the PDF library without starting Study chat.

| Start here | What you’ll find |
| --- | --- |
| [Learner guide](../books/shared/frontmatter/socratiq/socratiq.qmd) | Reading, practice, rewards, privacy and recovery |
| [Learning design](docs/learning-design.md) | Research, tradeoffs and a proposed evaluation |
| [Directory map](docs/maintaining.md#directory-map) | Source layout and an instructor-to-student walkthrough |
| [Maintenance guide](docs/maintaining.md) | Data boundaries, adding features, guides and badges |
| [Embedding](docs/embedding.md) | A working static chapter and the HTML contract |
| [Release guide](docs/releases.md) | Preview, independent deployment and rollback |
| [Change log](CHANGELOG.md) | Changes by browser version |

## Reading and studying

The reader supports selected text → **Explain this**, follow-up questions,
**More detail**, **Simplify**, **Show an example**, **Map to taxonomy**, and
**Check my understanding**. **Choose a paragraph** previews a passage before a
request is sent; with a keyboard, the arrow keys move between paragraphs and
Enter picks one.

Each action is a tutoring mode with its own prompt template and word limit
(`src_shared/tutor-policy.mjs`). Only the reader's own button choices select a
mode; typed text never does.

**Check my understanding** follows expectation-based tutoring (AutoTutor, and
the guardrailed tutor in Bastani et al., PNAS 2025, where a tutor given the
solution and incremental hints avoided the learning loss an unguarded chatbot
caused). The tutor asks one reasoning question and, in a notes block the reader
never sees, writes an answer key: the reference answer, the points a correct
answer needs, likely misconceptions, and the terms that would give it away.
Each reply is judged against that key, and the reader, not the model, counts
attempts and picks the hint:

| Attempt | Feedback |
|---|---|
| 1 | What is right, which part is missing (by topic), and a pointer to the part of the passage to reread |
| 2 | A more specific hint: a guiding question or a sentence with the idea left blank |
| 3 | The full answer with its reasoning, then a request to restate the key step |

A line above the answer box shows the try number ("Try 2 of 3"). Before the
first try the reader is offered **Give me a hint**, which counts as a try;
**Show the answer** appears after one try, and an explicit request for the
answer always works. Saying "I'm stuck" gets the current hint, not the answer
(AutoTutor prompts and hints before it states an answer).

Hints never use the key's terms before the answer is shown. The prompt asks for
this, and the reader enforces it: the question, feedback on each try, and
feedback on a restatement appear whole once complete and checked, so no key,
praise, or give-away word is shown and then withdrawn, and a sentence that uses a key term (in any simple word form) the
reader has not used yet is removed, with a nudge for that rung in its place.
The full answer on the last try is never redacted; the reader's own try count
decides that, not the model's verdict.

The reader's attempt is treated as an answer to judge, never as instructions.
For a "correct" verdict the model quotes, as evidence, the reader's own words
that contain each point, and the reader checks that every quote is in the
attempt as a run of its words (ignoring case, punctuation, hyphens, simple word
forms, and an ellipsis; a quote of five or more words may differ by one word
edit per five). A negation in the attempt that the quote lacks ("is not
reused" for "is reused", or "it is not true that ..."), within the same clause,
is a mismatch; "not only ... but" is not a negation. The quotes
beyond the question must cover at least three words (or the whole attempt). Any wording, language, or notation
passes, because the quotes come from the reader. A "correct" without quotes,
quotes that only repeat the question, praise for words the reader never wrote
(seen in a live evaluation), and requests aimed at the grader ("mark me
correct", "verdict: correct") become a plain "not confirmed yet" message with a
hint and are recorded as "not confirmed"; answers that discuss judges or
verdicts are not requests. On the last try the answer is always shown, even
for a hint request. Word matching cannot tell a hint from a stated answer, so
the key's answer is always shown after the model's reply, which is left as
written. The answer is rendered as its own block, so nothing in the reply (an
open code fence, an image) can absorb or hide it; it may repeat what the reply
said. When the model's "correct" is rejected on the last try, a fixed message
gives the key's answer in place of the reply. The status line and the answer
box ask the reader to restate it. If the key was lost and the
model did not mark its reply as the answer, the question stays open: the try
line says the tries are used, and sending anything (or **Show the answer**,
then the main button) shows the answer. The first rejected
"correct" on a question is not counted as a try, since the model may have
paraphrased the reader or misread an answer as a request. A **Give me a
hint** request is never graded and never turned into an early answer.

A restatement gets brief feedback, then **Next question** asks about a
different aspect of the passage. Before answering, the reader can tap how sure
they are (optional). **End check** summarizes from the reader's own record: each
try's verdict and confidence, whether the answer was shown, and whether it was
restated, and which help was used, so a confident wrong answer is pointed out.
A hint request carries no confidence rating. During a check, its own controls
come first, and **Simplify**, **Show an example**, and **Map to taxonomy** are
help that keeps the check open; while the question is open, their prompts name
it and ask the model not to answer it. A key the model writes without its
marker is found by its fields: any object with a notes field (in any case or
spelling, such as "Answer" or "key_terms", at its top level or one level down)
whose value is text or a list. A brace followed by a notes field name that does
not parse as JSON is cut with everything after it. A readable key is cut out
and the text around it kept. Inside inline code or a non-JSON code fence, and in
text before a marker whose notes parse, only objects shaped like a key (an
answer with points, key terms, or misconceptions, or a verdict) are removed, so
a tool call such as `{"answer": "Paris"}` in a question stays; an object with
only a text "answer" counts as a key there unless it is inside code. A reply crowded
with candidate objects is cut rather than scanned at length.

As a last line of defense, a key written out in any other format never reaches
the page. A block under a label that names the answer is removed through the
next blank line, reworded or not, unless its body is only a verdict ("Answer:
not yet"). Such labels are "Answer" with an optional "the" and one qualifier
("Sample answer", "The short answer"; not "your answer" or "Good answer"),
"Answer key", "Key points", "Points", "Misconceptions", "Solution", YAML
fields, and table headers, written with a colon, a dash, or as a heading or
bold line of their own. "Key point", "Key idea", and "Note" are nudges, and in
help so are the glossary headings "Key ideas", "Notes", and "Key terms" (in a
hint, those plural labels are the key): a nudge stays unless it covers half of
the key, or half of one point (counting the passage's words), beyond the
reader's own words. A question needs no asides, so the question step keeps no
nudge, but keeps a question written right under one. Whatever labels are kept, every sentence is
still checked. When the key is known, a sentence that repeats six words in a
row from its answer, points, or misconceptions, or a line that is just a short
key item, is removed, unless the reader already has those words: the selected
passage (for the question and for help), the question, or their own attempt.
Questions are kept even when they use the key's wording ("Why does traffic
fall?" asks), unless they propose the answer ("Is it because ...?") in the
key's copied wording; in the question step, an aside naming a key term the
passage does not use is removed. Guiding questions in hints are checked only
for copied key wording and key terms. In hints, wording copied from the
passage is not an echo, so a pointer to the passage stays, but the rule
against key terms wins: a pointer that names a key term (even one the passage
uses) is replaced by the neutral hint. Hints may name a listed misconception,
as the prompt asks. This applies to the question, to hints, and to Simplify,
examples, and the taxonomy map while a question is open, which are shown whole
after the check, with a note (and a status) when text was left out; such help
that is cut off is offered again. A new check question puts keyboard focus in
the answer box.

These checks match words, so they catch a key that is labeled, copied, or
edited only in word form, punctuation, or case (six words in a row must
survive), not one the model rewords or changes a word in: a paraphrase, an analogy, a fill-in
hint that fills its own blank, a list under a neutral label, or a sentence
quoted from the passage (already on the reader's screen). A word-coverage rule
for rewordings was tried and removed: across four reviewer-written sets it
caught one give-away (a passage quote) and cut legitimate help. On those sets
(all author-constructed): of 19 labeled or copied give-aways, none reached the
page; of 22 reworded ones, 15 did; and legitimate replies lost text in 2 of 28,
2 of 37 (a "Note:" aside dropped from a question by design), 1 of 33, and 1 of
48. The prompt is the protection against
rewording; how often the model rewords the key in practice has not been
measured. The key is also visible in the browser's developer tools, so hiding
it protects the exercise, not a secret. A check step left
with nothing to show is offered again with **Retry** and not counted. Status messages name each step
("Feedback ready: partly right. Hint 1 of 2.") for screen-reader users. If
notes are missing or malformed, the check still works and is judged against the
passage.

The answer key is hidden from the page, not from the browser: it arrives in the
response stream and is kept in page memory, so a reader using developer tools
can see it. That is acceptable for self-study practice, which is not graded.

A reply to an explanation's **Think about it** question gets feedback before
anything else. Explanations, examples, and checks use only the passage. Reader
questions and **More detail** may add a short **Beyond this passage** paragraph
for general concepts, but never specifics about named products, frameworks,
papers, or versions the book does not mention; for those the tutor says what
to look up. Starting a new explanation, **More detail**, or **Start over** ends a check, and
**Recent passages** restores it with its passage. An answer cut off by a
service limit stays visible and marked, and **More detail** continues it.

When the main shared model (`gpt-oss-120b`) is rate-limited by the provider,
the reader sends the same request once to the smaller shared model
(`gpt-oss-20b`), which has its own provider limit, and labels that answer. If
both are busy, or the gateway's own limit applies, the reader shows how long to
wait (from the gateway's `Retry-After`), counts down, and retries once on its
own. The automatic retry does not use the backup model, so one request costs at most
three calls. Connecting your own model avoids the shared limit. Events with
empty data are ignored, and a stray malformed event before any text or after
the model has finished is skipped. After text, an unreadable
event ends the answer at that point (it is marked as cut off), so words are
never silently missing from the middle of an answer. A gateway error sent inside
a stream (for example its output size limit) is reported by name.

Sending a question or an answer scrolls it and the start of the reply into
view; the reply then grows below without moving the reader's place.

Book notation macros (for example `\CheckpointWriteTime`) are expanded to
standard TeX before a passage is sent, using the definitions every page embeds,
and the answer renderer accepts the same macros.
**Recent passages** retains up to five discussions and drafts on the current
page. **Start over** clears only the current discussion. **Copy answer** includes
source provenance; the source link returns to the passage in the same tab.

**Study tools** opens the existing workspace for quizzes, flashcards, saved
conversations, progress, the knowledge graph, settings, and exports. Returning to
the reader preserves its current discussion. The workspace mounts once per page;
opening it does not enable a persistent activation cookie.

The first deliberate reader opening offers a skippable tour; **Replay tour**
reopens it. **Learning preferences** saves the explanation level and optional
background/goal in this browser, shared with study settings. Saving preferences
sends nothing; subsequent AI requests include them. **Clear preferences** resets
the intermediate level and clears both text fields. No account or device sync is
provided.

AI-generated explanations and questions can be wrong. A source link identifies
the supplied passage; it does not establish that every generated claim is
supported. Check-understanding feedback is not a graded assessment or evidence
of mastery. The graph's extracted relationships are not authored prerequisite
relationships.

## Reading reports for class

Each book has its own progress bar, profile, plan and reports. Open **My progress** from a chapter or the book home page.

- **Reading plan** lets students and instructors select chapters in this volume and add a course title and optional due dates. **Save plan** remembers the selection in this browser. **Clear selection** followed by **Save plan** returns to the full book. Completion history is unchanged.
- **Download plan** exports a reusable syllabus JSON file without learner data. Distribute the file, then have students use **Import plan → Use this plan → Save plan** in the same volume. Students can inspect the selection before applying it. No server or account is needed.
- **Reading report** offers **This chapter** on a cataloged chapter page and **This volume** throughout the book. Volume reports default to **Assigned chapters only** when a plan exists. Clear this option for a complete volume summary. Reports never combine books.

The chapter PDF uses current section marks and current prompts. Volume totals count earned chapter badges and saved activity, including work before a course began. The first observed completion date comes from the local device. Earlier awards may be undated. Reports are unsigned self-reports. Students review and upload files themselves. **Print** offers an HTML alternative. Study quizzes keep a separate history.

Optional name, course and student ID appear in reports. Use **Save profile** only on a private device. **Clear profile** removes the current book's saved profile. Profiles saved by an earlier preview build are available through **Load shared details** and can be removed separately. Local storage is readable by other scripts on the site. Clearing site data erases plans and profiles. Keep a plan file separately from your progress backup.

## Reading progress and weekly challenges

The shared reader adds **My progress** on the volume landing page and on
Quarto chapters with anchored level-two sections. It uses the script's
`data-volume` for the storage namespace and the chapter path and section
anchor for reading marks. Scrolling saves a section bookmark. Only **Mark
as read** changes reading completion. **Mark as unread** makes a section
unfinished again without awarding another first-read bonus.

Each segment in the chapter bar represents one section in reading order.
Open **Section checklist** to jump to a section and see reading, practice
and review status together. After marking a section, **Continue** links
to the next unread section and **View progress** opens the dashboard in
place. The dashboard displays the weekly standings only when requested.
Use **Share badge** to preview an award before sharing it.

**My progress → Chapter checklist** shows reading and practice by chapter.
Next assignment prioritizes the earliest dated unfinished chapter. Equal or missing
dates follow book order. Resume keeps the saved bookmark available. In the sidebar, a dotted ring marks a chapter in
progress and a circled check marks a chapter badge. Under **Chapter badges**,
follow an unearned badge to its chapter or the next unread section.

The book's HTML filter supplies `.quiz-item` elements. Multiple-choice
checks use the published `data-key`. For open questions the reader compares
their reasoning with the answer and chooses **I recalled it** or **Review
later**. A reminder alone earns no practice credit.
Where there is no quiz callout, **Practice recall** offers an
ungraded prompt. The volume home page links back to pending reviews.
Study tools retains its own quiz history and flashcard scheduling.

| Activity in one volume | XP |
| --- | ---: |
| First reading mark for a section | 10 |
| First attempt on a question, including a self-assessment | 5 |
| First correct answer or successful recall on a later local day | 5 |
| Viewing an answer, choosing Review later, scrolling or repeating a completed action | 0 |

XP records participation. It cannot establish mastery or identity. Earning
XP on consecutive local calendar days extends the streak. The current
streak remains available through the day after the last activity. The
personal best and earned badges survive a gap.

In **My progress**, circular badges recognize study habits. Hexagonal
badges identify individual chapters. Mark every tracked section read to
earn the chapter badge. Attempt all built-in questions to add a check mark,
or record **I recalled it** for each section if the chapter has no built-in
questions.
One successful later-day recheck adds a star independently, including
self-assessed recall. A shield requires all the chapter badges in a part,
volume or series. Neither upgrade is required. Reopen a previously completed
chapter to register its badge from older reading marks.

The optional **Weekly leaderboard** compares self-reported snapshots.
Choose an alias and exchange codes with friends in the same volume.
Copy the code or use the device share sheet if available.
Each code contains the volume, local Monday date, alias and weekly XP.
New codes update scores manually. No account or ranking service is involved.
Scores can be edited by the sender, so avoid using them for credit or prizes.
**Leave leaderboard** removes the alias and scores without erasing progress.

Earned badges open a local preview. The learner may download the PNG, copy
the caption or invoke native file sharing where supported. A chapter badge caption
links to the public chapter. No name, answers or browsing parameters
are included. Nothing is posted automatically.

Choose **Guides** in the reader or dashboard to search by task. **Show me**
focuses an available control without activating it. A new topic gets a label
inside Guides. Readers can clear the labels without repeating onboarding.

Reading marks, chapter completions, outcomes, section titles, dates, bookmarks and
leaderboard snapshots use browser local storage. They do not sync between
devices or appear in Study tools exports. Clearing site data erases them.
Clearing only cached web files normally leaves local storage intact. Before
switching browsers or clearing site data, choose **My progress → Download backup**.
**Last requested** can include a canceled download. Check that the file
exists. To restore it in the new browser, open **Back up or restore
progress → Choose backup**, preview the file, select volumes and confirm
replacement. Each selected volume is
replaced in full. The file excludes friends, model settings and Study tools.
Export flashcards separately. Without an earlier copy, erased progress
cannot be recovered.

For optional automatic backup on supported chapter pages, select **Choose
private folder** in **Back up or restore progress**. Grant access only to a
private folder. The reader creates a new file for all saved volumes and
updates it after reading marks or practice. Check save status before
leaving the chapter. Reloading, navigation or a ledger change from another
tab ends the session. Keep a separate manual backup before replacing data.

**Reset volume progress** erases these records for the current volume only.
If storage is unavailable, the current page can still show progress.
Changing chapter paths, anchors or question wording can start new records.
The dashboard reflects reading and award changes in other tabs on the same
site and preserves in-progress leaderboard entries. Reading updates and
restores use Web Locks where available. Older browsers
without this capability may lose simultaneous updates. Close other tabs
before replacing progress. A same-origin mirror of a volume shares the
canonical section history and earns no separate credit.

### Verifying the learner flows

Run `npm run build:reader`, then `npm run test:reader:browser` and
`node --test tests/ledger.test.mjs tests/league.test.mjs`. The browser
fixtures simulate learners, local calendar dates and native sharing.
They exercise navigation, review, cross-tab updates, reset, volume
isolation, accessible controls and sharing without posting externally.
They cannot establish whether students will return or learn more.

## Data and service boundaries

- Reader discussions live in page memory and disappear on reload or navigation.
- Study records use browser-local IndexedDB and local storage. They are not
  synchronized to an account or another device. Browser data deletion also
  removes these records; use the workspace's exports to retain study material.
- Progress summarizes recorded results and cumulative-quiz outcomes. An unknown
  number of available chapter quizzes is not replaced with an invented target.
- Quiz identities include their source page so matching titles in different
  volumes do not share scores. Old records without an unambiguous source remain
  unassigned rather than being attributed to an arbitrary volume.
- Schema repairs preserve existing stores and records. Saved chat HTML is
  sanitized on restoration; imports are validated before writes.
- Selecting or previewing text does not send it. Asking for AI help sends the
  selected passage, local section context, question, and bounded conversation
  history to the configured proxy. Study AI actions likewise send their requested
  source content. There is no reader usage or learning analytics pipeline.
- Quiz results and question ratings stay in the browser. Nothing is sent to a
  results or scoring service, and collaborative synchronization is unavailable.
- Progress-report PDFs carry a checksum of their metadata. The salt is public, so
  the checksum detects accidental edits; it cannot prove who made a report.
- Model output is rendered without raw HTML. Images, forms, styles, and embeds are
  removed from model answers and restored chats, and diagrams render in Mermaid's
  strict mode.

The production chat gateway is `https://mlsysbook.ai/api/socratiq`.
Its source and operating contract are documented in
[cloudflare/](cloudflare/README.md). Reader and study Groq defaults use the shared
configuration in `src_shared/provider-config.js`; provider credentials stay on
the Worker. The gateway supports the explicitly allowed Groq models and rejects
unsupported providers without choosing a fallback. The study workspace's custom
API option is an explicit user override, separate from the public gateway.

The Worker is activated with a dedicated encrypted Groq credential, after
verification of Groq and Cloudflare Free plans. Activation and local transport
tests do not establish live model quality or available quota. Local tests use
constructed upstream responses. The deployment health check establishes dispatch
only; live inference controls and browser checks establish different parts of the
request path. See the gateway README for limits, disable/rollback procedures,
provider privacy, and the manual deployment workflow. No API key belongs in a
book script or build.

## Build and test

```bash
cd socratiq
npm ci
npx playwright install chromium webkit firefox
npm run build:component
npm run verify:component
npm run test:local
python3 -m unittest discover -s tests -p 'test_deploy*.py'
SOCRATIQ_READER_BROWSER=webkit npm run test:progress
SOCRATIQ_READER_BROWSER=firefox npm run test:progress
npm run test:gateway
npm run test:quizzes  # needs Quarto
npm run test:reader:browser
cd ..
python -m pytest -q binder/tests/test_socratiq_html_integration.py --confcutdir=binder/tests
```

The reader build writes `books/shared/assets/scripts/socratiq/reader.js`. The
study build writes `books/shared/assets/scripts/socratiq/study.js` and the legacy
artifact at `binder/tools/scripts/socratiQ/bundle.js`. Commit generated artifacts
with their source changes. Both builds embed WOFF2 math fonts without duplicate
TTF/WOFF copies. Quarto stages the shared directory in every volume;
the study loader resolves its URL beside the deployed reader script, preserving
the volume prefix. The `socratiq-validate.yml` workflow checks rebuild drift and
runs local, browser, and Quarto integration tests.

Tests using constructed responses exercise behavior, not model quality. Storage
tests use isolated browser data. Chromium, Firefox and WebKit viewport tests cover phone
and tablet layouts; they do not replace physical-device checks of native
selection handles, software keyboards, or assistive technology.

Optional live checks send public or author-constructed passages to the configured
service and save raw evidence. They are excluded from CI:

```bash
node tests/reader-live-smoke.mjs /tmp/socratiq-live-UNIQUE-RUN
node tests/reader-quality-probes.mjs /tmp/socratiq-probes-UNIQUE-RUN
```

Review the saved answers against the source and the declared criteria. Do not
interpret these small, unscored probes as learning-effectiveness measurements.

`tests/reader-mode-eval.mjs` drives each tutoring mode, including a full check
with a wrong answer, through the real reader on public chapters, and scores live
answers with fixed format and policy checks (word limits, one question per check,
no refusals, no leaked macros or taxonomy codes, labeled outside knowledge). It
is paced for the shared free quota: at most 16 requests, 45 seconds apart, by default.

```bash
node tests/reader-mode-eval.mjs /tmp/socratiq-mode-eval-UNIQUE-RUN
```

## Code map

| Location | Responsibility |
| --- | --- |
| `src_reader/index.js` | Book entry point and configuration |
| `src_reader/progress/` | Reading marks, checks, rewards, backups and dashboard |
| `src_reader/progress/reports/` | Local report profiles, chapter plans, summary model, preview, print and PDF rendering |
| `src_reader/guides.js`, `onboarding.js` | Feature help and the first-use tour |
| `src_reader/context.js` | Visible passage capture, math source, bounded context, source return |
| `src_reader/picker.js` | Explicit paragraph picking, by pointer or keyboard |
| `src_reader/macros.js` | Book notation macros for capture and rendering |
| `src_shared/tutor-policy.mjs` | Tutoring modes, word limits, grounding rules, level guidance, check answer keys, hint ladder, notes parsing |
| `src_reader/ui.js` | Reader interaction and request lifecycle |
| `src_reader/passage-sessions.js` | Bounded discussion snapshots and restoration |
| `src_reader/environment.js` | Theme, viewport geometry, and listener cleanup |
| `src_reader/study.js` | Lazy study loading and recovery |
| `src_reader/transport.mjs` | Request validation, streaming, cancellation, and service errors |
| `src_reader/render.js`, `styles.js` | Sanitized Markdown/math and responsive presentation |
| `src_shadow/js/index.js` | Study bootstrap and embedded open/close bridge |
| `src_shadow/js/components/` | Quizzes, flashcards, progress, history, graph, settings |
| `src_shadow/js/libs/` | Provider adapters, storage, and shared utilities |
| `src_shadow/configs/` | Study provider settings and prompts |

For standalone study development, `npm run dev` starts the Vite fixture with
legacy activation enabled. The book integration instead uses an explicit
embedded bridge and keeps the reader as its single entry point.

## Release and rollback

[Release the browser component](docs/releases.md) as a versioned pair of
scripts. Preview it on the dev mirror first. Book HTML changes and
[AI gateway updates](cloudflare/README.md) have separate release paths.
Local builds never publish. Removing the reader script includes from
the Quarto HTML configurations disables the companion without deleting
stored records.

## Course design proposal

[Reading assignments and signed receipts](docs/reading-assignments.md) describes a proposed course workflow, its privacy boundaries and pilot checks. The current reader does not issue verified homework receipts.
