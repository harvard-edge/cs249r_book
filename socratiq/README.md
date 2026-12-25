# SocratiQ

SocratiQ is the book's in-page tutor and study workspace. It has two parts:

- **The reader** (`reader.js`) loads on every page of the four volumes. It
  explains selected passages, checks understanding and records reading progress.
- **Study tools** (`study.js`) hold quizzes, flashcards, saved chats, the
  knowledge graph and settings. This larger file loads only when someone opens
  **Study tools** or downloads a reading report.

| Guide | What it covers |
| --- | --- |
| [Learner guide](../books/shared/frontmatter/socratiq/socratiq.qmd) | How readers use SocratiQ |
| [Progress and reports](docs/progress.md) | Reading marks, points, badges, plans and reports |
| [Tutor](docs/tutor.md) | Tutoring modes, the answer key and its limits |
| [Study tools](docs/study-tools.md) | Startup, saved chats, quizzes and flashcards |
| [Learning design](docs/learning-design.md) | The research behind the design and a proposed pilot |
| [Maintenance](docs/maintaining.md) | Directory map, data rules and how to add a feature |
| [Testing](docs/testing.md) | Test suites, build prerequisites and browser environment variables |
| [Embedding](docs/embedding.md) | Use SocratiQ in another static book |
| [Releases](docs/releases.md) | Preview, publish and roll back |
| [AI gateway](cloudflare/README.md) | The shared model service |
| [Reading assignments](docs/reading-assignments.md) | A proposal for signed homework receipts, not implemented |
| [Change log](CHANGELOG.md) | Changes by version |

## Architecture at a glance

SocratiQ uses the code itself—backed by automated contract tests (`tests/module-boundaries.test.mjs` and `tests/doc-contracts.test.mjs`)—rather than a separate static design document that can drift out of date. Whenever modules, model names, gateway limits, storage contracts, or teaching prompts change, CI verifies that this `README.md` and `docs/` match the source.

```text
Book HTML page (vol1 .. vol4)
├── reader.js (src/reader/ + src/shared/)      Loaded on every page (Shadow DOM)
│   ├── Focused Reader & Socratic Check        Passage explanations, 2-rung hint ladder, quote-verified checks
│   ├── Local Progress, Plans & Reports        Section marks, self-checks, streaks, badges, backups
│   └── On-demand Study Loader                 Loads version-matched study.js only when opened or exporting PDF
│
├── study.js (src/study/ + src/shared/)        Lazy-loaded workspace (Shadow DOM + IndexedDB socratiqDB)
│   └── Multi-turn Chat, Quizzes, Flashcards, Knowledge Graph, Progress Reports
│
└── AI Transport Boundary
    ├── Default: Cloudflare Worker Gateway     https://mlsysbook.ai/api/socratiq -> Groq (key stays on server)
    └── Optional BYOK (Personal AI)            Direct browser HTTPS -> Gemini / Claude / OpenAI / OpenRouter / Groq,
                                               or keyless loopback -> local Ollama (never routed through gateway)
```

`src/reader/` and `src/study/` never import each other; everything they share—teaching prompts, BYOK key safety, learner preferences, volume detection, calendar math, and taxonomy data—lives in `src/shared/`.

## Customize how SocratiQ teaches (Administrator guide)

Administrators and instructors have **one transparent file** to inspect or customize SocratiQ's system prompt, Socratic teaching style, course scope, and task instructions across both the Focused Reader and Study tools: [`src/shared/tutor-config.mjs`](src/shared/tutor-config.mjs).

| Section in `src/shared/tutor-config.mjs` | What it controls |
| --- | --- |
| `TUTOR_IDENTITY` | Tutor persona, language (`American English`), book/course title, active volume lenses (`vol1`–`vol4`), and the gateway scope policy (imported directly by `cloudflare/worker.mjs`) |
| `TEACHING_PRINCIPLES` | Source grounding, active-learning Socratic guidance, no-invented-numbers rule, causal conditions, TeX notation, formatting, and untrusted-input safety |
| `LEARNER_CALIBRATION` | `beginner`, `intermediate`, and `advanced` level guidance plus the optional `blooms` progression overlay |
| `READER_MODES` | Hint-ladder rungs (`check.hintRungs`, default `2` hints before reveal), per-mode word limits, conversation action utterances (`questions`), and instructions for all 11 Focused Reader modes |
| `STUDY_TASKS` | Instructions, parameterized question/card counts, and empty-state guidance for Study tools chat, follow-ups, section/cumulative quizzes, post-quiz explanations, flashcards, diagrams, and progress reports |

Wire protocols that parsers depend on (`%%socratiq-notes%%` JSON schemas, `%%%` follow-up separators, `{{ref:id:text:url}}` source links, quiz/flashcard JSON schemas, and ```` ```mermaid ```` fences) are attached automatically in [`src/shared/tutor-policy.mjs`](src/shared/tutor-policy.mjs), so editing teaching prose in `tutor-config.mjs` cannot accidentally break the interface. After editing `tutor-config.mjs`, run `npm run build:component` and `npm run test:local`.

## How updates affect prior students

Pushing a SocratiQ update or republishing the book preserves prior students' saved work:

- **Browser records stay intact.** Reading marks, practice history, streaks, badges, reading plans, flashcards, quiz scores, and saved chats live in the student's browser (`localStorage` per volume and `IndexedDB` `socratiqDB`). Updating `reader.js` and `study.js` replaces only the static JavaScript bundles, never student storage.
- **Open tabs stay version-matched.** Each live SocratiQ release updates `/vol1`–`/vol4/shared/assets/scripts/socratiq/` and writes an immutable copy to `/socratiq/releases/X.Y.Z/`. If a student keeps a chapter tab open across a deployment and later opens **Study tools** or downloads a **Reading report**, `reader.js` fetches its matching `/socratiq/releases/X.Y.Z/study.js` archive first (or asks the student to reload if versions ever differ).
- **Book rebuilds preserve the live SocratiQ release.** `scripts/preserve_component.py` keeps the deployed `reader.js` and `study.js` pair in place during book builds so a book publish never downgrades SocratiQ.
- **Edited quizzes and sections reconcile gracefully.** Changing a self-check question's wording or removing a section retires stale review reminders when the student visits that chapter while preserving all previously earned XP, streaks, and chapter badges. Before publishing book changes, run `python3 socratiq/scripts/dropped_sections.py vol1 vol2 vol3 vol4` (see [Releases](docs/releases.md)) to catch any accidentally renamed `#sec-` anchors.

## What a reader can do

Select text and choose **Explain this**, or use **Choose a paragraph** to pick
one with the pointer or the arrow keys and Enter. The reader can then ask a
question or choose **More detail**, **Simplify**, **Show an example**, **Map to
taxonomy** or **Check my understanding**. Nothing is sent until the reader asks
for help.

- **Recent passages** keeps up to five discussions and drafts on the current
  page. **Start over** clears only the current one.
- **Copy answer** includes the source. The source link returns to the passage.
- **Learning preferences** saves an explanation level and an optional background
  and goal in this browser. Later AI requests include them.
- **Guides** explains each feature. The tour opens the first time and can be
  replayed.

AI answers can be wrong. A source link shows which passage was supplied, not
that every claim is supported by it. Feedback on an answer is not a grade.

## AI models

Without any setup, requests go through the book's gateway at
`https://mlsysbook.ai/api/socratiq` to a shared, free model. The gateway holds
the provider key. The reader uses `openai/gpt-oss-120b` and falls back once to
`openai/gpt-oss-20b` when the first is busy. Study tools use the smaller one.
Both names are set in `src/shared/provider-config.js`.

The fallback is used only when the provider is busy, not when the gateway's own
limit is reached. In either case, if the service asks for a wait of two minutes
or less, the reader counts down and asks the larger model once more by itself.
One question therefore makes at most three calls: the larger model, the smaller
one, and the larger one again. After that the reader offers **Retry**.

An explanation that is cut off stays visible and is marked. A cut-off
step of a check is discarded and offered again, because it could not be checked.

Readers can connect a personal model in the reader or in Study tools. Those
requests go straight to the chosen service, not through the gateway. The key
lasts for the browser session unless the reader chooses to remember it. On a
`github.io` address, such as a preview, it is never remembered, because other
sites share that address.
While a personal model is on, SocratiQ never switches to the shared one.

Never put a provider key in a script, a page or a build.

## Data and service boundaries

There are no accounts and no analytics. The records below are stored in the
browser and do not sync between devices. The list after the table says when some
of them are sent to another service. Clearing site data erases them. Only the
progress backup, the reading plan and the flashcard downloads can be loaded
again.

| Data | Kept in | Saved with |
| --- | --- | --- |
| Reader discussions | Page memory, until the page closes | **Copy answer** |
| Reading marks, practice, badges, bookmarks | Local storage, per volume | **My progress → Download backup** |
| Reading plan | Local storage, per volume | **Download plan** |
| Report profile | Local storage, per volume | Not exported by itself; appears in reports |
| Weekly leaderboard | Local storage, per volume | Not exported, since it holds other people's aliases |
| Flashcards | IndexedDB, `socratiqDB` | JSON or Anki download in Study tools. Anki files lose the review schedule |
| Quiz results | IndexedDB, `socratiqDB`; streak and count in local storage | A PDF with the scores and the latest answers, which cannot be loaded again |
| Saved chats, knowledge graph | IndexedDB, `socratiqDB` | No full export; single answers can be copied or downloaded |
| Settings, preferences, guide and tour state | Local storage | Not exported |
| Personal model key | Session storage, and also local storage if remembered | Never exported |

These actions contact another service:

- **AI help** sends the selected passage, nearby section text, the question,
  recent messages and saved preferences to the model service. AI actions in
  Study tools send the text they work on.
- **Analyze my Progress** sends a summary of the quiz history and recent results,
  with questions, chosen answers, scores, dates and page addresses. It includes
  the previous AI evaluation only if the same AI service wrote it.
- **Feedback** loads a Google Form.
- **Sharing a badge** opens the chosen site or the device's share sheet. The
  reader decides whether to post.
- **Sharing from Study tools** copies a link that contains the answer, or opens an
  email draft for a quiz or for the open flashcard deck. JSON, Anki and clipboard
  flashcard exports include every deck in IndexedDB.

Model answers and restored chats are cleaned before they are shown, so they
cannot run scripts, load images or embed other pages. Restored chats keep their
quiz forms, which cannot send anything to a server. Diagrams use Mermaid's strict
mode.

The quiz PDF from Study tools holds a hidden copy of the scores with a checksum.
The checksum detects damage to that copy. It does not cover the visible page and
cannot prove who made the report. Reading reports have no checksum.

## Build and test

You need Node 22. The self-check test also needs Quarto, the deployment tests
need Python 3 with PyYAML, and the last command below needs pytest.

```bash
cd socratiq
npm ci
npx playwright install chromium webkit firefox
npm run build:component
npm run verify:component
```

The build writes `reader.js` and `study.js` to
`books/shared/assets/scripts/socratiq/`. Commit them with the source change. CI
fails if they do not match the source.

It also puts a copy of both in `dist/component/` with a `release.json` that lists
their checksums. Git ignores that folder. Do not copy `release.json` into
`books/shared/assets/scripts/socratiq/`, because a release stops if it finds one
there.

Browser tests load those built files, so build again before you run them.

```bash
npm run test:local                 # units, Study tools, storage
npm run test:reader:browser        # reader in Chromium
npm run test:gateway               # AI gateway, without Wrangler
npm run test:quizzes               # self-checks in rendered chapters
SOCRATIQ_READER_BROWSER=webkit npm run test:progress
SOCRATIQ_READER_BROWSER=firefox npm run test:progress
python3 -m unittest discover -s tests -p 'test_deploy*.py'
(cd .. && python3 -m pytest -q binder/tests/book/test_socratiq_html_integration.py --confcutdir=binder/tests)
```

To work on the reader, edit `src/reader/`, run `npm run build:component`, and open
the [sample chapter](docs/embedding.md#try-a-local-chapter) or a chapter built
with Quarto. To work on Study tools alone, run `npm run dev`.

To try the current scripts on finished book pages, build the volumes and run
`node tests/rendered-book-check.mjs`. It replaces the scripts in the pages, so it
does not show whether the book itself contains the right ones. For the live site,
use [`verify-stable`](docs/releases.md).

The tests use made-up model answers. They check behavior, not the quality of
real answers. Three scripts call the live service and save what it returns. Run
them by hand, since they use the shared free quota:

```bash
node tests/reader-live-smoke.mjs /tmp/socratiq-live-UNIQUE-RUN
node tests/reader-quality-probes.mjs /tmp/socratiq-probes-UNIQUE-RUN
node tests/reader-mode-eval.mjs /tmp/socratiq-mode-eval-UNIQUE-RUN
```

The last one follows a script on public chapters: an explanation, a simpler one,
a check with a wrong answer, and a follow-up. It checks fixed rules such as word
limits. It does not cover **More detail**, **Show an example**, **Show the
answer** or **Map to taxonomy**. By default it runs a step every 45 seconds and
stops after 16 requests, including retries. It saves the last response of each
step. Read the saved answers against the passage. These small runs do not measure
learning.

## Code map

| Location | Responsibility |
| --- | --- |
| `src/reader/index.js` | Entry point on a book page |
| `src/reader/ui.js`, `markup.js`, `turns.js` | Reader panel, its HTML and its conversation |
| `src/reader/check-steps.js`, `review-reply.js` | The steps of a check, and what a reader sees of a reply |
| `src/reader/preferences.js`, `model-settings.js` | Learning preferences and the reader's own AI model |
| `src/reader/context.js`, `picker.js` | Passage capture and paragraph picking |
| `src/reader/transport.mjs` | Requests, streaming, waiting and service errors |
| `src/reader/render.js`, `macros.js`, `styles.js` | Markdown, math and layout |
| `src/reader/passage-sessions.js` | Recent passages |
| `src/reader/guides.js`, `onboarding.js` | Feature help and the tour |
| `src/reader/study.js` | Loads Study tools on demand |
| `src/reader/progress/` | Reading marks, practice, badges, backups and reports |
| `src/shared/tutor-config.mjs` | Administrator teaching configuration: persona, principles, levels, Reader modes and Study tasks |
| `src/shared/tutor-policy.mjs`, `calibration.mjs` | Locked wire protocols, key-leak scrubbing, quote-verified check grading and learner calibration |
| `src/shared/provider-config.js`, `byok-provider.js` | Shared gateway address/models, BYOK provider allowlist, OpenRouter PKCE and secret redaction |
| `src/shared/preferences.js`, `volume.mjs`, `calendar.mjs`, `composing.js`, `figure-parameters.mjs` | Learner preferences, book/theme volume identity, local calendar math, IME Enter guard and interactive figure readouts |
| `src/shared/taxonomy-map.js` | Generated ML Systems Taxonomy (F/S/P/Q/T) chapter index and `@`-mention search |
| `src/study/js/index.js`, `session.js` | Study tools startup and what its parts share |
| `src/study/js/actions.js`, `answers/` | Questions, quizzes, diagrams and progress reports |
| `src/study/js/components/` | Quizzes, flashcards, saved chats, graph and settings |
| `src/study/js/utils/`, `libs/` | Host-book DOM text extraction (`utils/`) and Study workspace storage, transport and helpers (`libs/`) |
| `src/study/js/reports/` | On-demand reading-report PDF generator (`reading-pdf.js`) |
| `src/study/configs/` | Database layout, provider settings and user-payload templates |
| `cloudflare/` | AI gateway and its tests |
| `scripts/` | Packaging, deployment checks and taxonomy sync |
| `tests/` | `reader-*` for the reader, `study-*` for Study tools, `gateway-*` for the AI gateway, `test_deploy*.py` for releases |

After the taxonomy changes, run `./taxonomy/taxonomy build` and then
`node socratiq/scripts/sync-taxonomy.mjs` from the repository root. This
regenerates `src/shared/taxonomy-map.js`. Do not edit that file by hand.

To remove SocratiQ from the book, delete the reader script from the Quarto HTML
configurations. Readers' saved records stay in their browsers.
