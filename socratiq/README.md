# SocratiQ

**[Try Live on MLSysBook.ai](https://mlsysbook.ai/vol1/)** · **[Learner Guide (`socratiq.qmd`)](../books/shared/frontmatter/socratiq/socratiq.qmd)** · **[Paper (`arXiv:2502.00341`)](https://arxiv.org/abs/2502.00341)** · **[ACM WCAE '25 (`DOI`)](https://doi.org/10.1145/3743646.3750010)** · **[AI Gateway](cloudflare/README.md)** · **[Changelog](CHANGELOG.md)** · **[Cite (`BibTeX`)](#citation)**

SocratiQ is an in-page AI teaching assistant, active-reading tracker, and study workspace for static online textbooks. Built for [*Machine Learning Systems*](https://mlsysbook.ai), it ships as two paired browser bundles compiled from [`src/`](src/):

- **Focused Reader (`reader.js`)** loads on every book page (`vol1`–`vol4`). It explains selected passages, runs Socratic understanding checks with a hint ladder and quote-verified feedback, and tracks local reading marks, syllabus plans, badges, and backups.
- **Study Tools (`study.js`)** holds multi-turn chapter chat, section and cumulative quizzes, SM-2 spaced-repetition flashcards, the chapter knowledge graph, and downloadable PDF reports. `reader.js` loads `study.js` only on demand when a learner opens **Study tools**, follows a deep link, or exports a **Reading report**.

**What it is and is not:** SocratiQ is a client-side, zero-account, zero-telemetry learning companion designed around active recall and Socratic scaffolding ([Jabbour et al., WCAE '25 / arXiv:2502.00341](#citation)). Reading progress, flashcards, and saved chats live in the learner's browser; AI requests use either a lightweight stateless gateway or the learner's own API key / local Ollama model. It is **not** a proctoring tool, an authenticated grading service, or an LMS gradebook integration.

| Start here by role | Where to jump |
| --- | --- |
| **Course instructor** (assign chapters, collect reading reports, understand classroom limits) | [Quick-Start Workflows](#quick-start-workflows) → [4. Pedagogical Engine](#4-pedagogical-engine-practice-modes-checks-progress-and-study-tools) → [5. Data, Privacy & Backups](#5-data-privacy-backups-and-student-updates) |
| **Book adopter / self-hoster** (customize tutor prompts, embed in another Quarto/HTML site, run your own gateway) | [3. Customize the Tutor](#3-administrator-guide-customizing-how-socratiq-teaches) → [8. Embed in Another Book](#8-embedding-socratiq-in-another-static-book) → [AI gateway (`cloudflare/README.md`)](cloudflare/README.md) |
| **Contributor / release maintainer** (architecture, code map, test suites, live rollout & rollback) | [1. Architecture](#1-architecture-and-system-boundaries) → [6. Code Map](#6-code-map-and-maintenance-conventions) → [7. Build & Test](#7-build-test-and-live-model-evaluation) → [9. Release & Rollback](#9-releasing-and-rolling-back) |

## Quick-Start Workflows

- **Assign reading in a course (works on `mlsysbook.ai`, no server or student accounts required):**
  1. **Create & share a syllabus plan:** Open the target volume, choose **My progress → Reading plan**, select assigned chapters and optional due dates, add a course title, and click **Download plan** to export a learner-free syllabus JSON file.
  2. **Student study & report export:** Students open the same volume, choose **My progress → Reading plan → Import plan**, inspect the preview, and click **Use this plan → Save plan**. As they read sections and try self-checks, **Reading report** defaults to **Assigned chapters only**; students download the PDF (or choose **Print** for selectable system-font HTML) and submit it through your LMS.
  3. **Classroom limits to know up front:** SocratiQ has **no authenticated submission service or LMS grade sync**—completion dates come from the student's local device, volume totals include any pre-course reading in those chapters, and XP, badges, and reports record participation rather than verified identity or mastery. Also note that the free shared gateway allows **10 AI requests/minute per client IP** (or IPv6 `/64` network) and **120/minute per Cloudflare location**; in a live classroom or lab behind one campus NAT, ask students to connect a personal BYOK key or local Ollama ([Section 2](#2-ai-transport-and-personal-api-key-safety)).
- **Customize how SocratiQ teaches (requires building and hosting your own bundles):** Edit [`src/shared/tutor-config.mjs`](src/shared/tutor-config.mjs), rebuild `reader.js` and `study.js`, and host your own copy with either your own Cloudflare Worker gateway or BYOK (the public `mlsysbook.ai` gateway accepts only `mlsysbook.ai` and `harvard-edge.github.io` origins)—see **[Section 3](#3-administrator-guide-customizing-how-socratiq-teaches)** and **[Section 8](#8-embedding-socratiq-in-another-static-book)**.
- **Try SocratiQ offline on a local HTML page:** Package `dist/component/` and open the standalone two-section sample chapter—see **[Section 8](#8-embedding-socratiq-in-another-static-book)**.

---

## 1. Architecture and System Boundaries

*For contributors and integrators (see the [Glossary](#glossary) for web terms).* SocratiQ uses **this single `README.md` plus executable contract tests** ([`tests/module-boundaries.test.mjs`](tests/module-boundaries.test.mjs), [`tests/doc-contracts.test.mjs`](tests/doc-contracts.test.mjs), and [`tests/component.test.mjs`](tests/component.test.mjs)) instead of scattered design documents. On every test run, CI verifies import boundaries, Markdown links and `#heading` anchors, 880 px Mermaid rendering, `tutor-config.mjs` diff lines, Code Map file coverage, `npm` scripts, prompt outputs, gateway constants, and the standalone HTML embed example.

Every chapter page mounts `reader.js` on load and fetches `study.js` only when the learner opens Study Tools, follows a deep link, or exports a Reading Report PDF:

```mermaid
flowchart TB
  accTitle: SocratiQ browser architecture
  accDescr: A Quarto chapter page mounts Focused Reader on load, which lazily loads the study.js bundle either for the interactive Study Tools workspace or for standalone Reading Report PDF generation, while sharing pure logic from src/shared.

  Page["Quarto Chapter Page (section anchors & authored self-checks)"]
  Reader["Focused Reader — reader.js (Shadow DOM, loads on every page)"]

  subgraph StudyBundle["study.js — Lazy-Loaded Bundle"]
    Study["Study Tools Workspace (Shadow DOM + IndexedDB socratiqDB)"]
    Report["Reading Report PDF — reading-pdf.js (runs without opening chat DB)"]
  end

  Shared["Shared Core — src/shared/ (prompts, BYOK safety, calibration, taxonomy)"]

  Page --> Reader
  Reader -->|"Open Study workspace or deep link"| Study
  Reader -->|"Export Reading Report PDF"| Report
  Reader --> Shared
  StudyBundle --> Shared
```

### Architectural invariants

- **Bundle isolation:** [`src/reader/`](src/reader/) and [`src/study/`](src/study/) never import each other (`node --test tests/module-boundaries.test.mjs`). Shared logic—prompts, BYOK validation, preferences, volume detection, travel-safe local day math, figure readouts, and taxonomy metadata—lives in [`src/shared/`](src/shared/).
- **Shadow DOM & prompt hygiene:** Both bundles mount inside shadow roots so textbook CSS and tutor controls cannot collide. Before capturing chapter text or interactive figure parameters for AI requests, both bundles clone the DOM and strip hidden quiz answers and SocratiQ chrome.
- **Version-locked `window.SocratiqStudy` loader ([`src/reader/study.js`](src/reader/study.js)):** When `reader.js` is served from `/volN/shared/assets/scripts/socratiq/reader.js` on `https://mlsysbook.ai`, it first requests `/socratiq/releases/<version>/study.js` (so a tab kept open across a deployment gets its exact matching `study.js`) and falls back to sibling `./study.js` only on network failure. On all other hosts and paths it requests sibling `./study.js`. Every host verifies `window.SocratiqStudy.version === reader.version` before opening.

| `window.SocratiqStudy` member | Responsibility in [`src/study/js/index.js`](src/study/js/index.js) |
| --- | --- |
| `open()` | Initializes Study Tools on first open, then displays the workspace |
| `close()` | Hides Study Tools and returns focus to the Focused Reader |
| `reportPDF()` | Renders a Reading Report PDF without starting chat or opening `socratiqDB` |
| `ready` | Promise getter that initializes Study Tools hidden (used for `?scroll-to=` passage links) |
| `version` | Package version string; must equal the active `reader.js` version on every host |

---

## 2. AI Transport and Personal API Key Safety

Without setup, requests go through the book's Cloudflare Worker gateway (`https://mlsysbook.ai/api/socratiq`), which holds the shared Groq credential on the server. Learners and instructors can optionally connect a personal model (**Bring Your Own Key / BYOK**) in Focused Reader or Study Tools; BYOK requests go straight from the browser to the chosen provider and never touch the book gateway.

```mermaid
flowchart TB
  accTitle: SocratiQ AI request routing
  accDescr: Requests use the book's Cloudflare Worker gateway by default, or go directly from the browser to a personal HTTPS provider or local loopback Ollama server when BYOK is enabled.

  Ask["Learner requests AI help in Reader or Study Tools"] --> Mode{"Personal AI (BYOK) enabled?"}

  Mode -->|"No (default)"| GW["Shared Gateway (mlsysbook.ai/api/socratiq)"]
  GW --> SharedModels["Groq via server key (120b Reader / 20b Study)"]

  Mode -->|"Yes (cloud provider)"| Direct["Direct Browser HTTPS (key sent only to chosen host)"]
  Direct --> Cloud["Google Gemini, Anthropic Claude, OpenAI, OpenRouter, Groq, Atlas Cloud, or Custom HTTPS"]

  Mode -->|"Yes (local model)"| Local["Keyless Loopback HTTP"]
  Local --> Ollama["Local Ollama (localhost / 127.0.0.1)"]
```

### Shared gateway routing, fallback, and retry behavior

Focused Reader uses `openai/gpt-oss-120b` by default; Study Tools use `openai/gpt-oss-20b` ([`src/shared/provider-config.js`](src/shared/provider-config.js)). Both shared-gateway models run with `reasoning_effort: "low"` and `max_tokens: 2048` so reasoning tokens never starve 10-question quizzes or Socratic check notes, and Study Tools default to `temperature: 0.4` for chat and `temperature: 0.2` for structured JSON quizzes and flashcard decks. On the shared path, one learner action in Focused Reader makes **at most three requests** (primary `120b` → one `20b` busy-provider backup → one timed `120b` retry with backup disabled):

| Gateway / stream condition | Focused Reader behavior ([`src/reader/transport.mjs`](src/reader/transport.mjs) & [`ui.js`](src/reader/ui.js)) |
| --- | --- |
| HTTP `429` with `upstream_rate_limited` (Groq busy) | Tries backup model `openai/gpt-oss-20b` once automatically before asking the learner to wait |
| HTTP `429` with `rate_limit_exceeded` (10/min IP) or `service_busy` (120/min location) | Does **not** switch models; waits if `Retry-After` is 120 seconds or less, otherwise offers manual **Retry** |
| Any `429` with `Retry-After <= 120` seconds | Counts down in the UI and retries the selected service once automatically with backup disabled |
| HTTP `502` (upstream failure) or `503` (`gateway_disabled` / unconfigured) | Shows a service-unavailable message and manual **Retry** without switching models |
| Stream cut off or unreadable SSE event mid-reply | Stops immediately at the gap (never stitches across missing text). Partial explanations stay visible for **More detail**; partial Socratic check steps are discarded and offered again |

### Focused Reader input and stream limits

| Input or stream guard (`src/reader/transport.mjs`) | Limit | Why it exists |
| --- | ---: | --- |
| Learner question length | 2,000 characters | Keeps prompts focused and prevents accidental document pastes |
| Selected passage quote | 8,000 characters | Oversized selections stay unsent and prompt the learner to select a shorter passage |
| Surrounding section context | 12,000 characters | Grounds answers in nearby headings/definitions without overflowing context |
| Total assembled request budget | 18,000 characters | Caps combined passage, context, preferences, and bounded conversation history |
| Stream completion timeout | 45 seconds | Cancels hung connections cleanly (Worker hard ceiling is 40 seconds) |

### Personal API key (BYOK) security controls

| Control | Enforced behavior ([`src/shared/byok-provider.js`](src/shared/byok-provider.js)) |
| --- | --- |
| **Isolated from book servers** | Personal keys go directly from the browser to the chosen provider endpoint (and never to loopback Ollama). Every BYOK request rejects `mlsysbook.ai`, `*.github.io`, and any `/api/socratiq` URL (`isForbiddenGatewayHost`), strips URL credentials and `?key=` / `?api_key=` query parameters, and never falls back to the shared gateway while BYOK is on. |
| **Session-only by default & 1-click OpenRouter PKCE** | Keys live in tab `sessionStorage` unless the learner checks **Remember key on this browser**. One-click **OpenRouter sign-in (OAuth PKCE)** creates a session-only key in `sessionStorage` without overwriting any previously remembered persistent key. Same-origin scripts can read browser storage, so remember keys only on trusted sites and private devices. |
| **Blocked persistence on preview & multi-tenant hosts** | **Remember key** (`localStorage`) is disabled in code and UI on shared suffixes—including the `harvard-edge.github.io` dev preview (`.github.io`, `.gitlab.io`, `.pages.dev`, `.netlify.app`, `.vercel.app`, `.web.app`, `.firebaseapp.com`)—where unrelated repos share origin storage. |
| **HTTPS & loopback validation** | `validateByokEndpoint()` enforces an exact HTTPS host allowlist (`generativelanguage.googleapis.com`, `api.anthropic.com`, `api.openai.com`, `openrouter.ai`, `api.groq.com`, `api.atlascloud.ai`) by default; when a user configures a custom endpoint, `https://` is required (`allowCustomHttps: true`) and shared between Study Tools and Focused Reader. Plain `http://` is restricted to keyless `localhost`, `127.0.0.1`, or `[::1]` (default local Ollama preset: `gemma3:4b` with `16,384`-token context on native `/api/generate`, plus `gemma3:1b` and `gemma3:270m`). |
| **Pattern redaction & export exclusion** | `redactSecrets()` scrubs recognizable key patterns (`sk-*`, `AIza*`, `gsk_*`, `Bearer`, `?key=`) from error banners and logs. Settings keys are excluded from backups, plans, reports, share links, and saved chats—do not paste raw secrets into chat text. |
| **Sanitized Markdown & Mermaid** | All streamed and restored replies pass through DOMPurify (blocking scripts, external images, iframes, and remote CSS `url(...)` / `@import`) and Mermaid `strict` mode with locked `themeCSS`. |

Never embed a provider API key in HTML, committed source, or build scripts.

---

## 3. Administrator Guide: Customizing How SocratiQ Teaches

*Applies when building and hosting your own SocratiQ bundles ([Section 8](#8-embedding-socratiq-in-another-static-book)).* Administrators configure SocratiQ's persona, Socratic guardrails, learner calibration, Focused Reader modes, and Study Tools prompts in **one declarative file**: [`src/shared/tutor-config.mjs`](src/shared/tutor-config.mjs).

| Export in [`src/shared/tutor-config.mjs`](src/shared/tutor-config.mjs) | What administrators control |
| --- | --- |
| `TUTOR_IDENTITY` | `persona` (sets tutor voice and language), `outsideSourceHeading` (`**Beyond this passage:**`), volume lenses (`vol1`–`vol4`), and `gatewayScopePolicy` (imported directly by [`cloudflare/worker.mjs`](cloudflare/worker.mjs) as `SCOPE_POLICY`—redeploy your Worker if changed) |
| `TEACHING_PRINCIPLES` | Passage grounding, active-learning Socratic posture, no-invented-numbers rule, causal failure conditions, TeX math notation, formatting, and untrusted-input defense |
| `LEARNER_CALIBRATION` | `beginner`, `intermediate`, and `advanced` level guidance (Reader + Study), plus the `overlays.blooms` progression toggle (used by Study Tools) |
| `READER_MODES` | `check.hintRungs` (array of prompt strings—add or remove strings to change hint count before reveal; default 2), per-mode `wordLimits`, button utterances (`questions`), and prompts for all 11 Focused Reader modes |
| `STUDY_TASKS` | Prompts and counts (`sectionQuiz.questionCount`, `cumulativeQuiz.questionCount`, `flashcardDeck.maxCards`)—updating `instructions(...)` and `noQuizzesMessage` automatically—for Study chat, quizzes, explanations, flashcards, diagrams, and progress reports |

Wire protocols that UI parsers depend on—`Mode:` headers, hidden `%%socratiq-notes%%` JSON keys, `%%%` follow-up separators, `{{ref:id:text:url}}` passage links, quiz/flashcard JSON schemas, and ```` ```mermaid ```` fences—are attached automatically by [`src/shared/tutor-policy.mjs`](src/shared/tutor-policy.mjs). Word limits and question counts are instructions to the model; client validators accept any nonempty valid quiz or flashcard array.

### Worked customization example

To customize the tutor persona for a graduate seminar, tighten initial Focused Reader explanations from 120 to 90 words, and increase section quizzes from 3 to 5 questions:

```diff
--- a/socratiq/src/shared/tutor-config.mjs
+++ b/socratiq/src/shared/tutor-config.mjs
@@
 export const TUTOR_IDENTITY = Object.freeze({
   name: 'SocratiQ',
   language: 'American English',
   bookTitle: 'Machine Learning Systems (mlsysbook.ai)',
-  persona: 'You are SocratiQ, a tutor for readers of the open machine-learning-systems textbook series. Use American English.',
+  persona: 'You are SocratiQ, a graduate seminar TA for CS 249r. Emphasize tail-latency bounds and hardware bottleneck math. Use American English.',
@@
   wordLimits: Object.freeze({
-    explain: 120,
+    explain: 90,
@@
   sectionQuiz: Object.freeze({
-    questionCount: 3,
+    questionCount: 5,
```

Inspect the compiled Reader and Study system prompts from Node (confirming `at most 90 words` and `Write 5 multiple-choice questions`), then rebuild and run the contract checks:

```bash
cd socratiq
node -e "import('./src/shared/tutor-policy.mjs').then(m => {
  console.log('=== READER ===\n' + m.buildTutorSystemPrompt({ mode: 'explain', level: 'advanced', volume: 'vol2' }));
  console.log('\n=== STUDY ===\n' + m.buildStudySystemPrompt({ task: 'sectionQuiz', level: 'advanced', volume: 'vol2' }));
})"
npm run build:component
npm run verify:component
node --test tests/tutor-config.test.mjs tests/tutor-policy.test.mjs tests/doc-contracts.test.mjs
```

---

## 4. Pedagogical Engine: Practice Modes, Checks, Progress, and Study Tools

SocratiQ keeps **three practice surfaces** separate so exploratory AI conversations never alter reading completion or quiz scores:

| Activity | Who checks it | Where the result goes |
| --- | --- | --- |
| **Chapter self-checks & recall** (`.quiz-item` callouts or **Practice recall**) | Browser grades authored `data-key` choices; open recall uses learner self-rating (**I recalled it** or **Review later**) | Volume progress (`localStorage`), participation XP, streaks, chapter badges, and Reading Reports |
| **Check my understanding** (Focused Reader Socratic tutor) | AI model judges against a hidden per-question key; browser verifies cited quotes appear in the learner's own text (`verifyCorrectVerdict`) | Temporary page memory only — **earns 0 XP and never alters progress or reports** |
| **Study Tools quizzes** (Section Quiz, Cumulative Quiz, or offline fill-in-the-blank) | Deterministic choice grading in [`quiz-storage.js`](src/study/js/components/quiz/quiz-storage.js) | `IndexedDB` `socratiqDB` + Study quiz streak (`localStorage`); only a passed **Cumulative Quiz** marks a chapter complete in Study statistics |

### Focused Reader and Socratic understanding checks

Learners select text for **Explain this** (or **Choose a paragraph** with pointer or keyboard), then ask follow-ups or choose **More detail**, **Simplify**, **Show an example**, **Map to taxonomy**, or **Check my understanding**. Up to five **Recent passages** stay in page memory. Explanations end with a **Think about it** prompt and stay grounded in the passage (examples may invent a setting, never numbers; follow-ups and **More detail** may append one `**Beyond this passage:**` paragraph).

```mermaid
flowchart TB
  accTitle: Socratic Check my understanding flow
  accDescr: The tutor asks one question with a hidden answer key. The model judges each learner answer against the key while the browser verifies cited learner quotes, giving one free clarification if quotes fail to confirm a correct verdict, offering two progressive hints on incomplete tries, and revealing the full answer on try three or on request before asking the learner to restate it.

  Start["Check my understanding"] --> Ask["Tutor asks 1 question + hidden %%socratiq-notes%% key"]
  Ask --> Submit["Learner submits answer (or requests Show answer)"]
  Submit --> Verdict{"AI verdict + browser quote check (verifyCorrectVerdict)"}

  Verdict -->|"Confirmed correct"| Done["Complete — offer Next question or follow-up"]
  Verdict -->|"1st unconfirmed 'correct' before final try"| Clarify["Ask learner to clarify in own words (try not counted)"]
  Verdict -->|"Try 1 or Try 2 incomplete"| Hints["Hint 1 (reread cue) -> Hint 2 (concrete cue, key terms scrubbed)"]
  Verdict -->|"Try 3 incomplete or Show answer"| Reveal["Reveal full answer + ask learner to restate reasoning"]

  Clarify --> NextTry["Learner submits revised answer (returns to Submit)"]
  Hints --> NextTry
  Reveal --> Restate["Learner restates in own words"] --> Done
```

- **Client-owned tries & controls ([`src/reader/check-steps.js`](src/reader/check-steps.js)):** SocratiQ—not the LLM—counts tries and selects the hint rung. **Give me a hint** and `"I'm stuck"` count as tries; **Show the answer** appears after Try 1; asking for the answer in prose reveals it immediately. **Simplify**, **Show an example**, and **Map to taxonomy** stay open mid-check without ending the question.
- **Quote-verification rules ([`verifyCorrectVerdict`](src/shared/tutor-policy.mjs) & [`review-reply.js`](src/reader/review-reply.js)):**

| Check applied to a `"correct"` model verdict | Requirement to pass |
| --- | --- |
| **Verbatim / fuzzy match in learner text** | Every cited quote in the model's hidden JSON notes must appear in the learner's answer (ignoring case/punctuation; quotes of 5+ words allow 1 word difference in 5) |
| **Negation preservation** | Cited quote must not drop a negation present in the learner's sentence (e.g. `"is not reused"`) |
| **Non-echoed length** | After removing quotes copied from the question itself, remaining evidence must span at least 3 words (or the entire answer if shorter) |
| **Prompt-injection & meta-request block** | Learner text is never treated as an instruction; meta-requests asking to be marked correct are rejected |
| **Missing-key fallback** | If the initial hidden key was missing or malformed, the model judges directly against the passage and **Show the answer** requests a fresh explanation on the final try |

- **Answer-key leak scrubbing:** Questions, hints, and mid-check help buffer until complete and run through `splitTutorReply`, `redactKeyTermLeaks`, and `scrubKeyEchoes` (removing labeled answers or 6-word key echoes). Lexical checks catch copied or labeled leaks, not arbitrary paraphrases, and the hidden key is visible in browser developer tools—acceptable because Socratic checks are ungraded formative practice.

### Participation XP, badges, and weekly codes

| Volume activity (`localStorage`, per `data-volume`) | Participation XP | Rule |
| --- | ---: | --- |
| First deliberate **Mark as read** on a `#sec-*` section | 10 | Scrolling only saves a bookmark (0 XP); unmarking for review keeps prior XP and chapter badges |
| First attempt on a `.quiz-item` or **I recalled it** | 5 | **Review later** records a `deferred` reminder (0 XP) without erasing prior attempts |
| First correct answer or recall on a later local calendar day | 5 | One-time spaced-return bonus |
| Viewing an answer, scrolling, or repeating an action | 0 | Prevents repeated clicking for points |

Streaks follow local calendar days (staying active through the next local day; personal bests and badges never expire). Hexagonal chapter badges mark completed section checklists (adding a check mark for full practice coverage and a star for a later-day recheck); shields recognize part, volume, or series completion. The optional **Weekly leaderboard** compares manually exchanged alias codes locally with no server.

### Study Tools internals (`src/study/`)

- **Bounded chapter chat & `@` mentions ([`src/study/js/answers/question.js`](src/study/js/answers/question.js)):** Builds `system` prompts via `buildStudySystemPrompt`, includes **up to 6 completed Q&A exchanges within a 6,000-character budget**, resolves `@`-mentioned sections and callouts ([`create_text_ref.js`](src/study/js/components/quizBtns/create_text_ref.js)), renders `{{ref:id:text:url}}` source previews, turns `%%%` questions into follow-up chips, and pairs Mermaid diagrams ([`diagram.js`](src/study/js/answers/diagram.js)) when requested.
- **Versioned saved chats ([`save_chats.js`](src/study/js/libs/utils/save_chats.js)):** Each save increments a chat `version`; concurrent edits in another tab fork into a new chat instead of overwriting, and deleting a chat aborts active streams so deleted chats never resurrect.
- **Section & Cumulative Quizzes ([`src/study/js/components/quiz/`](src/study/js/components/quiz/)):** Section Quiz uses the section nearest the viewport center; Cumulative Quiz extracts top-level `<section>` blocks in reading order and samples whole paragraphs deterministically across the chapter ([`textExtractor.js`](src/study/js/utils/textExtractor.js)). When AI is offline, [`backupQuiz.js`](src/study/js/components/quiz/backupQuiz.js) generates a local fill-in-the-blank quiz. Quiz PDFs carry a consistency checksum (detecting file damage, not authorship).
- **SM-2 flashcards ([`spaced-repetition.js`](src/study/js/components/spaced_repetition/spaced-repetition.js)):** Shared across volumes in `socratiqDB` (migrating pre-0.4.0 `chapter_card_sets` automatically). Ease starts at 2.5, updates by SM-2 on every review, and never drops below 1.3; intervals cap at 3,650 days:

| Learner rating | Repetitions | Ease adjustment | Next review interval |
| --- | --- | --- | --- |
| `0` (Reset) | Reset to 0 | SM-2 delta **minus an extra 0.3** (min 1.3) | 1 day |
| `2` (Hard) | Reset to 0 | Standard SM-2 delta (min 1.3) | 1 day |
| `3` (Good) | `+1` | Standard SM-2 delta (min 1.3) | 3 days (1st), 7 days (2nd), then `round(interval * ease)` |
| `5` (Memorized) | `+1` | Standard SM-2 delta (`+0.1`) | 3 days (1st), 7 days (2nd), then `round(interval * ease * 1.2)` |

**JSON export** preserves decks and schedules (import cap: 10 MiB, 1,000 decks, 10,000 cards); **Anki text export** transfers plain-text card content into a single deck without schedules.

---

## 5. Data, Privacy, Backups, and Student Updates

There are **no user accounts and no background telemetry**. Clearing browser site data erases local records unless exported first.

| Data | Browser storage | Export / restore path |
| --- | --- | --- |
| Reader passage discussions (up to 5) | Page memory (until tab closes) | **Copy answer** (includes passage citation link) |
| Reading marks, practice, streaks, badges, bookmarks | `localStorage`, per volume (`socratiq_*_v1:volN`) | **My progress → Download backup** (restorable JSON) or optional **Choose private folder** |
| Reading plan & report profile | `localStorage`, per volume (`socratiq_*_v2:volN`) | **Download plan** exports learner-free syllabus JSON; profile appears only in reports |
| Weekly leaderboard snapshots | `localStorage`, per volume | Excluded from backups so friends' aliases are never exported |
| Flashcard library | IndexedDB `socratiqDB` (site-wide) | Study Tools JSON (with schedules) or Anki plain-text import/export |
| Study quiz results & saved chats | IndexedDB `socratiqDB` (+ quiz streak in `localStorage`) | Quiz summary PDF (not re-importable); single chat replies can be copied, downloaded, or shared |
| Preferences, guides, tour state | `localStorage` (origin-wide) | Not exported |
| Personal BYOK API key | `sessionStorage` (+ `localStorage` only if remembered on non-shared hosts) | **Never exported or sent to book servers** |

### External network disclosures

1. **AI tutoring, quizzes, flashcards, and diagrams** send the selected passage or sampled chapter text, learner prompt, bounded recent turns, and saved learning preferences to the active AI service.
2. **Analyze my Progress** sends Study quiz history and recent attempts (questions, chosen answers, scores, timestamps, chapter URLs) when requesting the stream—including the prior AI evaluation **only** if its saved service fingerprint matches the current provider endpoint and key—and records the newly evaluated history after streaming succeeds.
3. **Sharing from Study Tools** encodes the selected reply into a `?shared_messages=...` URL query parameter (or opens a local email draft / badge share preview). Because query parameters can appear in browser history and server logs when opened, review shared text before sending a link.
4. **Feedback** opens an external Google Form.

### Backup and restore procedure (`src/reader/progress/backup.js`)

- **Before switching browsers, clearing site data, or testing a downgrade:** Choose **My progress → Download backup** and verify the file exists on disk (`Last requested` records when a download was triggered, including a canceled save dialog). Export **Reading plans** and **Study Tools flashcards** separately, as progress backups exclude plans, report profiles, friends, settings, and `socratiqDB`.
- **Restoring safely:** Close other book tabs first (Web Locks serialize writes on modern browsers, but `localStorage` cannot guarantee multi-key atomicity across old tabs). Open **Back up or restore progress → Choose backup**, inspect the preview, select which volumes to replace (**each selected volume is replaced in full**), and keep your previous backup file until you check the restored records.
- **Optional automatic folder backup (`auto-backup.js`):** **Choose private folder** holds an in-memory File System Access handle for the active page session only, writing snapshots after marks or practice and stopping on navigation, reload, or conflicting cross-tab edits. Use a private folder and keep manual backups before major changes.

### How software and book updates affect returning students

- **Script updates never wipe browser data:** Publishing `reader.js` and `study.js` replaces static bundles only. Never rename existing `socratiqDB` object stores (including legacy `tinyMLDB_chats` in [`database_schema.js`](src/study/configs/database_schema.js)) or `keyPath`s without an explicit migration.
- **Open tabs and book rebuilds stay coherent:** Live releases archive `/socratiq/releases/X.Y.Z/` so open tabs on `mlsysbook.ai` lazy-load a matching `study.js`, while [`scripts/preserve_component.py`](scripts/preserve_component.py) keeps deployed SocratiQ bundles intact during Quarto book builds.
- **Edited quizzes and removed sections:** Visiting an updated chapter retires review reminders for obsolete question keys or removed `#sec-*` anchors while keeping all earned XP, completion stamps (`socratiq_completions_v1:volN`), award copies (`socratiq_awards_v1:volN`), and badges.

---

## 6. Code Map and Maintenance Conventions

*For contributors.* All paths below live under `socratiq/`:

```text
socratiq/
├── src/
│   ├── reader/                 Focused Reader, Socratic checks, guides, and Study loader
│   │   └── progress/           Section marks, ledger, badges, backups, syllabus plans & reports
│   ├── shared/                 Tutor config & policy, BYOK & gateway config, preferences, taxonomy
│   └── study/                  Lazy-loaded Study Tools (js/, configs/, resources/, cssStyles.js, indexHtml.js)
├── cloudflare/                 Cloudflare Worker AI gateway (worker.mjs, wrangler.toml, test/)
├── scripts/                    Packaging, deployment, release guards, preservation & taxonomy sync
└── tests/                      Unit, doc-contract, module-boundary, Playwright & deploy test suites
```

### Where to look by task

| If you want to... | Edit or inspect |
| --- | --- |
| Customize tutor persona, Socratic rules, word limits, hint rungs, or quiz counts | [`src/shared/tutor-config.mjs`](src/shared/tutor-config.mjs) |
| Inspect wire schemas, answer-key leak scrubbing, or quote verification | [`src/shared/tutor-policy.mjs`](src/shared/tutor-policy.mjs), [`src/reader/review-reply.js`](src/reader/review-reply.js), [`src/reader/check-steps.js`](src/reader/check-steps.js) |
| Change shared gateway models or BYOK provider allowlists / secret redaction | [`src/shared/provider-config.js`](src/shared/provider-config.js), [`src/shared/byok-provider.js`](src/shared/byok-provider.js) |
| Change Focused Reader streaming, input caps, busy-model fallback, or `Retry-After` waits | [`src/reader/transport.mjs`](src/reader/transport.mjs), [`src/reader/ui.js`](src/reader/ui.js) |
| Modify XP scoring, `Review later` (`deferred`) serialization, or completion stamps | [`src/reader/progress/ledger.mjs`](src/reader/progress/ledger.mjs), [`src/reader/progress/storage-keys.mjs`](src/reader/progress/storage-keys.mjs) |
| Modify progress backup/restore validation or folder auto-backup | [`src/reader/progress/backup.js`](src/reader/progress/backup.js), [`src/reader/progress/auto-backup.js`](src/reader/progress/auto-backup.js) |
| Modify course syllabus plans or Reading Report scope and PDF output | [`src/reader/progress/reports/course.mjs`](src/reader/progress/reports/course.mjs), [`src/reader/progress/reports/model.mjs`](src/reader/progress/reports/model.mjs), [`src/study/js/reports/reading-pdf.js`](src/study/js/reports/reading-pdf.js) |
| Add a chapter, habit badge, or new book volume | [`src/reader/progress/catalog.mjs`](src/reader/progress/catalog.mjs), [`src/reader/progress/enamel.js`](src/reader/progress/enamel.js), [`src/reader/progress/badge.js`](src/reader/progress/badge.js), [`scripts/deploy_component.py`](scripts/deploy_component.py) |
| Add an in-app task guide (preserving `original` keys so new ones get a **New** tag) | [`src/reader/guides.js`](src/reader/guides.js), [`src/reader/onboarding.js`](src/reader/onboarding.js) |
| Modify Study Tools chat, Markdown/Mermaid rendering, quizzes, or SM-2 flashcards | [`src/study/js/answers/question.js`](src/study/js/answers/question.js), [`src/study/js/components/markdown/streamdown_markdown.js`](src/study/js/components/markdown/streamdown_markdown.js), [`src/study/js/components/quiz/quiz-storage.js`](src/study/js/components/quiz/quiz-storage.js), [`src/study/js/components/spaced_repetition/flashcard-store.js`](src/study/js/components/spaced_repetition/flashcard-store.js) |
| Change Cloudflare Worker rate limits, CORS origins, or payload caps | [`cloudflare/worker.mjs`](cloudflare/worker.mjs), [`cloudflare/wrangler.toml`](cloudflare/wrangler.toml) |

<details>
<summary><strong>Module inventory (<code>src/reader</code>, <code>src/shared</code>, and <code>scripts</code> coverage enforced by <code>tests/doc-contracts.test.mjs</code>)</strong></summary>

| Location | Responsibility |
| --- | --- |
| [`src/reader/index.js`](src/reader/index.js), [`src/reader/environment.js`](src/reader/environment.js), [`src/reader/version.js`](src/reader/version.js) | Reader entry point, host page/script attributes, and package version constant |
| [`src/reader/ui.js`](src/reader/ui.js), [`src/reader/markup.js`](src/reader/markup.js), [`src/reader/turns.js`](src/reader/turns.js) | Reader panel state, Shadow DOM markup, and conversation turns |
| [`src/reader/check-steps.js`](src/reader/check-steps.js), [`src/reader/review-reply.js`](src/reader/review-reply.js) | Socratic check phases (`asking`/`restate`/`done`) and answer-key leak scrubbing |
| [`src/reader/preferences.js`](src/reader/preferences.js), [`src/reader/model-settings.js`](src/reader/model-settings.js) | Learner preferences dialog and BYOK Personal AI dialog |
| [`src/reader/context.js`](src/reader/context.js), [`src/reader/picker.js`](src/reader/picker.js) | Passage capture (excluding answers/chrome) and keyboard/pointer paragraph picker |
| [`src/reader/transport.mjs`](src/reader/transport.mjs) | Streaming SSE client, input caps, `upstream_rate_limited` fallback, `Retry-After` timer, BYOK dispatch |
| [`src/reader/render.js`](src/reader/render.js), [`src/reader/macros.js`](src/reader/macros.js), [`src/reader/styles.js`](src/reader/styles.js) | Sanitized Markdown/KaTeX renderer, book TeX macros, and Shadow DOM CSS |
| [`src/reader/passage-sessions.js`](src/reader/passage-sessions.js) | Up to 5 in-memory recent passage conversations per page |
| [`src/reader/guides.js`](src/reader/guides.js), [`src/reader/onboarding.js`](src/reader/onboarding.js) | Searchable feature guides and first-visit tour |
| [`src/reader/study.js`](src/reader/study.js) | Version-checked lazy loader for `study.js` and deep-link startup |
| [`src/reader/progress/index.js`](src/reader/progress/index.js), [`src/reader/progress/checkpoints.js`](src/reader/progress/checkpoints.js), [`src/reader/progress/catalog.mjs`](src/reader/progress/catalog.mjs), [`src/reader/progress/storage-keys.mjs`](src/reader/progress/storage-keys.mjs), [`src/reader/progress/ledger.mjs`](src/reader/progress/ledger.mjs) | Section discovery, `.quiz-item` grading, volume catalog, storage keys, and XP/completion ledger |
| [`src/reader/progress/achievements.mjs`](src/reader/progress/achievements.mjs), [`src/reader/progress/collection.mjs`](src/reader/progress/collection.mjs), [`src/reader/progress/dashboard.js`](src/reader/progress/dashboard.js), [`src/reader/progress/overview.js`](src/reader/progress/overview.js), [`src/reader/progress/sidebar.js`](src/reader/progress/sidebar.js), [`src/reader/progress/navigation.js`](src/reader/progress/navigation.js), [`src/reader/progress/styles.js`](src/reader/progress/styles.js) | Habit awards, badge collection state, My Progress dialog, checklists, sidebar rings, navigation, and progress styles |
| [`src/reader/progress/enamel.js`](src/reader/progress/enamel.js), [`src/reader/progress/motifs1.js`](src/reader/progress/motifs1.js), [`src/reader/progress/motifs2.js`](src/reader/progress/motifs2.js), [`src/reader/progress/motifs3.js`](src/reader/progress/motifs3.js), [`src/reader/progress/motifs4.js`](src/reader/progress/motifs4.js), [`src/reader/progress/badge.js`](src/reader/progress/badge.js), [`src/reader/progress/league.js`](src/reader/progress/league.js), [`src/reader/progress/backup.js`](src/reader/progress/backup.js), [`src/reader/progress/auto-backup.js`](src/reader/progress/auto-backup.js) | Badge SVG artwork and per-volume chapter motifs, share previews, weekly alias codes, backup/restore, and folder auto-backup |
| [`src/reader/progress/reports/`](src/reader/progress/reports/) | `course.mjs`, `plan-store.mjs`, `plan.js`, `profile.js`, `model.mjs`, `dialog.js`, `preview.js` |
| [`src/shared/tutor-config.mjs`](src/shared/tutor-config.mjs) | Declarative administrator teaching configuration (persona, principles, levels, modes, tasks) |
| [`src/shared/tutor-policy.mjs`](src/shared/tutor-policy.mjs) | Prompt assembly, wire schemas, key-leak scrubbing, and `verifyCorrectVerdict` |
| [`src/shared/calibration.mjs`](src/shared/calibration.mjs) | Learner explanation-level and Bloom's taxonomy calibration helpers |
| [`src/shared/provider-config.js`](src/shared/provider-config.js) | Shared gateway base URL (`SOCRATIQ_API_BASE`), default Groq models, and token caps |
| [`src/shared/byok-provider.js`](src/shared/byok-provider.js) | BYOK provider registry, HTTPS/loopback validation, shared-origin checks, OpenRouter PKCE, `redactSecrets` |
| [`src/shared/preferences.js`](src/shared/preferences.js) | Cross-bundle learner preference storage (`level`, `background`, `goal`) |
| [`src/shared/volume.mjs`](src/shared/volume.mjs) | Volume ID (`vol1`–`vol4`) and dark/light theme resolution |
| [`src/shared/calendar.mjs`](src/shared/calendar.mjs) | Travel-safe device-local calendar day arithmetic |
| [`src/shared/composing.js`](src/shared/composing.js) | IME composition guard preventing premature Enter submissions |
| [`src/shared/figure-parameters.mjs`](src/shared/figure-parameters.mjs) | Interactive textbook figure parameter extraction for grounded tutoring |
| [`src/shared/taxonomy-map.js`](src/shared/taxonomy-map.js) | Generated ML Systems Taxonomy (`F`/`S`/`P`/`Q`/`T`) chapter index (regenerated via `scripts/sync-taxonomy.mjs`) |
| [`src/study/cssStyles.js`](src/study/cssStyles.js), [`src/study/indexHtml.js`](src/study/indexHtml.js), [`src/study/resources/`](src/study/resources/) | Bundled Shadow DOM stylesheet, Study shell HTML template, and static SVG/icon assets |
| [`src/study/js/index.js`](src/study/js/index.js), [`src/study/js/session.js`](src/study/js/session.js), [`src/study/js/actions.js`](src/study/js/actions.js), [`src/study/js/toolbar.js`](src/study/js/toolbar.js), [`src/study/js/escape-key.js`](src/study/js/escape-key.js) | Study startup (`window.SocratiqStudy`), session state, `aiActionCompleted` router, quiz menu, Escape handling |
| [`src/study/js/answers/`](src/study/js/answers/), [`src/study/js/components/`](src/study/js/components/) | Chat/quiz/diagram/report controllers and UI components (`markdown/`, `quiz/`, `spaced_repetition/`, `graph/`, `progressReport/`, `highlight/`, `quizBtns/`, `settings/`, `modals/`) |
| [`src/study/js/utils/`](src/study/js/utils/), [`src/study/js/libs/`](src/study/js/libs/), [`src/study/js/reports/`](src/study/js/reports/), [`src/study/configs/`](src/study/configs/) | Host-book DOM text extraction & `p-...` IDs (`utils/`), Study transport & `socratiqDB` (`libs/`), `reading-pdf.js` (`reports/`), and DB/prompt configs (`configs/`) |
| [`scripts/package-component.mjs`](scripts/package-component.mjs), [`scripts/deploy_component.py`](scripts/deploy_component.py), [`scripts/deploy_push.sh`](scripts/deploy_push.sh), [`scripts/release_guard.sh`](scripts/release_guard.sh), [`scripts/preserve_component.py`](scripts/preserve_component.py), [`scripts/dropped_sections.py`](scripts/dropped_sections.py), [`scripts/sync-taxonomy.mjs`](scripts/sync-taxonomy.mjs) | Component packaging/digest checks, preview & live staging, push & branch guards, book-rebuild preservation, `#sec-*` drop detection, and taxonomy sync |
| [`cloudflare/`](cloudflare/), [`tests/`](tests/) | Cloudflare Worker gateway and unit/browser/deploy test suites |

</details>

- **Regenerate taxonomy metadata:** After editing `taxonomy/`, run `./taxonomy/taxonomy build && node socratiq/scripts/sync-taxonomy.mjs` from the repository root (never edit `src/shared/taxonomy-map.js` by hand).
- **Remove SocratiQ from a book:** Remove the `reader.js` `<script>` tag from the Quarto HTML configuration; existing learner browser storage remains untouched.

### Glossary

- **BYOK (Bring Your Own Key):** Connecting a personal cloud API key or local Ollama server so requests go directly from the browser to that model rather than the shared book gateway.
- **CSP (Content Security Policy):** Browser HTTP/meta header restricting which scripts, styles, and network hosts (`connect-src`) a page may contact.
- **PKCE (Proof Key for Code Exchange):** Keyless browser OAuth handshake used for one-click OpenRouter sign-in without a client secret.
- **Shadow DOM:** Browser encapsulation boundary keeping SocratiQ's HTML and CSS isolated from the host Quarto chapter.
- **SM-2:** Spaced-repetition flashcard scheduling algorithm adjusting review intervals from learner recall ratings (`0`, `2`, `3`, `5`).
- **SSE (Server-Sent Events):** Streaming HTTP text format (`text/event-stream`) used to display AI tokens incrementally as they arrive.
- **XP:** Participation points earned locally from reading marks and self-checks; never a measure of exam mastery or verified identity.

---

## 7. Build, Test, and Live-Model Evaluation

Requires **Node 22+** (`engines.node` in [`package.json`](package.json)). `npm run test:quizzes` and the Quarto integration test also require **Quarto**; deployment tests require **Python 3 + PyYAML** (`python3 -m pip install PyYAML`) and **pytest**.

```bash
cd socratiq
npm ci
npx playwright install chromium webkit firefox
npm run build:component
npm run verify:component
```

`npm run build:component` writes `reader.js` and `study.js` to `../books/shared/assets/scripts/socratiq/` (commit both files with any `src/` edit; **💬 SocratiQ · 🔒 Check Bundle Is Current** fails CI on bundle drift) and packages `reader.js`, `study.js`, and `release.json` (SHA-256 digests and byte lengths) in `dist/component/` (git-ignored—never copy `release.json` into `books/shared/assets/scripts/socratiq/`). Use `npm run dev` to iterate on Study Tools standalone.

### Automated test suites (deterministic, constructed AI replies)

| Command (from `socratiq/`) | What it verifies | Needs `build:component`? |
| --- | --- | --- |
| `npm run test:local` | All `tests/*.test.mjs` suites: unit tests (`tutor-config`, `tutor-policy`, `byok-provider`, `ledger`, `course`, `report*`), executable doc & Mermaid contracts, module boundaries, component packaging, and Study Tools browser storage/hardening | Yes |
| `npm run test:reader:browser` | Full Playwright Focused Reader & progress journey suite (WCAG A/AA axe checks, phone/tablet viewports, tours, guides, plans, reports, backups, badges) | Yes |
| `npm run test:progress` | Core progress, plans, reports, cross-tab locks, checkpoints, and accessibility subset across browser engines | Yes |
| `npm run test:gateway` | Cloudflare Worker origin allowlist, IPv4/IPv6 `/64` rate-limit keys, payload caps, SSE deadlines, and error mapping (no Wrangler required) | No |
| `npm run test:quizzes` | Renders every cataloged chapter's authored `.quiz` callouts through Quarto Lua filters and grades them in Chromium | Yes |
| `python3 -m unittest discover -s tests -p 'test_deploy*.py'` | Component staging, `0.0.0` + `X.Y.Z` archive immutability, preview parity, and rollback on disposable Git fixtures | No |
| `(cd .. && python3 -m pytest -q binder/tests/book/test_socratiq_html_integration.py --confcutdir=binder/tests)` | Quarto textbook HTML configuration and shared script wiring | Yes |

### Test harness environment variables

| Variable | Accepted values / default | Used by |
| --- | --- | --- |
| `SOCRATIQ_READER_BROWSER` | `chromium` (default), `webkit`, `firefox` | `playwright.reader.config.mjs` (`npm run test:reader:browser`, `npm run test:progress`) |
| `SOCRATIQ_TEST_BROWSER` | `chromium` (default), `webkit` *(throws on `firefox`)* | `tests/study-test-browser.mjs` (`node --test` Study IndexedDB/quiz/chat browser tests) |
| `SOCRATIQ_READER` | File path to an alternate `reader.js` | `tests/quiz-contract.mjs` (`npm run test:quizzes`), for testing live `reader.js` compatibility before a book publish |
| `WORKER_TEST_PORT` | Local port number (default `8799`) | `cloudflare/test/local-integration.test.mjs` (Wrangler local Worker test) |
| `QA_BOOK_ROOT`, `SOCRATIQ_BOOK_QA_OUTPUT`, `QA_BROWSERS`, `QA_VOLUMES`, `QA_DEVICES` | Build root (`../../books/_build`), output folder, and comma-separated engine/volume/device filters | `node tests/rendered-book-check.mjs` (local smoke test against rendered book volumes) |

### Opt-in live-service probes (manual, consumes shared quota)

```bash
node tests/reader-live-smoke.mjs /tmp/socratiq-live-UNIQUE-RUN
node tests/reader-quality-probes.mjs /tmp/socratiq-probes-UNIQUE-RUN
node tests/reader-mode-eval.mjs /tmp/socratiq-mode-eval-UNIQUE-RUN
```

---

## 8. Embedding SocratiQ in Another Static Book

Run `npm run build:component && npm run verify:component`, then deploy `dist/component/{reader.js,study.js,release.json}` together in one versioned directory (retaining the previous directory for rollback) and serve `.js` files with a `text/javascript` media type.

- **Host HTML contract:** Load `reader.js` once as a `defer` classic script with `data-volume="vol1"` matching the `/vol1/` URL path segment. Keep chapter paths and `<section class="level2" id="sec-...">` + direct `<h2>` headings stable, because local progress keys on them. Host unrelated books on separate origins so `localStorage` and `socratiqDB` remain isolated.
- **Custom AI gateway vs. stock workflows:** To point both Focused Reader and Study Tools at your own Cloudflare Worker ([`cloudflare/README.md`](cloudflare/README.md)), set `SOCRATIQ_API_BASE` (the gateway base URL, e.g. `https://example.org/api/socratiq`) in [`src/shared/provider-config.js`](src/shared/provider-config.js) *before* running `npm run build:component`. Setting `data-endpoint="https://example.org/api/socratiq/ai/stream"` (the full stream route) on `<script>` overrides Focused Reader only. Add your site origin to the Worker's `ALLOWED_ORIGINS` and allow the gateway in your page's `Content-Security-Policy` `connect-src`. Because this repository's `.github/workflows/socratiq-*.yml` pipelines enforce `mlsysbook.ai` origins and `vol1`–`vol4` paths, external sites deploy `dist/component/` through their own static-site pipeline.

### Minimal offline chapter (`tests/component.test.mjs` contract)

Save the HTML below as `dist/vol1/example/index.html` (beside `dist/component/{reader.js,study.js}`), run `python3 -m http.server 8080 --bind 127.0.0.1 --directory dist`, and open `http://127.0.0.1:8080/vol1/example/`. Its `connect-src 'self'` policy intentionally blocks remote AI calls so you can verify offline operation: click **Mark as read**, reload, confirm the mark persists in **My progress**, then click **Ask SocratiQ → Study tools** to confirm `study.js` loads on demand. `node --test tests/component.test.mjs` runs this exact block in Chromium:

```html
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy"
        content="default-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data: blob:; connect-src 'self'">
  <title>Serving a model</title>
  <style>
    body { margin: auto; max-width: 44rem; padding: 1rem 1rem 6rem;
           color: #19283f; background: white; font: 18px/1.6 Georgia, serif; }
    h1, h2 { line-height: 1.2; }
  </style>
  <script defer src="../../component/reader.js" data-volume="vol1"></script>
</head>
<body>
  <main id="quarto-document-content">
    <h1>Serving a model</h1>
    <section class="level2" id="sec-latency">
      <h2>Latency</h2>
      <p>Latency measures how long a request takes to complete.</p>
    </section>
    <section class="level2" id="sec-throughput">
      <h2>Throughput</h2>
      <p>Throughput measures how many requests a system completes per unit of time.</p>
    </section>
  </main>
</body>
</html>
```

---

## 9. Releasing and Rolling Back

| What changed | Release workflow | Why |
| --- | --- | --- |
| `reader.js` / `study.js` code, prompts, badges, Study UI | **💬 SocratiQ · 👁️ Preview (Dev)** → **💬 SocratiQ · 🚀 Publish (Live)** | Updates `vol1`–`vol4` scripts and `/socratiq/releases/X.Y.Z/` independently of book builds |
| Chapter text, `#sec-*` anchors, `.quiz` markup, `socratiq.qmd`, Lua filters | Book preview → **📚 Book · 🚀 Publish (Live)** | Component deploys never rewrite chapter HTML (`preserve_component.py` keeps deployed SocratiQ intact) |
| Cloudflare Worker routes, quotas, secrets, or `SCOPE_POLICY` | **💬 SocratiQ Gateway · 🚀 Publish (Live)** ([`cloudflare/README.md`](cloudflare/README.md)) | Independent Worker deployment on `mlsysbook.ai/api/socratiq/*` |

### Releasing the book and SocratiQ together

**Publish the book first and SocratiQ immediately after** so a newly promoted reader never records progress against `#sec-*` anchors that a pending book build removes:

```mermaid
flowchart TB
  accTitle: Coordinated book and SocratiQ release sequence
  accDescr: Run live-reader quiz compatibility and dropped-section anchor checks first, publish the book live, publish SocratiQ live so it archives X.Y.Z, and verify active URLs after the Cloudflare cache purge.

  Pre["1. Pre-merge checks: live reader vs. test:quizzes + dropped_sections.py"]
  Book["2. 📚 Book · 🚀 Publish (Live) (preserve_component.py keeps live SocratiQ)"]
  Soc["3. 💬 SocratiQ · 🚀 Publish (Live) (updates vol1..vol4 + /socratiq/releases/X.Y.Z/)"]
  Purge["4. 🔧 Infra · 🧹 Purge Cloudflare Cache (runs verify-stable URL check)"]

  Pre --> Book --> Soc --> Purge
```

When self-check markup or `#sec-*` anchors changed, run steps 2 and 3 separately so you can inspect a live chapter in each volume in between (otherwise **🌐 All · 🚀 Publish (Live)** with `deploy_book` and `deploy_socratiq` enabled runs SocratiQ last automatically).

Before merging book changes, commit your chapter edits (`dropped_sections.py` compares committed `HEAD`) and run both compatibility checks from the repository root:

```bash
# 1. Verify the currently live reader can grade the new chapters' self-checks
live=$(mktemp -d) &&
  curl -fLo "$live/reader.js" https://mlsysbook.ai/vol1/shared/assets/scripts/socratiq/reader.js &&
  (cd socratiq && SOCRATIQ_READER="$live/reader.js" npm run test:quizzes)

# 2. List any published #sec-* anchors dropped or renamed in committed HEAD vs. live gh-pages
git fetch origin gh-pages:refs/remotes/origin/gh-pages &&
  python3 socratiq/scripts/dropped_sections.py vol1 vol2 vol3 vol4
```

*Bridge-release rule:* If check 1 fails, ship and verify a bridge SocratiQ release that supports both old and new markup **before** publishing the book, and never roll SocratiQ back past that bridge unless you restore the old book first. *(Initial 0.4.0 rollout note — remove once 0.4.0 is live: the pre-0.4.0 live script has no `.sq-overview` and times out in check 1; for 0.4.0 only, verify the old live pair manually in a local static folder instead.)*

<details>
<summary><strong>Maintainer runbook: versioning, dev preview, live publish, and rollback</strong></summary>

1. **Choose a version (`socratiq/`):** While `< 1.0.0`, bump `patch` (`npm version patch --no-git-tag-version`) for compatible fixes and `minor` (`npm version minor --no-git-tag-version`) for new features or changes to embed, quiz markup, anchors, or storage. Omit `npm version` if the candidate is already versioned. Never alter bytes under an already published version, and never release `0.0.0` (reserved for the initial pre-versioned live bootstrap archive). Run `npm run build:component && npm run verify:component`, pass all [automated test suites](#7-build-test-and-live-model-evaluation), and commit `package*.json`, `src/`, `tests/`, and `books/shared/assets/scripts/socratiq/{reader.js,study.js}` together.
2. **Preview on `dev`:** Merge to `dev` so **💬 SocratiQ · 👁️ Preview (Dev)** updates `harvard-edge.github.io/cs249r_book_dev/`. Test a reading mark, reload, checkpoint, **My progress** backup/restore in a separate browser profile, Study Tools, phone viewport, and dark mode.
3. **Publish on `main`:** Confirm **💬 SocratiQ · ✅ Validate (Dev)** completed green on `dev` within 24 hours and matches the candidate byte-for-byte. Merge to `main` and dispatch **💬 SocratiQ · 🚀 Publish (Live)** with `confirm` = `PUBLISH` and `rollback` empty, then confirm **🔧 Infra · 🧹 Purge Cloudflare Cache** (`Verify active SocratiQ URLs after cache purge`) succeeds.
4. **Post-push verification & troubleshooting (run from the repository root):** If verification fails after a push, `gh-pages` may already have advanced—inspect the destination commit, GitHub Pages status, and CDN cache before retrying. To repeat the read-only live URL check from the repository root (`deploy_component.py` expects `./destination`):
   ```bash
   git fetch origin gh-pages:refs/remotes/origin/gh-pages
   git worktree add --detach destination origin/gh-pages
   python3 socratiq/scripts/deploy_component.py verify-stable gh-pages
   git worktree remove destination
   ```
5. **Rollback & downgrade precautions:** Dispatch **💬 SocratiQ · 🚀 Publish (Live)** on `main` with `confirm` = `ROLLBACK` and `rollback` = `<archived X.Y.Z or 0.0.0>` (skips the `dev` freshness guard so a red or expired `dev` run never blocks restoring reviewed archived bytes; if no archive exists, rebuild the last known-good source as a new patch release via preview). Because rolling back scripts does not downgrade data already saved in learners' browsers—and an older script tab can drop `reviewLater` flags or reject newer backup schemas—close other book tabs and download a progress backup with the current reader before testing any downgrade.

</details>

---

## Citation

If SocratiQ's design, active-reading workflows, or pedagogical architecture inform your research, course, or software, please cite the SocratiQ paper ([ACM WCAE '25 proceedings](https://doi.org/10.1145/3743646.3750010) · [open-access arXiv preprint](https://arxiv.org/abs/2502.00341)). The paper introduces SocratiQ's Socratic tutoring, bounded context grounding, adaptive quizzing, and gamified self-regulated learning design (originally built as a single-panel companion and since expanded in 0.4.0 into the paired `reader.js` + lazy-loaded `study.js` architecture documented above):

> Jabbour, Jason, Kai Kleinbard, Olivia Miller, Robert Haussman, and Vijay Janapa Reddi. "SocratiQ: A Generative AI-Powered Learning Companion for Personalized Education and Broader Accessibility." *Proceedings of the Workshop on Computer Architecture Education (WCAE '25)*, ACM, 2025, pp. 1–10. https://doi.org/10.1145/3743646.3750010 (preprint: [arXiv:2502.00341](https://arxiv.org/abs/2502.00341))

```bibtex
@inproceedings{jabbour2025socratiq,
  author        = {Jabbour, Jason and Kleinbard, Kai and Miller, Olivia and Haussman, Robert and Janapa Reddi, Vijay},
  title         = {{SocratiQ}: A Generative {AI}-Powered Learning Companion for Personalized Education and Broader Accessibility},
  booktitle     = {Proceedings of the Workshop on Computer Architecture Education (WCAE '25)},
  series        = {ISCA '25},
  publisher     = {ACM},
  year          = {2025},
  pages         = {1--10},
  doi           = {10.1145/3743646.3750010},
  url           = {https://doi.org/10.1145/3743646.3750010},
  eprint        = {2502.00341},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CY}
}
```

<details>
<summary><strong>arXiv-only BibTeX entry (<code>arXiv:2502.00341</code>)</strong></summary>

```bibtex
@misc{jabbour2025socratiqarxiv,
  author        = {Jabbour, Jason and Kleinbard, Kai and Miller, Olivia and Haussman, Robert and Janapa Reddi, Vijay},
  title         = {{SocratiQ}: A Generative {AI}-Powered Learning Companion for Personalized Education and Broader Accessibility},
  year          = {2025},
  eprint        = {2502.00341},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CY},
  url           = {https://arxiv.org/abs/2502.00341}
}
```

</details>
