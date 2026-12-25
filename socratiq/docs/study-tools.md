# How Study tools work

Study tools are the chat, quizzes, flashcards, quiz statistics and knowledge
graph that open beside a chapter. The source is in `src/study/js/`. The build
turns it into one file, `study.js`.

## Startup

The reader loads `study.js` when someone opens **Study tools** or downloads a
reading report (`src/reader/study.js`). It also starts them, without showing them, on a
page that opens from a source link (`?scroll-to=`), so that they can scroll to the passage, and opens them when a link carries a shared answer (`?shared_messages=`), displaying the shared note without overwriting the recipient's saved chat. On `mlsysbook.ai` it asks for the
archived copy with its own version first, so a tab that stays open during a
release still gets a matching pair. Elsewhere it loads the file beside
`reader.js`. If the versions differ, the reader reports an error instead of
opening Study tools.

`src/study/js/index.js` then sets `window.SocratiqStudy`:

| Member | What it does |
| --- | --- |
| `open()` | Starts Study tools the first time, then shows them |
| `close()` | Hides them and returns to the reader |
| `reportPDF()` | Makes a reading report without starting the chat or its database |
| `ready` | Promise getter that initializes Study tools hidden (used for `?scroll-to=` deep links) |
| `version` | Must equal the reader's version |

The interface lives in a shadow root, so book styles do not affect it. The parts
talk through window events. The main one is `aiActionCompleted`, which asks
`actions.js` to answer a question, make a quiz or draw a diagram.

| File in `src/study/js/` | Role |
| --- | --- |
| `index.js` | Startup and the five `window.SocratiqStudy` members above |
| `session.js` | Shared runtime state: the shadow root, learner `level`, `blooms`, and `model` |
| `actions.js` | Receives `aiActionCompleted` and calls the right file in `answers/` |
| `answers/` | Questions, quizzes, diagrams, progress reports, shared messages |
| `toolbar.js`, `escape-key.js` | The quiz picker and menu, and what Escape closes |
| `components/` | Chat Markdown, quizzes, flashcards, saved chats, graph, and settings (`quizBtns/` indexes `@` mentions and `+ Context`) |
| `utils/` | Host-book DOM text extraction, viewport capture, stable `p-...` paragraph IDs, and HTML escaping |
| `libs/` | Study workspace internals: AI gateway & BYOK transport, IndexedDB (`indexDb.js`), saved chats (`save_chats.js`), TOC cache, and UI helpers |
| `reports/` | Downloadable reading-report PDF generator (`reading-pdf.js`), loaded on demand by the reader |

`npm run dev` opens Study tools on a small sample page, without the reader.

## Database

Study tools keep their records in the IndexedDB database `socratiqDB`. The stores
are listed in `src/study/configs/database_schema.js` and opened by
`src/study/js/libs/utils/indexDb.js`. Missing stores are added when the database
opens. Readers already have data in these stores, so never rename a store or
change its key.

## Saved chats

`libs/utils/save_chats.js` saves the messages on screen as one record per chat.
It remembers which chat is open and always saves to that one. These rules keep
chats from overwriting each other or coming back after they are deleted:

- Switching to another chat or pressing **New Chat** saves the open one first. If
  that fails, the open chat stays on screen and the reader sees a message.
- An answer that is still being written is saved as far as it has come, with a note.
  The rest is not added after the reader has left the chat, and it does not change
  the chat that is open by then.
- Deleting a chat also clears it from the screen, so a late answer cannot save it
  again.
- Opening a chat waits for running deletions and checks again if a new one starts.

Every save gives the chat a new `version`. If another tab has changed the chat, this
tab saves its messages as a new chat, so neither tab loses any. A chat can get the
number of a deleted one, so deleting also compares the date it was created.

## Quizzes

`components/quiz/quiz-storage.js` grades a submission and writes every related
record in one transaction. The streak and the quiz counter are updated afterwards
in local storage, so they can fall behind if that fails. Quiz records include the
page address, so quizzes with the same title in different volumes stay separate.
An older record without a clear source stays unassigned. If the AI service is
unavailable, `components/quiz/backupQuiz.js` makes a short fill-in-the-blank quiz
from the page.

The statistics show pass rates for section quizzes. The app does not know how many
quizzes a chapter could have, so passing every one tried does not mean the
chapter is complete. Only a passed cumulative quiz does. The form stores the type of
a quiz in `data-quiz-type`. Quizzes saved before 0.4.0 have none, so their title
decides.

These results are separate from the self-checks and points in **My progress**.

## Flashcards

The code is in `components/spaced_repetition/`.

| File | Role |
| --- | --- |
| `spaced-repetition-modal-handler.js` | The flashcard window and its state |
| `flashcard-store.js` | Reads and writes decks and cards |
| `spaced-repetition.js` | One card and its review schedule |
| `window-markup.js`, `sidebar.js`, `card-grid.js` | The parts of the window |
| `review-dialog.js`, `format-dialog.js` | Its dialogs |
| `starter-cards.js` | The cards of the first deck |
| `handlers/interaction-button-handler.js` | Import, download, copy and share |
| `utils/import-validation.js`, `anki-converter.js` | File checks and the Anki text format |

Cards belong to decks, one per chapter or created by the reader. All volumes on
the site share one library. The window holds the library in memory while it is
open, and `flashcard-store.js` holds nothing. Each write is one transaction that
touches only the cards and decks it names, so a failed write changes nothing. It
starts from the stored card and changes only the fields it is about, so two tabs do
not undo each other's work.

Before 0.4.0, the flashcard button on a quiz saved to `chapter_card_sets` in
local storage, where the window never looked. The store moves those decks into
the database the next time the library loads. What it cannot read stays there. If a
card with the same ID is already there but has another deck, text, tags or
reviews, both are kept.

After a review the reader picks one of four ratings, stored as 0, 2, 3 or 5. The
first successful review schedules the card three days later, and the second a week
later. From the third on, the interval is multiplied by the card's ease, and by
1.2 as well for a 5. The ease starts at 2.5, changes with every rating by the SM-2
formula and never drops below 1.3. A 0 lowers it by a further 0.3. A rating below
3 brings the card back the next day and starts the sequence again.

No interval is longer than 3,650 days.

The JSON download holds the decks and their schedules and can be imported again,
up to 10 MiB, 1,000 decks and 10,000 cards. A larger library still downloads, but
the import refuses it. An import shortens longer intervals to 3,650 days. The text
download works with Anki and can also be imported here. It puts all cards in one
deck and leaves out the schedules. Cards are plain text, and HTML in them is shown
as it is written. The progress
backup in **My progress** contains no flashcards.

## Answers and diagrams

Study tools assemble their `system` prompt through `buildStudySystemPrompt` (`src/shared/tutor-policy.mjs`) from `src/shared/tutor-config.mjs`, sharing SocratiQ's grounding, Socratic scaffolding, numerical accuracy, and learner-level calibration with the Focused Reader. Chat requests include up to the last six completed question-and-answer exchanges from the active conversation so follow-up questions keep context.

`components/markdown/streamdown_markdown.js` turns Markdown into sanitized HTML.
Besides math (outside code blocks) and Mermaid diagrams (with `themeCSS` locked and remote CSS blocked) it supports `{{ref:id:text:url}}`, a link to a
paragraph with a preview. After `%%%` in an answer, each line that ends in a
question mark becomes a suggested follow-up. Other lines are dropped.

An answer and its diagram are requested together only when the learner explicitly asks for a diagram or chart, and either can arrive first.
`answers/diagram.js` holds the one that is ready until the other arrives.

## Tests

```bash
npm run build:component
node --test tests/study-saved-chats.test.mjs     # saved chats
node --test tests/study-flashcard-window.test.mjs # flashcards
node --test tests/study-storage.test.mjs         # the database
node --test tests/study-quiz-storage.test.mjs    # quiz records
node --test tests/reader-study-integration.test.mjs
npm run test:local                                # every tests/*.test.mjs file
```

Set `SOCRATIQ_TEST_BROWSER=webkit` to run the storage tests in WebKit. Test files
that start with `study-` cover Study tools, and those that start with `gateway-`
cover the AI gateway.
