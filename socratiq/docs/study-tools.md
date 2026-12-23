# How Study tools work

Study tools are the chat, quizzes, flashcards, quiz statistics and knowledge
graph that open beside a chapter. The source is in `src_shadow/js/`. The build
turns it into one file, `study.js`.

## Startup

The reader loads `study.js` when someone opens **Study tools** or downloads a
reading report (`src_reader/study.js`). On `mlsysbook.ai` it asks for the
archived copy with its own version first, so a tab that stays open during a
release still gets a matching pair. Elsewhere it loads the file beside
`reader.js`. If the versions differ, the reader reports an error instead of
opening Study tools.

`src_shadow/js/index.js` then sets `window.SocratiqStudy`:

| Member | What it does |
| --- | --- |
| `open()` | Starts Study tools the first time, then shows them |
| `close()` | Hides them and returns to the reader |
| `reportPDF()` | Makes a reading report without starting the chat or its database |
| `version` | Must equal the reader's version |

The interface lives in a shadow root, so book styles do not affect it. The parts
talk through window events. The main one is `aiActionCompleted`, which asks
`index.js` to answer a question, make a quiz or draw a diagram.

`npm run dev` serves Study tools without the reader. In that mode the page
address (`?socratiq=true`) or a cookie turns them on.

## Database

Study tools keep their records in the IndexedDB database `socratiqDB`. The stores
are listed in `src_shadow/configs/database_schema.js` and opened by
`src_shadow/js/libs/utils/indexDb.js`. Missing stores are added when the database
opens. Readers already have data in these stores, so never rename a store or
change its key.

## Saved chats

`libs/utils/save_chats.js` saves the messages on screen as one record per chat.
It remembers which chat is open and always saves to that one. Three rules keep
chats from overwriting each other or coming back after they are deleted:

- Switching to another chat saves the open one first.
- Deleting a chat also clears it from the screen, so a late answer cannot save it
  again.
- Opening a chat waits for running deletions and checks again if a new one starts.

Two tabs with the same chat open still overwrite each other. The last save wins.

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
chapter is complete. Only a passed cumulative quiz does.

These results are separate from the self-checks and points in **My progress**.

## Flashcards

The code is in `components/spaced_repetition/`.

| File | Role |
| --- | --- |
| `spaced-repetition-modal-handler.js` | The flashcard window |
| `spaced-repetition.js` | One card and its review schedule |
| `handlers/spaced-repetition-indexdb.js` | Storage in use |
| `handlers/storage-handler.js` | Base class, and the fallback in local storage |
| `handlers/interaction-button-handler.js` | Import, download, copy and share |
| `utils/import-validation.js`, `anki-converter.js` | File checks and the Anki text format |

Cards belong to decks, one per chapter or created by the reader. All volumes on
the site share one library. The IndexedDB class keeps the method names of its
base class, so `saveToLocalStorage` writes to IndexedDB there.

Study tools do not start if the database cannot open. Once they are running, two
paths still write cards to local storage:

- The flashcard button on a quiz always does. It fails if local storage has no
  `current_chapter`, even if a deck is selected in IndexedDB.
- The flashcard window does if its IndexedDB storage class fails to start.

Both downloads read only IndexedDB, so look in both places when cards seem to be
missing.

A save in IndexedDB replaces each deck it is given and leaves the others alone. It
runs in one transaction, so a failed save changes nothing. In local storage, a
save of several decks replaces the whole library.

After a review the reader picks one of four ratings, stored as 0, 2, 3 or 5. The
first successful review schedules the card three days later, and the second a week
later. From the third on, the interval is multiplied by the card's ease, and by
1.2 as well for a 5. The ease starts at 2.5, changes with every rating by the SM-2
formula and never drops below 1.3. A 0 lowers it by a further 0.3. A rating below
3 brings the card back the next day and starts the sequence again.

The JSON download holds the decks and their schedules and can be imported again,
up to 10 MiB, 1,000 decks and 10,000 cards. A larger library still downloads, but
the import refuses it. It also refuses a card with an interval over 365,000
days, which eleven ratings of 5 in a row produce. The text download works
with Anki and can also be imported here. It puts all cards in one deck, leaves out
the schedules, and the import skips a line that starts with an unquoted `#`. The progress
backup in **My progress** contains no flashcards.

## Answers and diagrams

`components/markdown/streamdown_markdown.js` turns Markdown into sanitized HTML.
Besides math and Mermaid diagrams it supports `{{ref:id:text:url}}`, a link to a
paragraph with a preview. After `%%%` in an answer, each line that ends in a
question mark becomes a suggested follow-up. Other lines are dropped.

An answer and its diagram are requested together, and either can arrive first.
The comments in `handleQueryActionStream` in `index.js` explain how they are
joined.

## Tests

```bash
npm run build:component
node --test tests/study-storage.test.mjs         # saved chats and flashcards
node --test tests/study-quiz-storage.test.mjs    # quiz records
node --test tests/reader-study-integration.test.mjs
npm run test:local                                # every tests/*.test.mjs file
```

Set `SOCRATIQ_TEST_BROWSER=webkit` to run the storage tests in WebKit. Test files
that start with `study-` cover Study tools, and those that start with `gateway-`
cover the AI gateway.
