# Maintaining SocratiQ

Start with [a minimal book page](embedding.md). Use the same entry point for every volume. The existing Quarto configs include the reader, which loads Study tools only on demand so someone reading a chapter can use progress without paying the cost of the full workspace.

## Directory map

All paths below start in `socratiq/`. This map groups related files and omits generated output.

```text
socratiq/
├── src/
│   ├── reader/                 In-page reader, tutor, guides and Study loader
│   │   ├── index.js            Reader entry point
│   │   └── progress/
│   │       ├── index.js        Section discovery and reading controls
│   │       ├── catalog.mjs     Volume and chapter identities
│   │       ├── storage-keys.mjs Browser keys and cross-tab event routing
│   │       ├── ledger.mjs      Reading marks, practice and completion history
│   │       ├── dashboard.js    My progress dialog
│   │       ├── overview.js     Checklist, assignment order and resume links
│   │       ├── achievements.mjs Award rules
│   │       ├── backup.js       Progress export and restore
│   │       └── reports/
│   │           ├── course.mjs  Plan file validation and encoding
│   │           ├── plan-store.mjs Per-volume storage and legacy reads
│   │           ├── plan.js     Plan editor, import preview and draft state
│   │           ├── profile.js  Optional report identity
│   │           ├── dialog.js   Report scope and export checks
│   │           ├── model.mjs   Chapter and volume summaries
│   │           └── preview.js  Screen and print views
│   ├── shared/                 Tutor config & policy, models and keys, volume, taxonomy
│   └── study/js/               On-demand Study workspace
│       └── reports/reading-pdf.js Downloadable reading document
├── cloudflare/                 Tutor gateway and gateway tests
├── scripts/                    Component packaging, deployment and preservation
├── tests/                      Unit tests, reader journeys and deployment checks
└── docs/                       Design, integration, maintenance and release guides
```

Edit the source here, then run `npm run build:component` and `npm run verify:component`.
The [build guide](../README.md#build-and-test) lists the generated book copies.
The repository's `.github/workflows/socratiq-*.yml` files control CI and deployment.
A chapter edit runs two checks: that SocratiQ's chapter list still matches the book,
and that the reader can grade the chapter's self-checks. Before a book release,
`scripts/dropped_sections.py` lists the sections whose saved reading marks would be
lost. The [release guide](releases.md#release-the-book-and-socratiq-together) shows how to run it.

## Where to put shared code

- Keep functions used by both bundles in `src/shared/`. For example, `calendar.mjs`
  represents the learner’s local day in milliseconds. The reader divides by
  `DAY_MS` for its stored day numbers. Study keeps milliseconds. Neither store
  should reinterpret historical dates when the learner travels.
- Keep progress storage names and event routing in `progress/storage-keys.mjs`.
  `progress/ledger.mjs` decides which result to keep when a learner returns to a
  question. Viewing an answer or choosing **Review later** never removes earlier
  credit. Backup validation uses the same results but checks the dates and fields
  of imported records more strictly.
- Keep Study helpers under `src/study/js/`. Quiz links and fuzzy matching share
  `utils/paragraph-id.mjs`. Preserve the IDs because saved references depend on them.
  `getThemeManager(shadowRoot)` always returns the same manager for one shadow
  root. Call its `initializeTheme()` to apply the page's theme again.
- Share functions that only compute before you share interface code. The reader and
  Study tools each remove private parts of the page, such as hidden answers and
  progress controls, from their copy before they read any text or figure from it. Keep both sets of exclusions.
  Check both bundles after moving imports. Keep optional model libraries out of
  the reader and avoid starting Study on module import.

Reader and Study import shared preferences and calibration from `src/shared/`.
They do not import one another. The reader requests a PDF through the Study loader
only on explicit export. Run `node --test tests/module-boundaries.test.mjs` to
check the import directions.

## Walk through an assignment

After building, run `npm run test:reader:browser -- reader-plan -g "instructor hands"`.
The fixture serves a short chapter. The test uses separate browser contexts so that only
the downloaded plan crosses from instructor to learner.

1. Select Model Serving, set a deadline, save the plan and download it.
2. In a fresh phone-sized context, import the file. Before accepting it, verify that
   **Save plan** and **Download plan** are disabled. Canceling must preserve any draft.
3. Use the plan, save it and follow **Next assignment**. Mark each section as read.
   Reload before checking the assigned chapter count.
4. Open **Reading report**, select **This volume**, check the assigned-only preview
   and download the PDF with a sample name. The instructor's storage must remain unchanged.
5. For the separate conflict tests, change the plan in another tab while the report
   is open. If the preview is stale, printing and downloading must pause for review.
   An unavailable plan must never silently widen the export to the entire book.

Use `npm run test:reader:browser -- reader-plan reader-report reader-completion` for
the full set of import, conflict, export and completion cases. The handoff test checks
the PDF header. The report tests inspect content and privacy separately.

## Follow a section through the system

1. `src/reader/progress/index.js` discovers anchored chapter sections. A bookmark tracks position. An explicit mark records completion because a reader can scroll past material while looking for a reference.
2. `checkpoints.js` adapts the book’s quiz markup. Keep the authored answer accessible and record an attempt separately from opening an explanation. For a section without a quiz, ask for unaided recall and a self-assessment.
3. `ledger.mjs` records local activity and derives points, review links and streaks. The first tracked section stores a chapter completion record with independent practice and revisit flags. Only the mounted chapter knows which sections are required. On opening an older chapter, check its saved marks against that list before awarding completion. Preserve existing completions when readers unmark sections for review. A rule change can affect existing learners, so test previously earned awards before changing thresholds.
4. `dashboard.js` presents the next task, awards, optional weekly comparison and recovery controls. `league.js` handles score codes. Anyone can edit local records. Keep these features out of grading and attendance.
5. `backup.js` exports versioned activity and bookmarks. It validates the file, rebases chapter paths under the current book prefix and previews replacement before writing. Close other book tabs first. The stale-data check and attempted rollback reduce risk, but local storage cannot guarantee atomic writes across tabs. Keep the previous download until the restored records have been checked.

`auto-backup.js` keeps a file handle in memory only for the active page. It writes a new file in a folder the learner chooses, coalesces follow-up writes, and stops on conflicting changes or incomplete snapshots. Test folder cancellation, external edits, a write in another tab and navigation during a pending save. A manual download timestamp records a request. Never present it as proof the learner retained the file.

The ledger records when each chapter was completed (its stamp) and when a missed question was later answered correctly (a correction). A tab still running an older version can save the ledger without these fields. Two small copies restore them, but only where the reading history still matches. `socratiq_awards_v1:volN` holds chapter awards and corrections. `socratiq_completions_v1:volN` holds completion dates. Neither creates a section or an answer. Reset and restore replace both along with the ledger. If storage is tight, saving the ledger takes priority. Clearing site data removes the copies too. Keep a downloaded backup outside browser storage.

`collection.mjs` combines volume records with the trusted chapter and part list in `catalog.mjs`. Use `newlyEarned` to find the badges that a learner action has just earned or upgraded, so that only those are celebrated. On reload, restore or a change in another tab, update the baseline without replaying celebrations. `enamel.js` renders the same artwork for the dashboard and share card. Only trusted catalog metadata and public URLs may enter a shared caption.

`overview.js` and `sidebar.js` use catalog paths to connect records to the book.

**Review later** has its own rules. The outcome is called `deferred`:

- Treat a deferred question as pending work. Alone, it adds nothing to practice totals, XP or awards. Keep earlier attempts.
- Read and write records through `parseLedger` and `serializeLedger`. In the browser they store `reviewed` or `practice`, which older versions know, plus a `reviewLater` flag. A tab running an older version can then still save. Such a tab can drop the flag.
- Backups contain `deferred` itself, so restore them with the current reader, not an older version.

When another tab changes the records, refresh the open dashboard without losing unfinished forms or closing a guide. Check again for changed data before a restore.

The [learning design](learning-design.md) explains why practice, feedback and returning to a miss matter and which assumptions still need testing.

## Data boundaries

| Data | Scope and rationale |
| --- | --- |
| Ledger and resume | Local storage by origin and volume. Preserve chapter paths and section anchors across edits. Changing question text can change a question’s identity. Test migrations with old downloads. |
| Weekly board | Local snapshots exchanged by choice. Excluded from backups to keep other people's aliases out of a learner's file. |
| Guide state | Browser-wide for this origin so switching volumes does not repeat orientation. Loss of site data resets it. |
| Study tools | Separate browser records including a shared flashcard library. Keep deck identity stable across chapters and export cards separately. |
| Tutor | Passage discussions in the reader are temporary. AI actions send context and preferences to a service. Keep secrets, queries, hidden answers and progress controls out of passage capture. See [service boundaries](../README.md#data-and-service-boundaries). |

Backups are plain text. Never ask for an unredacted learner file in a public report. Treat every imported field as untrusted. Support the old schema or reject the file before a write. A package version bump alone does not migrate stored data.

## Ship a feature with help

- Add a stable key in the `topics` registry in [guides.js](../src/reader/guides.js). Supply group, title, task instructions and an optional selector for a visible control in the current workspace. Describe what is saved or transmitted. A missing target leaves the instructions usable.
- Do not change the `original` set in `guides.js`, which lists the first topics. New keys automatically receive **New** inside Guides until opened or dismissed. Keep the same key for wording changes. Do not reset the tour flag or open a dialog on upgrade.
- Check the learner page linked from the [README](../README.md). Exercise search, keyboard focus, Escape, a narrow viewport and reopening after reload in `tests/reader-guides.spec.mjs`. A highlight must never submit a request.
## Add a chapter, award or volume

- For a chapter, update `catalog.mjs` in sidebar order. Keep the chapter directory ID and public path stable. Chapters outside a part still count toward the volume. Add the matching illustration to the volume's `motifsN.js` and check the catalog against the HTML book configuration with `node --test tests/catalog.test.mjs`.
- For a habit award, such as a streak, document its trigger and the evidence the ledger retains. Add a symbol in `enamel.js` and a public caption in `badge.js`. Keep names and links in trusted code. Never construct a public link from a bookmark, an imported title or the current query string.
- Test award thresholds, repeated actions, simultaneous unlocks, later rechecks, backup and restore. Inspect the dashboard icon and downloaded card at phone size. Test the chapter with both structured questions and recall alone.
- For a new volume, register its title, numeral and web color in `catalog.mjs`, add its motif map in `enamel.js` and in `tests/catalog.test.mjs`, follow the embedding contract, add the volume to `EMBEDS` in `scripts/deploy_component.py`, and extend `tests/reader-volume.spec.mjs`. To find the other lists, run `git grep -nE 'vol4|vol\[1-4\]' -- socratiq .github/workflows` from the repository root. Check bookmarks, reset, isolation and return links. No fork of the reader is needed.

## Check changes

Run the [build and tests](../README.md#build-and-test) from a fresh install. During iteration use `npm run build:component` and `npm run test:progress`. Check the generated scripts match their sources. Keep source edits here and use the workflows in the [release guide](releases.md) to publish.

Browser fixtures simulate learners. Review a rendered chapter with keyboard, touch, light and dark themes. Exercise the storage-disabled path and an export, clear and restore cycle in a disposable profile. Test native sharing on a device before relying on it. A local deployment rehearsal cannot establish GitHub permissions, live service availability or CDN behavior.

## Compatibility and failure cases

- **Changed questions.** When the reader encounters structured questions again, it compares current keys with missed questions in the same section. An obsolete miss becomes inactive in the review queue. Its attempt and date still count. The old question becomes reviewable if its key returns. A legacy page without keys cannot establish that a question was removed. It offers recall and preserves the authored answer link.
- **Removed sections.** Opening a chapter sets aside practice saved for sections that are no longer on that page, so other pages stop linking to it. Reading marks, attempts and dates stay. The practice returns if the section does. Until the reader opens that chapter, the old reminder stays and its link opens the chapter.
- **Returning to practice.** The reader keeps the existing fragment link and focuses the first missed prompt after the page loads. It saves the result without the selected choice. A learner can retry from that prompt. Chapter links move keyboard focus to the heading. If a reader marks sections out of order, the link to the next chapter appears at whichever section completes the chapter.
- **Calendar changes.** Streaks follow local calendar dates. Recheck the dashboard at midnight and when a suspended tab returns. Keep the alias when a new weekly board starts, and discard previous-week snapshots. Study counts each submitted quiz separately. A run of perfect quizzes can occur within one day.
- **Incomplete storage.** A damaged ledger stops new writes to that ledger. A quota failure may still allow reading earlier records. A partial export identifies skipped volumes and asks for confirmation. Keep any earlier backups until the replacement has been checked. Never assume that a page-only change reached disk.
- **Study excerpts.** The knowledge graph cache has its own `excerptVersion`, set in `src/study/js/libs/utils/tocExtractor.js`. Older page headings can still match title-only quiz scores locally. Old excerpts stay out of AI requests until a visit rebuilds them. Section Quiz uses visible text from the section nearest the center of the viewport. A request with too little material should fail with guidance instead of including the entire page.

The browser release, progress backup, graph excerpt cache and book build have separate versions because their compatibility requirements differ. Rehearse upgrades using old records and the deployed HTML before shipping a new browser package.

## Maintaining local reading reports

The code for reading reports is in `src/reader/progress/reports/`. Keep what learners type about themselves separate from what the reader records.

- `model.mjs` turns the open chapter's checklist, or a selection of chapters, into plain rows. Use live section titles for a chapter. Volume summaries use only this book’s chapter stamps and saved activity. Filter chapter rows before computing totals. A missing or damaged selection must never silently expand an assigned report. Missing storage yields unavailable totals. Never infer an unread chapter from a failed read, or a completion date from a badge.
- `course.mjs` validates the versioned plan exchange file against the current catalog. Export only the course title, volume, chapter paths and date-only deadlines. Keep assignment selection independent of earned badges. Never auto-save an imported plan.
- `plan-store.mjs` and `profile.js` store explicit saves in `socratiq_reading_plan_v2:<volume>` and `socratiq_report_profile_v2:<volume>`. Both stay outside activity backups. A plan saved by an older version covers all volumes. The reader shows the part for this volume until the first save, which may be an empty plan. A report profile that an older version saved for all volumes is loaded only when the reader asks for it. Keep conflict checks inside the progress lock.
- `ledger.mjs` records the device-local first completion day on a deliberate final mark. Opening a chapter, restoring marks or upgrading practice must never invent a date. The copy in `socratiq_completions_v1:volN` restores a date only when the reading history matches. Test old tabs, resets, alias collisions, quota failures and time-zone changes.
- `dialog.js` owns the dashboard entry, dialog lifecycle and download. Keep the dialog outside the manuscript and excluded from tutor context. Discard stale asynchronous downloads when fields or progress change. `preview.js` supplies the visible checklist and the isolated print view.
- `src/study/js/reports/reading-pdf.js` ships through the existing Study bundle so the lightweight reader stays independent of jsPDF. The version-checked loader must leave chat and its databases uninitialized. Text in Western European characters can be selected in the PDF. The browser draws lines in other scripts as images, so they cannot be selected. Use Print for a system-font alternative. Test long names, non-Latin text, page breaks, absence of hidden URLs or answer metadata, and loading Study after exporting.

Run the report unit tests with `node --test tests/course.test.mjs tests/report*.test.mjs`. After building the component, exercise `reader-overview`, `reader-completion`, `reader-report` and `reader-plan` through the progress browser suite. Inspect actual PDF pages with a PDF renderer before release.
