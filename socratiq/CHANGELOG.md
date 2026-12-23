# SocratiQ browser changes

## Version numbers

SocratiQ stays below 1.0 until it has been used in courses and its saved data
and book markup are stable. Three unversioned builds reached readers before
version numbers began: the original widget (0.1), the reader and Study tools
of November 6, 2026 (0.2), and the build of November 24, 2026 (0.3). Those
numbers are labels for this history only. The first versioned release is 0.4.0.
The first live release archives the November 24 build for recovery as `0.0.0`.

The preview site briefly showed builds numbered 1.1.0 through 1.5.0. None was
published to mlsysbook.ai. Their notes appear under 0.4.0, which replaces them.

## 0.4.0 — release candidate

The preview notes below run from newest to oldest. Where they differ, the newer
note describes 0.4.0. Reports, plans and profiles now cover one volume at a
time, which replaces the all-books report and shared plan of preview build 1.4.0.

### Study chat

- Show your question above each answer in a box you can edit and send again. Recent preview builds showed its HTML code instead. HTML inside an AI answer still appears as plain text.
- Wait for an answer to finish before you resend its edited question. Your edit stays while the answer arrives.
- Press Enter to confirm Japanese, Chinese or Korean characters without sending an unfinished question.
- Copy and download the answer on screen, never the one before it, and attach a diagram to an answer when you ask for one by editing the question.

### Progress

- Stop reminding readers about a section that has left the book once they open its chapter. Their credit stays.

### Preview build 1.5.0

- Track one volume at a time. See a chapter checklist, first recorded completion dates, practice counts and the next assignment.
- Save one reading plan and profile per volume. Download a plan to share with students, preview it before saving and add optional due dates.
- Report a chapter or the current volume. Filter the volume to assigned chapters without exporting unrelated work. Earlier badges remain earned and old dates stay unknown.
- Keep previous shared plan selections available in the matching book. Load an older shared profile only by explicit choice.
- Resolve an import preview before saving or downloading a plan. If a report changes before export, review the updated preview before trying again.
- Treat malformed legacy plans as unavailable so an assigned report cannot silently include the whole volume.

### Preview build 1.4.0

- Download a self-reported reading PDF for the current chapter, a volume, all books or a selected reading plan. Preview the checklist and print it without sending a submission.
- Enter optional report details for one export or save a profile in this browser. Clear the profile independently of reading history.
- Select assigned chapters across books, save a plan locally and track earned badges in My progress. Existing marks and awards remain intact.
- Load the matching PDF library on demand. PDF export leaves the Study workspace closed.

### Preview build 1.3.0

- Open a draft on X or LinkedIn from a badge preview. The learner chooses whether to attach the PNG and publish.
- Resume work across volumes from My progress. See chapter activity in the book sidebar and follow locked badges to a useful next step.
- Keep the dashboard, drafts and guides open when another tab changes progress. Check for newer records before restoring a backup.
- Use Review later to save an ungraded reminder without earning XP, practice credit or a streak. Existing attempts remain credited because earlier records did not distinguish deferrals from misses.
- Download a backup directly, see the last request and restore on a new browser. Supported browsers can save updates to a private folder while the current page stays open. New guides explain these choices.

### Preview build 1.2.0

- Collect an illustrated badge for each completed chapter. Add a check for practice and a star for a successful later visit. Read a part, volume or the full series to collect its shield.
- Celebrate returning after a break, correcting a missed question on a later day and practicing across volumes. Combine simultaneous awards into a single announcement.
- Include chapter milestones in local progress backups. Reopen previously completed chapters to credit them. Earlier backups remain readable.
- Share an illustrated card with a public link to the relevant chapter, part, volume or series. The new chapter guide appears in Guides without restarting the tour.

### Preview build 1.1.2

- Lead shared badges with the learning activity and book title. Keep each link on the public volume because readers can earn a badge across chapters and share it later.

### Preview build 1.1.1

- Save the next chapter at the end of a reading session. Keep review and resume available together. Surface a voluntary later practice opportunity even after an immediate correction.
- Keep the selected passage action visible on phones and put returning readers at the question under the book header.
- Coordinate simultaneous progress writes, merge same-origin path aliases and prevent an old leaderboard from restoring cleared friends.
- Reject invalid Study quizzes. Use one grading result for display and storage. Generate offline exercises from source passages and verify reference matches.
- Pair the Study workspace with the reader version and preserve existing bundles before first promotion. Allow a protected rollback from the archive when development builds are unavailable.

### Preview build 1.1.0

- Adds section completion, bookmarks, self-checks, review links and an optional recall prompt across the online volumes.
- Adds streaks, illustrated badges, local share previews and a weekly friends board using manually exchanged codes.
- Adds selective progress recovery from private backups and searchable feature guides. Existing tour choices remain in effect.
- Moves focus to missed prompts and destination headings. Keeps tour controls visible at high magnification and refreshes weekly scores when a sleeping tab returns.
- Preserves previously saved records when storage fills up and identifies incomplete backups before download.
- Uses the visible section for Section Quiz and rebuilds older graph excerpts before using them in prompts.
- Counts Study submissions separately from practice days and distinguishes chapter results by volume.
- Preserves flashcard decks across imports and page changes. Separates Study quiz reports from reading completion.
- Limits passage and URL context sent to outside services and fixes Help and feedback dialogs on narrow screens.
- Packages the reader and Study tools together with a versioned manifest. Adds independent preview, publishing and rollback workflows.

The release keeps the existing ledger and resume storage keys. No account or automatic sync is required. Download a backup before clearing site data.
