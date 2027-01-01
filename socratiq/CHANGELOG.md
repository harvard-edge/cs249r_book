# SocratiQ browser changes

## Version numbers

SocratiQ stays below 1.0 until it has been used in courses and its saved data
and book markup are stable. Three unversioned builds reached readers before
version numbers began: the original widget (0.1), the reader and Study tools
of November 6, 2026 (0.2), and the build of November 24, 2026 (0.3). Those
numbers are labels for this history only. The first versioned release is 0.4.0.
The first live release archives the November 24 build for recovery as `0.0.0`.

The preview site briefly showed builds numbered 1.1.0 through 1.5.0. None was
published to mlsysbook.ai. 0.4.0 replaces them, and their notes are kept at the
end of this file.

## 0.4.0 — release candidate

Compared with the build of November 24, 2026:

### Reading progress

- Mark sections as read, return to a bookmark and follow a checklist for each chapter. The chapter's progress bar is one thin row under the title. **My progress** shows the whole volume, the next assignment and what to review.
- Answer the book's self-checks and see the explanation. Sections without a self-check offer an ungraded recall prompt.
- Come back to missed questions on a later day. **Review later** saves a reminder without giving credit.
- Earn points, streaks and badges for reading and practice. Compare weekly points with friends by exchanging codes, without an account.
- Share a badge as a picture with a public link. Nothing is posted automatically.
- Download a backup of your progress and restore it in another browser. Some browsers can also save updates to a private folder.
- Stop reminding readers about a section that has left the book once they open its chapter. Their credit stays.

### Plans and reports

- Choose the chapters for a course, add due dates and share the plan as a file.
- Download or print a report for one chapter or one volume, or for the assigned chapters only. Reports are self-reported, unsigned and made in the browser.
- Keep a separate plan and profile for each volume.

### Guides

- Search **Guides** for help with a feature. **Show me** points to its button without pressing it.

### Personal AI models

- Offer current models for personal keys: Gemini 3.5 Flash-Lite and 3.8 Flash, Claude Sonnet 5.6 and Haiku 5.5, GPT-6 Luna, gpt-oss on Groq, and DeepSeek and GLM models on Atlas Cloud. The earlier built-in names have been retired or will be soon.
- Move an older saved setting that names a retired built-in model to its replacement when it uses the provider's own address. Models on Ollama or a custom address keep their names, a free model is never replaced by a paid one, and a retired name you enter again stays.
- Change the provider or address in Study Tools without losing your current service. The change takes effect once you enter a key or choose a local service. Until then, requests, saved settings and the reader keep what you had, and closing settings or choosing the old provider again brings it back.
- Send a key only to the provider and address it was entered for. A new provider or address in Study Tools starts with an empty key field, and the reader keeps an address set in Study Tools when you change the model or key. The reader shows the host of that address above the key field. If another tab has removed that key or changed the address, the reader asks for it again before sending anything.
- Never send a question to the free shared model while your personal model is on. If its key is missing, as in a new tab after a session-only key, the reader and Study Tools stop and ask you to enter the key or switch back. If this browser's saved settings are damaged or blocked, a new tab cannot know your choice and uses the shared model. Study Tools that are already open follow a personal model you connect or turn off in another tab, unless their tab has its own. A personal service without a key now works only on your own computer.
- The reader sends no key to a server on your own computer, as before. If your local server needs one, use Study Tools.
- Stop keeping a second copy of a remembered key in the older Study Tools settings. A copy saved by an earlier version goes away the next time you save your personal AI settings. Connecting a service for one session in the reader does not erase a key that another tab remembers while the reader is open. A tab whose chosen service has no key uses the complete service another tab has remembered, if there is one.
- In Study Tools, turning off your personal model or erasing its key removes the key from both the current tab and this browser's saved settings. Saving an unrelated setting no longer brings back a key you cleared in another tab, and changing the model leaves a newer key from another tab in place.
- Ask the built-in Gemini, Claude and GPT models for little or no thinking. In the reader, and for Claude in Study Tools, allow extra output for models that still think, so answers are less likely to be cut short.
- Report an answer from a personal provider as incomplete when it is cut off, declined, interrupted or ended by an error. Study Tools previously showed some of these as complete. It now keeps the partial text of a chat answer or progress report with a note instead of reporting a network error. Copied and saved text carries the same note. It also no longer repeats a quiz request that was declined or cut off. A quiz request that fails for another reason is repeated only at the same service.
- Repeat a rate-limited question automatically only with the service that was busy. If you connect, change or turn off a personal model while the reader waits, press Retry to ask the current one.
- Keep Ollama working in Study Tools after the page reloads.
- Mark an Ollama answer as incomplete when part of it arrived damaged.
- Say so when your key could not be erased from this browser, instead of reporting that it is gone.
- Send your last progress evaluation only to the AI service that wrote it.

### Study chat

- Show your question above each answer in a box you can edit and send again. Recent preview builds showed its HTML code instead. HTML inside an AI answer still appears as plain text.
- Save new answers and edits in the chat you have open. After you reopened a saved chat, they could replace a different one. An answer you just received is also kept when you switch chats right away.
- Clear a chat from the screen when you delete it, so a late answer or diagram cannot save it again. "Reset SocratiQ" right after an answer no longer brings that chat back.
- Wait for an answer to finish before you resend its edited question. Your edit stays while the answer arrives.
- Keep the messages of both tabs when the same chat is open in two. The second tab saves its version as a new chat.
- Keep the part of an answer that has arrived when you leave a chat before it is finished, with a note that says so.
- Keep the text that has arrived when the connection breaks during an answer, with a note. It used to be replaced by passages from the page.
- Leave the open chat alone when a quiz, report or answer for an earlier chat finishes late.
- Never delete a newer chat from a list that another tab has made out of date.
- Keep a chat on screen, and say so, when it cannot be saved before you open another one or start a new one. The chat you chose last is always the one that opens.
- List saved chats under a readable title, and show no chats when none matches a search.
- Scroll to the passage when a source link opens another page.
- Press Enter to confirm Japanese, Chinese or Korean characters without sending an unfinished question.
- Copy and download the answer on screen, never the one before it, and attach a diagram to an answer when you ask for one by editing the question.

### Quizzes and flashcards

- Reject quizzes that cannot be graded, and use one grade for the result, the statistics and the report.
- Count a quiz as cumulative only if it covers the whole page, whatever its title says.
- Make a short quiz from the page when the AI service is unavailable.
- Keep quiz results separate for each volume, and keep flashcard decks when you import cards or change pages.
- Save a card from a quiz to the selected deck. Such cards used to be stored where the flashcard window could not find them. It now recovers them.
- Save each rating, edit, move and deletion of a flashcard as you make it. If one cannot be saved, the window says so and shows the card as it was. Two tabs no longer undo each other's ratings and edits.
- Load flashcards from earlier versions that have unusual fields, keep their tags in a separate place or store deck numbers as text.
- Keep `<`, `>` and `&` as typed in flashcard text files. Cards that start with `#` are no longer skipped in comma-separated files.
- Schedule reviews at most ten years ahead, so a well-known card no longer makes a downloaded library impossible to import. Import cards whose text begins with `#`.

### Removed

- The setting **Push content when menu opens** and the separate tour of the Study tools panel. The reader's own tour and **Guides** remain.

### Releases

- Publish the reader and Study tools together as one version, separately from the book, with a preview and a rollback.

Nothing needs an account, and nothing syncs between devices. Download a backup
before you clear site data.

## Preview history

These notes describe builds that appeared only on the preview site, from newest to
oldest. Where they differ from the 0.4.0 notes, 0.4.0 is correct. For example,
build 1.4.0 had a report for all books, and 0.4.0 reports cover one volume.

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
