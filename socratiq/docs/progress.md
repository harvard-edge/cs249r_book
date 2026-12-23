# Reading progress, practice and reports

What the reader records, how it earns credit, and what each report contains.
The [maintenance guide](maintaining.md) explains the code behind it.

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
later**. **Review later** sets a reminder and earns no practice credit.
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
volume or series. It does not need the check marks or stars. Reopen a previously completed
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
before replacing progress. A second copy of a volume on the same site shares
its saved progress and earns no separate credit.

## Verifying the learner flows

Run `npm run build:component`, then `npm run test:reader:browser` and
`node --test tests/ledger.test.mjs tests/league.test.mjs`. The browser
fixtures simulate learners, local calendar dates and native sharing.
They exercise navigation, review, cross-tab updates, reset, volume
isolation, accessible controls and sharing without posting externally.
They cannot establish whether students will return or learn more.
