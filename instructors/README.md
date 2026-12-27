<div align="center">
  <h1>🗺️ MLSysBook Instructor Hub</h1>
</div>

<!-- EARLY-RELEASE-CALLOUT:START -->
> [!NOTE]
> **📌 Early release (2026)**
>
> This instructor site shipped with the **2026** MLSysBook refresh and is **actively iterated**: syllabi, rubrics, layouts, and diagrams (including SVGs) will keep improving as we teach from it.
>
> **Feedback** — [GitHub issues](https://github.com/harvard-edge/cs249r_book/issues) or pull requests.
<!-- EARLY-RELEASE-CALLOUT:END -->

---

## 📖 What This Is

The Instructor Hub is the instructor-facing companion site for the [Machine Learning Systems textbook](https://mlsysbook.ai). It holds the syllabi, shared materials, and teaching guidance for every course built on the book. Course descriptions and community offerings live in the separate [course catalog](https://mlsysbook.ai/courses/) (`../courses/`).

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="20%">Area</th>
      <th align="left" width="80%">What you get</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="15%" align="center"><b>📅 Syllabi</b></td>
      <td><b>One-page syllabi</b> for every course: introductory, scaling, TinyML, Edge AI, Physical AI, and Agentic AI.</td>
    </tr>
    <tr>
      <td width="15%" align="center"><b>🧭 Course planner</b></td>
      <td><b>A week-by-week plan for your own term.</b> Choose the chapters, see what a cut leaves out, and download the syllabus, reading list, schedule, calendar, and links to every slide deck.</td>
    </tr>
  </tbody>
</table>

---

## 🛠️ Building Locally

<kbd>cd instructors/</kbd>
<kbd>quarto preview</kbd>

Requires [Quarto](https://quarto.org/) 1.4+.

---

## 📂 File Structure

```text
instructors/
├── _quarto.yml              # Site configuration
├── index.qmd                # Hub page: one kit per course
├── foundations-syllabus.qmd # Introduction course syllabus
├── scale-syllabus.qmd       # Scaling course syllabus
├── tinyml-syllabus.qmd      # TinyML course syllabus
├── edge-ai-syllabus.qmd     # Edge AI reading list
├── agentic-syllabus.qmd     # Agentic AI reading list
├── course-planner.qmd       # Course planner page (data written by tools/course_planner.py)
├── assets/course-planner.js # The planner itself: plan, schedule, downloads
├── assets/planner/          # Generated: one data file per released volume, and index.json
├── volN-map.qmd            # Volume maps, one per volume (list written by tools/volume_maps.py)
├── volN-questions.qmd      # A road map of each volume, and the questions it, its chapters, and its sections answer (written by tools/contracts.py)
├── vol4/                    # Physical AI syllabus (index.qmd) and forwarding stub
├── tools/                   # Generators for the volume maps, the question pages, and the course planner data
├── styles.css               # Styles for the volume maps, the question pages, and the course planner
└── assets/                  # Styles and images
```

---

## 🧭 Maintaining the course planner

The planner page holds no course content of its own. A generator reads the book,
the slide outlines, and the syllabus pages, and writes the data files in
`assets/planner/`. The page's script reads those files, builds the schedule, and
writes the downloads in the browser.

```text
book chapters, concept files ─┐
slide decks and outlines      ├─▶ tools/course_planner.py ─▶ assets/planner/*.json ─▶ assets/course-planner.js ─▶ the page and its downloads
syllabus pages ───────────────┘
```

**After any change to a source, run these three commands**, then commit the
changed files in `assets/planner/` together with the source. Never edit a file
in `assets/planner/` by hand.

```bash
python3 instructors/tools/course_planner.py            # rewrite the data files
python3 instructors/tools/course_planner.py --explain  # print what was read, to check by eye
node instructors/tools/course_planner_check.js         # run the page's own script on the data
```

The pre-commit hook and CI run the first command with `--check` (which fails if
a data file is out of date instead of rewriting it) and then the third. The
generator's checks catch a source that does not fit the rules below. They cannot
tell whether a plan is the one you meant, so after editing a syllabus table or a
section slide's reading, compare the plans, papers, and readings that `--explain` prints
with what you wrote.

A failure names the file to fix and what it expected. To see one plan the way an
instructor would, without a browser:
`node instructors/tools/course_planner_check.js --show --vol vol1 --preset quarter --out /tmp/plan`
(the options are listed at the top of that file).

### What an instructor gets

An instructor sets the term (weeks, meeting days, minutes per class, and
optionally the first day and any weeks or single classes without lectures, such as a break or a midterm), starts from one of the
syllabus plans, and chooses for each chapter whether it is taught, assigned as
reading, or skipped. The page then shows how many weeks the choices use, which
ideas a cut leaves out, and the course week by week. The plan stays in the
instructor's browser and can be shared as a link. The download is a folder:

| File | What it holds |
|:---|:---|
| `syllabus.md` | The plan week by week: classes, readings, goals, materials, and the ideas the plan leaves out |
| `schedule.csv` | One row per lecture, reading-only chapter, open class, and class or week set aside without lectures |
| `reading-list.md` | What students read before and after each class |
| `calendar.ics` | One all-day event per lecture and per named class set aside, when the first day of term is set |
| `materials.html`, `get-materials.sh`, `get-materials.ps1` | Links to every deck, notes file, and study sheet, and scripts that fetch them into one folder per week |
| `assistant-brief.md`, `plan.txt` | The plan as a brief for further drafting, and the link that reopens it |

### The question pages

The `volN-questions.qmd` pages come from the contracts in the chapters
(`docs/CONTRACT_BLOCKS.md`). After a contract, a chapter or section title, or
`books/config/volume-questions.yml` changes, run
`python3 instructors/tools/contracts.py` and commit the pages with the change.
A commit hook and the validate workflow stop when a page is out of date.

The lines between the parts of the road map are the `Next` entries of
`volume-questions.yml`. When a volume gains, loses, or renames a part, the generator
stops and names the parts that need a line.

### What changes by itself, and what needs an edit

| When this changes | Do this |
|:---|:---|
| A chapter's title, subtitle, or Purpose question | Run the commands. |
| A slide deck's goals or length, or the "Read:" line of a section slide | Run the commands. |
| A chapter gains or loses a slide deck | Follow the slides rules for naming the deck folder and its `.tex` file (the lecture registry, `slides/tools/lectures.py`, finds decks by them), then run the commands. If a starting plan no longer fits its term, the check says which table to change. |
| A chapter's sections are added, removed, or moved | Run `python3 slides/tools/booksections.py`, then the commands. The numbers follow by themselves. If a section a slide names is gone, the tool lists the slides to edit. |
| A concept is renamed in a chapter's `*_concepts.yml` | Run the commands. The generator lists every `touches` line that still uses the old name. |
| A week of a syllabus table, or a suggested paper | Edit the syllabus page, then run the commands. |
| A new plan, such as a summer term | Add a table to the syllabus page under a heading like `### Summer (6 weeks)`, then run the commands. The page offers it with no other edit. |
| The recommended classes per week or minutes per class | Edit the Format row of the syllabus page, then run the commands. |
| A volume is released | First bring its syllabus page in line with the rules below: today the Format rows of Volumes III and IV do not state lectures per week, so the generator stops on them. Then remove the volume from `UNRELEASED` in `tools/volume_maps.py`, and run the commands and `python3 instructors/tools/volume_maps.py` (the volume maps mark releases too). Take the volume's map and question pages off the list of files that `.github/workflows/instructors-publish-live.yml` removes, and take its links out of the `unreleased` markers. `SYLLABUS` in `tools/course_planner.py` names each volume's page. |
| A chapter is added, removed, or moved | Run the commands. Plan links that instructors saved before the change reopen with their term settings and a notice asking them to choose the chapters again. |

### What a syllabus page must look like

The generator reads four things from a syllabus page and stops with a message if
one is missing or does not fit.

1. The `title:` line names the course.
2. The Format row says how often the class meets, in the words "with two
   75-minute lectures per week" (a count from one to five, then 30 to 240 minutes).
3. The section with the anchor `{#schedule}` holds one table per plan, each under
   a heading that ends with its length, such as `### Quarter (10 weeks)`. The
   Week column holds a number alone (not "Week 4"), counts 1, 2, 3 with no gap,
   and the number of rows equals the number in the heading, written with a
   lower-case "weeks" and nothing after the bracket. No other `###` heading may
   sit in that section, and no blank line may split a table. Every row has as
   many cells as the header. The last column links each chapter taught that week as
   `[Ch 4](https://mlsysbook.ai/slides/vol1.html#ch-04)`, on the volume's own
   slides page. Chapters appear in book order, each once. A chapter no row links is assigned as reading.
4. The section with the anchor `{#papers}` is optional. Its table gives a week of
   the first plan table in every row, and its last column, headed Paper, is the
   paper. A table with a Paper column anywhere else on the page stops the generator.

How a table row becomes chapter choices: a week with one chapter gives that
chapter all of its lectures. A week shared by several chapters gives each one
lecture. A week that names more chapters than it has classes keeps the last
chapter and as many of the first as there are other classes, and assigns the ones
between as reading; `--explain` lists them. `week_choices()` in
`tools/course_planner.py` is that rule, and `WEEK_EXAMPLES` below it gives the
answers the tool checks on every run. A chapter named in a row's Topic
column but not linked in its Slides column is also a reading, so check those two
columns against each other.

### How a section slide's reading becomes a recommended reading

Each part of a deck opens with a section slide, `\mlsysdivider{question}{reading}`,
which shows students a "Read:" line. The planner recommends the same sections, at
the level of a numbered section (10.4.3 becomes 10.4).

- The reading names sections by label, with `\bookref{label}` and `\booksec{label}`. The numbers come from the chapters.
- `\bookref{a} to \booksec{b}` is a range and includes the sections between.
- Boxes, equations, and papers may stand beside them and are not sections.
- A label the book does not have stops the generator.

`READ_EXAMPLES` in `tools/course_planner.py` lists the forms with their answers,
and the tool checks them on every run. When a deck's section slides name no
section of its own chapter, the planner assigns the whole chapter, and
`--explain` says so. The `read:` lines in `lecture_map.yml` are planning notes;
the planner does not use them.

### How the schedule is built

The rule is in one function, `schedule()` in `assets/course-planner.js`, with the
steps listed above it: classes per week from the meeting days, lectures per
class from the class length, chapters in book order, a new week for each chapter
unless it is set to share one, and the weeks and classes set aside left empty.
`tools/course_planner_check.js` loads that same file, so there is no second copy
of the rule to keep in step.

The script keeps two things, `book` (a volume's data file) and `plan` (the
instructor's choices), and derives the rest. To change what the page shows,
edit the `draw…` functions. To change a downloaded file, edit the function that
writes it (`scheduleCsv`, `syllabusText`, `readingList`, `calendarIcs`,
`fetchScript`); each takes the schedule. When you add a rule an instructor would
rely on, add a case for it under "cases" in `tools/course_planner_check.js`.
The limits on weeks and minutes are `LIMITS` in both the generator and the
script; the check fails if they differ.

### Before a change to the planner ships

The checks cover the rules listed in them. They do not prove the page still makes
sense to someone who has never seen it, so a change to what an instructor sees
or downloads also gets these three looks:

1. **Try it as an instructor would, with a term that is not the default.** Three
   shapes cover most of what goes wrong: a semester of two classes a week with a
   break; a quarter of three short classes a week; one long class a week. Set
   the term, cut a chapter or two, download the folder, and open every file.
   Hand `syllabus.md` and `reading-list.md` to someone who has not seen the page
   and ask what they would do with them.
2. **Look at it on a phone and in dark mode.** Nothing may scroll sideways, and
   the controls must stay large enough to tap.
3. **Break the rule you changed, on purpose, and run the check.** If the check
   still passes, it does not cover the rule yet; add a case until it fails, then
   undo the break.

### Known limits

- A lecture cannot be moved out of book order. An instructor sets aside whole weeks (`9`) or single classes (`5.2`, the second class week 5 has) and may name them; the schedule carries on with the next class. A class is counted within its week, not given as a date, so the plan works before the first day of term is known.
- Every deck of a volume must be written for the same length. The generator stops if one differs.
- Volume IV's syllabus describes a seminar and a lab, not lectures per week. The generator will stop on its Format row when the volume is released; decide then how the planner should treat it.

---

## 🎨 Style Conventions

This site uses the shared ecosystem theme (`shared/styles/style-site.scss` and
`shared/styles/dark-mode-site.scss`), the same as the main site and the course
pages. Do not add site-specific styles; change the shared theme instead so every
page keeps one layout.

---

## Contributors

Thanks to these wonderful people who have helped build the Instructor Site!

**Legend:** 🪲 Bug Hunter · ⚡ Code Warrior · 📚 Documentation Hero · 🎨 Design Artist · 🧠 Idea Generator · 🔎 Code Reviewer · 🧪 Test Engineer · 🛠️ Tool Builder

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table width="100%" style="width:100%">
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/profvjreddi"><img src="https://avatars.githubusercontent.com/profvjreddi?v=4?s=80" width="80px;" alt="Vijay Janapa Reddi"/><br /><sub><b>Vijay Janapa Reddi</b></sub></a><br />🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/farhan523"><img src="https://avatars.githubusercontent.com/u/62025759?v=4?v=4?s=80" width="80px;" alt="Farhan Asghar"/><br /><sub><b>Farhan Asghar</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Shashank-Tripathi-07"><img src="https://avatars.githubusercontent.com/u/178375647?v=4?v=4?s=80" width="80px;" alt="Rocky"/><br /><sub><b>Rocky</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🔎</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/coyaSONG"><img src="https://avatars.githubusercontent.com/u/66289470?v=4?v=4?s=80" width="80px;" alt="coyaSONG"/><br /><sub><b>coyaSONG</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

**Recognize a contributor:** Comment on any issue or PR:
```text
@all-contributors please add @username for code, design, doc in instructors
```
