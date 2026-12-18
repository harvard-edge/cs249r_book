# Volume IV Lab Template

Every Volume IV studio lab has two parts that share one structure:

- **The lab page** (`labs/labN.md`) is the official landing page on the labs site. A student or instructor arriving there learns, in one screen, what the lab is about, what they will build, what they need, and what they hand in. It links to the notebook.
- **The lab notebook** (`labs/lab_N_slug/slug.ipynb`) is the workbook. It carries the explanations, the deliverables, and the reference solutions.

The page gives the overview and the notebook holds the work. Both use the same part names and the same deliverable numbers, so a reader can move between them without getting lost.

**Status.** Each lab carries one status, shown on the page and in the notebook's title cell: `skeleton` (page sections 1, 2, 4 and 5 written; notebook open), `draft` (notebook written, not yet run end to end on the bench), or `bench-verified` (a staff member has run the whole lab on the reference station, and every reference value comes from that run).

**Conventions.** `TBD (staff)` marks a slot the lab author fills. Guidance for authors goes in `<!-- STAFF: … -->` comments, which show in the source but not on the rendered page. Bench hardware and wiring are defined once in the [Station Reference Card](labs/station-reference.md); labs link there instead of repeating them.

---

## Part 1: The Lab Page

Five sections, in this order. Copy the block below to `labs/labN.md` to start a new lab.

| Section | Purpose |
|:---|:---|
| **1. Overview** | The physical question, why the lab exists, and what comes in from and goes out to the neighboring labs |
| **2. Learning Objectives** | What a student can do afterward, verb first |
| **3. The Lab at a Glance** | Where the notebook is, what to set up first, and one row per deliverable grouped by part |
| **4. What You Hand In** | The evidence each team submits, and the competencies it signs off |
| **5. Reflection** | The questions that close the lab (the same ones as the notebook's *Think About It*) |

```markdown
# Lab N: Title

**Status:** `draft`\
**Weeks:** X–Y\
**Reading:** *Chapter Title* (Part P, Chapter C)\
**Competencies:** `A1`, `D1`\
**Due:** end of Week W

---

## 1. Overview

**The physical question.** One or two sentences: the systems relationship this lab answers.

**Purpose.** One paragraph: why this lab exists, and what the student understands at the end that they did not before.

**Comes in from Lab N−1:** artifacts this lab uses.\
**Goes out to Lab N+1:** artifacts this lab produces.

---

## 2. Learning Objectives

By the end of this lab, you will be able to:

- Observable ability, verb first.

---

## 3. The Lab at a Glance

**Notebook:** [`lab_N_slug/slug.ipynb`](https://github.com/harvard-edge/cs249r_book/blob/dev/labs/vol4/labs/lab_N_slug/slug.ipynb)\
**Before you start:** the hardware, software, and prior-lab files you need. The standard bench is on the [Station Reference Card](station-reference.md).

| Part | Deliverable | What you do | Kind | Torque |
|:--------------------------|:---------:|:----------------------------------------|:----------:|:--------:|
| **A. Part name** | N.1 | One line | Derive | off |
| | N.2 | One line | Simulate | off |
| **B. Part name** | N.3 | One line | Code | off |
| | N.4 | One line | Bench | **on** |

*Kind* is one of **Derive** (pen and paper), **Simulate** (notebook code), **Code** (MCU sketch), **Bench** (measurement on the arm), or **Explain** (written answer).

> **Safety.** One or two sentences on the hazard this lab introduces, if any (torque on, arm can fall). Omit for labs with torque off throughout.

---

## 4. What You Hand In

Submit the completed notebook. Staff check these items at the bench:

- [ ] **N.k:** the evidence, in a phrase (a table, a sketch that runs, a measured value).

*Staff signs off `A1` and `D1` on the team's [Competency Card](../curriculum/student-competencies.md).*

---

## 5. Reflection

1. A question that asks what the measurement means.
2. A question that connects it back to the chapter.
```

---

## Part 2: The Lab Notebook

The notebook follows a fixed outline. Headings carry the structure, so the Jupyter table of contents reads as the lab's outline.

```text
# Lab N: Title                         title cell: one-line hook + status/week/reading/torque table
## Where We Left Off                   2–4 sentences: what the previous lab built (Lab 1 omits it)
## In This Lab                         deliverable table (same rows as the page), one line on the order
## Before You Start                    hardware, software, and the files needed from earlier labs

# Part A: Name                         one H1 per part (2–4 parts per lab)
## Topic                               explanation, figures, code
### Deliverable N.1: Short Title       one heading per deliverable
   task cell                           starts with **Task.**, then optional **Hint.** and **Test.**
   answer cell                         one placeholder style per kind (below)
#### Solution                          tagged `solution` (see below)
   solution cell(s)                    tagged `solution`

# Part B: Name
...

# Wrapping Up
## Shutting Down                       the shutdown steps, every lab, even if repeated
## Think About It                      3–5 numbered reflection questions (same as the page)
## Optional Extension                  optional; ideas for students who finish early
## Looking Ahead                       one or two sentences on what the next lab does with this one
```

**Heading levels.** Part is H1, topic is H2, subtopic is H3. A deliverable is always H3 and its solution H4, so every deliverable shows at the same depth in the table of contents.

**Deliverable cells.** The heading names the deliverable; the task cell does not repeat it. Write the task as one instruction (`**Task.** Write …`), then any hints (`**Hint 1.**`, `**Hint 2.**`) and a test procedure (`**Test.**` followed by a numbered list). Torque-on deliverables carry a `> **Heads-up:**` block.

**Answer placeholders.** One style per kind, so students always know where to write:

| Kind | Placeholder |
|:---|:---|
| Derive, Explain | Markdown cell: `*Your answer here.*` |
| Simulate | Code cell with a `# TODO` block between `# BEGIN` and `# END` |
| Code (MCU) | Markdown cell with a ```` ```cpp ```` block: `// Your sketch here.` |
| Bench | Markdown table with empty cells to fill |

MCU sketches, in placeholders and solutions, use ```` ```cpp ```` fences so they are syntax-highlighted.

**Solutions.** Every deliverable has a `#### Solution` heading. The heading cell and every solution cell after it carry the cell tag `solution`, so a student copy can be produced without editing the notebook:

```bash
jupyter nbconvert --to notebook \
  --TagRemovePreprocessor.enabled=True \
  --TagRemovePreprocessor.remove_cell_tags solution \
  slug.ipynb --output slug_student.ipynb
```

Shared simulation code that students run but do not write (plotting, widgets) is not tagged.

**Outputs.** Commit notebooks with outputs cleared. Outputs left over from a run, such as the `SyntaxError` of an empty TODO cell or a download progress bar, add noise to the diff and to the GitHub preview.

---

## Relationship to the interactive chapter companion

This template continues to govern the supervised physical studio. Its parts and
deliverables are not the chapter companion's four investigations. The companion
follows [the shared lab template](../TEMPLATE.md), with visible chapter goals,
A–D concept parts, evidence limits, one integrated discussion, and an explicit
handoff. Its canonical map in `concepts/` records the connection to this studio
instead of copying bench setup or thresholds.

An instructor may assign the chapter reading and browser investigation before a
studio session. A reference calculation or constructed trace supports only the
stated reference claim. The studio adds separately identified physical
observations, preserves the approved procedures, and retains the existing
`skeleton` / `draft` / `bench-verified` status discipline. A downloaded companion
discussion never signs a bench competency or grants operating permission.
