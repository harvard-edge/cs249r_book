<!-- EARLY-RELEASE-CALLOUT:START -->
> [!NOTE]
> **📌 Early release (2026)**
>
> These Beamer decks ship with the **2026** MLSysBook refresh. Slides, figures, and speaker notes are **actively iterated** as the textbook evolves.
>
> **Feedback:** [GitHub issues](https://github.com/harvard-edge/cs249r_book/issues) (teaching notes, errata, and requests).
>
> [![Slides](https://img.shields.io/github/actions/workflow/status/harvard-edge/cs249r_book/slides-validate-dev.yml?branch=dev&event=push&label=Slides&logo=googleslides)](https://github.com/harvard-edge/cs249r_book/actions/workflows/slides-validate-dev.yml) [![dev branch](https://img.shields.io/badge/branch-dev-orange?logo=git&logoColor=white)](https://github.com/harvard-edge/cs249r_book/tree/dev) [![live site](https://img.shields.io/badge/live_site-mlsysbook.ai-blue?logo=safari&logoColor=white)](https://mlsysbook.ai)
<!-- EARLY-RELEASE-CALLOUT:END -->

# ML Systems Lecture Slides

Beamer slide decks for the ML Systems textbook. One deck per chapter, ready to use in a course.

## Quick Start

```bash
cd slides/vol1/01_introduction
pdflatex 01_introduction.tex   # Compile (run twice for navigation)
```

Or build from `slides/` via GNU Make (which converts SVG figures to vector PDFs automatically):

```bash
cd slides
make ch01          # Volume I Chapter 1 (or ch04b, v2ch01, v3ch01, v4ch01)
make vol1          # All Volume I decks
```

## Coverage

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="25%">Volume</th>
      <th align="left" width="15%">Decks</th>
      <th align="left" width="60%">Topics</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Volume I</b></td>
      <td align="center">26 decks</td>
      <td>Course overview + 16 chapters (9 two-part chapters), Introduction through Responsible Engineering &amp; Conclusion</td>
    </tr>
    <tr>
      <td><b>Volume II</b></td>
      <td align="center">18 decks</td>
      <td>Course overview + 17 chapters, Introduction through Responsible AI &amp; Conclusion</td>
    </tr>
    <tr>
      <td><b>Volume III</b></td>
      <td align="center">21 decks</td>
      <td>Course overview + 20 chapters, Agentic ML Systems (draft)</td>
    </tr>
    <tr>
      <td><b>Volume IV</b></td>
      <td align="center">19 decks</td>
      <td>Course overview + 18 chapters, Physical AI Systems (draft)</td>
    </tr>
  </tbody>
</table>

## Structure

Each chapter is **self-contained**. All images live in `<chapter>/images/`. The only shared assets are the Beamer theme, shared volume kit figures, and logos.

```text
slides/
├── assets/
│   ├── beamerthememlsys.sty    # Beamer theme (per-volume accents matching shared/config/volume-themes.yml)
│   ├── img/                    # Shared logos
│   └── kit/                    # Shared recurring volume diagrams (make_kit.py)
├── tools/
│   ├── lectures.py             # Canonical chapter ordering & portal/book manifest generator
│   ├── booksections.py         # Book section numbers by label, for \bookref and \booksec
│   ├── deckcheck.py            # Static deck contract validator
│   ├── fitcheck.py             # Overflow and rendered pixel-bleed checker
│   └── calc.py                 # Writes and checks the worked calculations in the notes
├── vol1/                       # Volume I decks (26 decks across 16 chapters + overview)
├── vol2/                       # Volume II decks (18 decks across 17 chapters + overview)
├── vol3/                       # Volume III decks (21 decks across 20 chapters + overview)
└── vol4/                       # Volume IV decks (19 decks across 18 chapters + overview)
```

## Theme

Each volume automatically wears its canonical print accent via `\mlsyssetup{volume={Volume I..IV}}` in `beamerthememlsys.sty` (Harvard Crimson `#A51C30`, ETH Zurich Blue `#1F407A`, Royal Amethyst `#581C87`, Emerald Pine `#1A4D3E`), kept in parity with `books/` and `studysheets/` through `shared/config/volume-themes.yml`. All decks share a common API (`\mlsystitle`, `\mlsysfocus`, `\mlsyscard`, etc.).

The released decks show a “Your Name · Your University” placeholder and carry no institution logo; the title slide credits the book and its author, every footer carries mlsysbook.ai, and each deck closes with a short note from the author. An instructor adds their own with `\mlsyssetup{presenter={...}, affiliation={...}, instlogo={...}}`.

Adopting instructors who want a different look can create their own variant by copying `beamerthememlsys.sty` and adjusting the color definitions. The API stays the same, so no `.tex` files need to change.

## Where the Numbers Come From

[MLSysIM](../mlsysim/) is the single source of truth for the hardware, systems, models, and core equations in the books, and the slides use the same source. The slides are a **snapshot** of one MLSysIM version: every number is plain text in the `.tex` file, so you can read, edit, and build a deck with LaTeX alone.

```text
  ┌───────────────────────────────────────────────┐
  │             MLSysIM (one version)             │
  │  hardware and nodes · models · core equations │
  └───────┬───────────────────────────────┬───────┘
          │                               │
          │                 ┌─────────────▼─────────────┐
          │                 │  The chapter's examples   │
          │                 └─────────────┬─────────────┘
          │ inputs                        │ inputs
  ┌───────▼───────────────────────────────▼───────┐
  │  calculations.yml, one per deck               │ ◄── numbers from papers,
  │  each formula, and where its inputs come from │     with their citation
  └───────────────────────┬───────────────────────┘
                          │  calc.py update
  ┌───────────────────────▼───────────────────────┐
  │  Speaker notes, "Work it out"                 │
  │  plain LaTeX, stamped with the version        │
  └───────────────────────┬───────────────────────┘
                          │  calc.py check
  ┌───────────────────────▼───────────────────────┐
  │  Do the notes match the file? Does the        │
  │  printed arithmetic hold, units included?     │
  └───────────────────────┬───────────────────────┘
                          │  make
                   PDF and PowerPoint
```

A slide gets a *Work it out* formula when a student needs it to redo a calculation that matters in the lecture. The formula appears first in words, then with its numbers.

### Changing or adding a calculation

Edit the deck's `calculations.yml`, not the formula in the notes. Then, from the repository root:

```bash
python3 slides/tools/calc.py update vol2/10_inference   # write the formulas into the notes
python3 slides/tools/calc.py check                      # check every deck; changes nothing
```

To add one, put an entry in `calculations.yml` and an empty `\begin{gathered}% calc: <name>` ... `\end{gathered}` in the notes where it belongs. [`vol2/10_inference`](vol2/10_inference/) is a complete example, and the top of [`calc.py`](tools/calc.py) explains the format.

Where an input belongs:

| The number is | Take it from |
|---|---|
| A hardware, system, or model fact, or an equation more than one chapter uses | MLSysIM. If it is missing, add it there first, with its source. |
| Part of one chapter's example | That chapter's own calculation |
| A result from a paper, or an assumption stated on the slide | `calculations.yml`, as `{given: ..., source: ...}` |

Write each formula on one line, with `/` for division, because PowerPoint notes cannot show stacked fractions.

Open the calculation with one to three short sentences that say what each number is, in words, unless the slide or the note already does. A student who missed the lecture should be able to redo it from that page. A note with a formula can hold 260 words, counting each line of the formula as 14; other notes stop at 220. `deckcheck.py` checks both.

### Moving to a new MLSysIM version

Give MLSysIM a new version number before each slide release, so that one version always means one set of numbers. Then run `calc.py update`. It rewrites the formulas and the version line in every deck, and lists each one that changed, old and new. Read those slides again, including the title, the figure, and the sentences around the formula: `calc.py` updates only the formula. Its output is also the list of changes for the release notes.

## Contributing

Agent instructions and production guidelines live in the project slides docs.

## Contributors

Thanks to these wonderful people who have helped build the slide decks!

**Legend:** 🪲 Bug Hunter · ⚡ Code Warrior · 📚 Documentation Hero · 🎨 Design Artist · 🧠 Idea Generator · 🔎 Code Reviewer · 🧪 Test Engineer · 🛠️ Tool Builder

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table width="100%" style="width:100%">
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/profvjreddi"><img src="https://avatars.githubusercontent.com/profvjreddi?v=4?s=80" width="80px;" alt="Vijay Janapa Reddi"/><br /><sub><b>Vijay Janapa Reddi</b></sub></a><br />🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Shashank-Tripathi-07"><img src="https://avatars.githubusercontent.com/u/178375647?v=4?v=4?s=80" width="80px;" alt="Rocky"/><br /><sub><b>Rocky</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/farhan523"><img src="https://avatars.githubusercontent.com/u/62025759?v=4?v=4?s=80" width="80px;" alt="Farhan Asghar"/><br /><sub><b>Farhan Asghar</b></sub></a><br />🪲 🧑‍💻 🎨</td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

**Recognize a contributor:** Comment on any issue or PR:
```text
@all-contributors please add @username for code, design, doc in slides
```

## License

These slides accompany the ML Systems textbook and follow the same license terms.
