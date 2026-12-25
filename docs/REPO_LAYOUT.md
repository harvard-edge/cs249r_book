# Repository layout

This repository holds the ML Systems textbook and everything built around it:
the book sources, the toolchain that builds and checks them, the companion
software, the teaching materials, the StaffML interview-prep product, and the
sites that publish all of it. Each area has one home. The only symlinks are
single files shared between projects, mostly links to `bibs/references.bib`.

## Map

Each project with its own site sits at the top level under the name of its
URL, so `mlsysbook.ai/tinytorch/` is `tinytorch/` and `mlsysbook.ai/slides/` is
`slides/`. The folders that support every project follow.

```
books/            textbook sources; the Quarto project root for all four volumes
binder/           MLSysBook book compiler: the ./binder/binder CLI, checks, audits, build scripts, tests
bibs/             shared master bibliography (references.bib), SHA-256 verification manifest, inbox
taxonomy/         ML Systems concept taxonomy: LinkML schema, ./taxonomy/taxonomy CLI, scripts/, tests/, web explorer

tinytorch/        TinyTorch build-your-own-framework course, site, and tito CLI
mlsysim/          MLSys·im analytical modeling library, docs site, paper, tutorial
mlperf-edu/       MLPerf EDU laptop-scale benchmark suite (early-stage; CI paused)
labs/             Marimo co-labs (the mlsysbook_labs package), pinned Pyodide wheels, and Vol IV studio labs (paused on live site)
kits/             hardware kit labs (Arduino, Seeed, Raspberry Pi) and site
courses/          course tracks and syllabi built around the textbook volumes
slides/           Beamer lecture decks, one per chapter, and the slides portal
studysheets/      double-sided chapter study sheets (vol1–vol4), LaTeX class, and builder
instructors/      The Blueprint, the instructor site
staffml/          StaffML interview-prep product
  app/              Next.js web app
  vault/            question corpus (YAML), taxonomy, release artifacts
  vault-cli/        Python CLI that builds, checks, and releases the vault
  vault-worker/     Cloudflare Worker serving the vault API
  vault-types/      shared TypeScript types
  paper/            StaffML paper
site/             mlsysbook.ai landing site: home, about, community, newsletter, studysheets, explore, games
socratiq/         SocratiQ AI learning widget

shared/           cross-site assets shared by multiple subsites: brand styles, volume-themes.yml,
                  navbar and footer config, redirects, scripts, release pill (mirrored via shared/scripts/sync-mirrors.sh)
docs/             repository-level docs: this file, CI variables, versioning, concept maps, media hosting, mobile QA
scripts/          standalone utilities outside the binder CLI (versioning, CI/container infra cleanup, release smoke tests)
README/           translated READMEs
.github/          workflows (.yml only), workflow helper scripts (.github/scripts/, including contributors/), CODEOWNERS, issue templates, dev landing page
```

Root files cover the repository as a whole: `README.md`, `CONTRIBUTING.md`,
`SECURITY.md`, the citation and license files, `pyproject.toml` (pytest,
codespell, and lint settings), and `.pre-commit-config.yaml`.

## books/

```
books/
  vol1/ … vol4/       one directory per volume and one subdirectory per chapter
                      (vol1/01_introduction/01_introduction.qmd), plus parts/;
                      volN/index.qmd is the volume's website homepage
  shared/             material shared across books/vol1–vol4 (distinct from root shared/, which serves all subsites)
    frontmatter/  backmatter/  _includes/  assets/  tex/  filters/
    scripts/  publish/  calc/  media/
  config/             _quarto-{html,pdf,epub}-vol{1..4}.yml, binder/, taxonomy-scope.yml, and shared YAML fragments
  _step-through-figures/  lessons and review records for the website's step-through figures
  _extensions/        Quarto extensions (they must sit at the project root)
  DATA_PROVENANCE.md  provenance rules for chapter datasets (books/datapackage.json)
  references.bib      volume bibliography (canonical master lives in bibs/references.bib)
  _build/             render output; gitignored and disposable
```

Every volume has the same folders:

```
volN/
  index.qmd  README.md
  studysheets.qmd     web page listing every chapter's study sheet
  frontmatter/        about, author note, acknowledgements, AI use, dedication, notation
  parts/              one *_principles.qmd per part, plus summaries.yml
  NN_chapter/         NN_chapter.qmd, chapter_concepts.yml, images/;
                      data/ and chapter_pins.yml if needed
  backmatter/         appendix/ (one page per topic, with its images/ and data/), glossary/, references.qmd
  covers/  styles/  tex/
```

`binder/tests/repo/test_volume_layout.py` fails when a volume departs from this.

Paths inside `books/config/*.yml` are relative to `books/`. Quarto reads only
`books/_quarto.yml`, so the binder copies the chosen config there before each
build and generates `books/index.qmd` from the volume's entry point
(`books/volN/index.qmd`; for Volume IV PDF/EPUB, `books/vol4/frontmatter/about.qmd`). Both copies are gitignored, and the first line of
`_quarto.yml` names the file it came from.

## studysheets/

```
studysheets/
  studysheet.cls      shared two-page LuaLaTeX class across Volumes I–IV
  build.py            builder, layout gate, URL manifest writer, and release stager
  vol1/ … vol4/       NN_chapter/<stem>_studysheet.tex and <stem>_studysheet_numbers.py
  _build/             built PDFs and release staging; gitignored and disposable
```

Study sheets mirror `slides/vol{1..4}/<NN_chapter>/` at the top level while
sharing canonical chapter order (`books/config/_quarto-pdf-volN.yml`), notation
macros (`books/shared/_includes/_macros.tex`), and volume theme accents
(`shared/config/volume-themes.yml`) with `books/` and `slides/`.
`binder/tests/repo/test_cross_surface_consistency.py` enforces parity across all
three.

## binder/

```
binder/
  binder              CLI entry point; run ./binder/binder from the repository root
  cli/                commands/, core/, layout/, data/
  topics/             all 18 native check and formatter topic packages
  tools/              audit/, scripts/, figures/, dependencies/, notation/
  tests/              toolchain and cross-repository contract tests
  docker/             Linux and Windows build containers
  docs/               toolchain documentation (HTML mobile QA lives in docs/MOBILE_QA.md)
  vscode-ext/         VS Code / Cursor extension wrapping Binder commands
  postBuild  requirements.txt
```

mybinder.org reads its configuration from a top-level `binder/` folder, so the
Launch Binder links for TinyTorch are configured by `binder/postBuild` and
`binder/requirements.txt`, next to the toolchain.

## taxonomy/

```
taxonomy/
  taxonomy            standalone CLI entry point (./taxonomy/taxonomy check|build|coverage|agreement)
  schema/             LinkML metamodel (mlsys-taxonomy.linkml.yml)
  src/                mlsys_taxonomy package (including SHA-256-sealed vocabulary/ and book/ adapters)
  scripts/            taxonomy automation and audit scripts
  tests/              taxonomy unit and integration tests
```

Binder does not wrap taxonomy commands: run `./taxonomy/taxonomy` from the
repository root for LinkML validation, coverage, agreement, and concept graph
builds. Binder validates only chapter `*_concepts.yml` maps via
`./binder/binder check structure --scope concept-maps`.

## Rules of thumb

- **Editing a chapter?** It is `books/vol<N>/<chapter>/<chapter>.qmd`. There is
  no other copy.
- **Editing a study sheet or slide deck?** `studysheets/vol<N>/<chapter>/` or
  `slides/vol<N>/<chapter>/`. Canonical volume accents live in
  `shared/config/volume-themes.yml`, and chapter ordering follows
  `books/config/_quarto-pdf-vol<N>.yml`.
- **Adding a book asset?** `books/shared/assets/`, referenced from a config as
  `shared/assets/...`.
- **Changing a style, navbar, or redirect shared across sites?** `shared/` (run
  `bash shared/scripts/sync-mirrors.sh` after editing mirrored assets).
- **Running a book check or build?** `./binder/binder check refs` or
  `./binder/binder build pdf --vol1`, from the repository root.
- **Running taxonomy checks or rebuilding concept graphs?** `./taxonomy/taxonomy check`
  or `./taxonomy/taxonomy build`, from the repository root (chapter `*_concepts.yml`
  validation runs in Binder via `./binder/binder check structure --scope concept-maps`).
- **Checking directory ownership and review routing?** See `.github/CODEOWNERS`.
- **Importing mlsysim from source?** Put the `mlsysim/` project folder on the Python path.
  The root pytest config, the book configs, and the binder CLI already do.
- **Writing a workflow?** Write directory paths literally. Repository variables
  are shared by every branch while the layout is versioned per branch, so a path
  kept in a variable breaks whichever branch it does not match
  (`docs/CI-VARIABLES.md`).

## How it got here

The September 2026 reorganization moved every area to the home above:

| Before | After |
|---|---|
| `publishing/quarto/contents/vol{1..4}/` | `books/vol{1..4}/` (the old `books/` copy was retired) |
| `publishing/`, reached as `book/` and `./binder` | `binder/`, run as `./binder/binder` |
| `.binder/` | `binder/postBuild`, `binder/requirements.txt` |
| `interviews/staffml`, `interviews/vault*`, `interviews/staffml-vault-{worker,types}` | `staffml/app`, `staffml/vault*`, `staffml/vault-{worker,types}` |
| `_quarto.yml` symlinks in kits, labs, and the MLSys·im docs | real `_quarto.yml` files |
| `staffml/vault/releases/latest` symlink | `staffml/vault/releases/latest.txt` |

TinyTorch, MLSys·im, MLPerf EDU, the slides, and the instructor site stayed at
the top level, so their GitHub paths and site URLs still match.

Published URLs did not change: mlsysbook.ai keeps `/vol1/`, `/tinytorch/`,
`/mlsysim/`, `/slides/`, `/instructors/`, and `/staffml/`, and `/interviews/`
redirects to `/staffml/`.

## One consequence worth knowing

While the sources were at `publishing/quarto/contents/`, the checks defaulted
their scan root to the Quarto project directory rather than the content
directory, so a check with no `--path` silently scanned nothing and always
reported success. Now that the project root and the content root are the same
directory, the default scan works, and a bare `./binder/binder check <group>`
reports real findings. Scoped runs with `--path` behave as before.
