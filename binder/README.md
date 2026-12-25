# Binder — MLSysBook Build & Validation Compiler

[![Build](https://img.shields.io/github/actions/workflow/status/harvard-edge/cs249r_book/binder-validate-dev.yml?branch=dev&event=push&label=Binder&logo=githubactions)](https://github.com/harvard-edge/cs249r_book/actions/workflows/binder-validate-dev.yml)

**[CLI Reference](docs/BINDER.md)** | **[Architecture](docs/ARCHITECTURE.md)** | **[Build Guide](docs/BUILD.md)** | **[CLI Conventions](cli/README.md)** | **[Textbook Overview & Contributors](../books/README.md)**

---

## What This Is

This directory holds **Binder**, MLSysBook's book compiler (`./binder/binder`) for building, formatting, and validating the four-volume *Machine Learning Systems* textbook (`books/vol1`–`books/vol4`, 71 numbered chapters) and its shared bibliography (`bibs/`), including its check groups (run `./binder/binder check` for the live group/scope catalog), containers, tests, and supporting tools.

Run Binder from the repository root as `./binder/binder`. Binder compiles and validates books only: it reads `mlsysim` and `taxonomy/` (`mlsys_taxonomy`) as external read-only inputs. Standalone taxonomy checks and concept graph builds live in `./taxonomy/taxonomy` (Binder only validates chapter `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`). Book manuscript sources, editorial rules, ratchet baselines, and textbook contributor credits live under [`books/`](../books/README.md) (specifically [`books/config/binder/`](../books/config/binder/README.md) for Binder project configuration, rules, and baselines). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module layout and internals.

### This folder is also Binder's configuration folder

[repo2docker](https://repo2docker.readthedocs.io/), the engine behind
mybinder.org, reads its configuration from a repository's `binder/` folder. That
is what runs when someone presses a TinyTorch "Launch Binder" button. It looks
only for a fixed set of file names, and this repository uses two of them here:
`postBuild` and `requirements.txt`.

Keep the toolchain from colliding with that:

- Do not add a top-level `requirements.txt`, `environment.yml`, `Dockerfile`,
  `apt.txt`, `runtime.txt`, `start`, `Pipfile`, or `install.R` to this folder for
  the toolchain's own use. repo2docker would read it and change the cloud image.
- Do not recreate a `.binder/` folder at the repository root. repo2docker
  refuses to build when both `binder/` and `.binder/` exist.

---

## Quick Start

### For Contributors

Run Binder from the repository root. A whole-book build with no selector
defaults to Volume I. Choose one volume with `--vol1` through `--vol4`, or use
`--all` for the series. A successful whole-volume build requires a nonempty
output file even when you pass `--skip-validate`.

```bash
# First time setup
./binder/binder setup
./binder/binder doctor

# Daily workflow
./binder/binder clean              # Clean build artifacts
./binder/binder build              # Build Volume I in HTML
./binder/binder preview vol1/01_introduction  # Preview chapter with live reload

# Build all formats
./binder/binder build pdf          # Build PDF
./binder/binder build epub         # Build EPUB

# Utilities & validation
./binder/binder --help             # Show all commands (also -h or help)
./binder/binder list --vol1        # List chapters (--vol1 through --vol4)
./binder/binder check all --vol1   # Run curated validation checks (same family as pre-commit)
./binder/binder check all --vol1 --timing  # Show per-scope timings sorted slowest-first
BINDER_NO_CACHE=1 ./binder/binder check code --vol1  # Bypass per-file cache in code:exec and figures:print-scale
./binder/binder fix repo-health    # Repo diagnostics
```

### Check a calculation

Start with the smallest input that reproduces the issue. The execution
check runs a chapter in source order. The unit and structure checks inspect
its source. A rendered-output check also needs HTML from the same revision.

```bash
./binder/binder check code --scope exec --path books/vol3/10_agent_harness/10_agent_harness.qmd
./binder/binder check code --scope lego-dead-code --vol2
./binder/binder check json books/datapackage.json --json
./binder/binder check code --all-scopes
```

For code and JSON checks, choose positional files, a single `--path`, or a
volume. A group with only opt-in checks needs `--scope NAME` or `--all-scopes`.
Empty selections, missing files and unknown scopes return an error. Use
`./binder/binder check GROUP help` to see the available checks.

Use `./binder/binder format TARGET --check PATH` to preview formatting without
writing to the manuscript. Use `format TARGET --help` to see available options.
With no paths, formatters cover the book. A misspelled option or missing file
stops the command before it edits any files. The Python formatter leaves
displayed examples alone unless you supply `--include-display`.

The notation checks validate registered names in chapter math,
including the self-check questions. A chapter lists the symbols that only it uses
under `notation-local`.

Run `./binder/binder check figures --scope explore-bindings` after changing
an interactive chapter or player. A chapter edit invalidates the review
digest of each enrolled figure in that chapter. Compare the rendered art
and playback with the revised example before refreshing the registry.
This check reads source and player files. Inspect the generated figures in
the HTML build to confirm that the Explore controls still work. The HTML
build names any interactive plot that no longer matches its stored copy.

### Where to change Binder

| Responsibility | Location |
| --- | --- |
| Launch and TeX search path | `binder/binder` |
| Command selection and build arguments | `binder/cli/main.py` |
| Configuration, chapter discovery and process control | `binder/cli/core/` |
| Book config, rule, and baseline path resolution | `binder/cli/core/project_config.py` + [`books/config/binder/`](../books/config/binder/README.md) |
| Rendering and output checks | `binder/cli/commands/build.py` |
| Checks | [`binder/topics/`](topics/README.md), one folder per subject |
| How checks are chosen, run, and printed | `binder/cli/commands/validate.py`, `_check_*.py`, and `_precommit_runner.py` (commit hook) |
| Check targets and volume selection | `binder/cli/commands/_validation_targets.py` |
| PDF layout helpers | `binder/cli/commands/layout.py` + `binder/cli/layout/` |
| Comparisons of rendered text | `binder/tools/audit/fmt/` |
| Regression tests and sample inputs | `binder/tests/` |

To add a check, follow the steps in [`binder/topics/README.md`](topics/README.md#add-a-check).

### Iterate on one chapter

From the repository root, select a volume and a chapter filename or readable
title. The same command supports `--vol1`, `--vol2`, `--vol3`, and `--vol4`:

```bash
./binder/binder build pdf "causal boundary" --vol4 --skip-validate -v
./binder/binder build pdf 02_body --vol4 --skip-validate
./binder/binder build pdf "Preface" --vol4 --skip-validate
./binder/binder build html "causal boundary" --vol4
./binder/binder list --vol4
./binder/binder layout purpose books/_build/pdf-vol4/chapters/01_boundary/01_boundary.pdf --vol4 --chapter "causal boundary"
```

Names match exact filenames first, then titles, unique partial names, and close
typos. Ambiguous queries list the matching paths and stop; they never choose an
arbitrary chapter. Use commas to select several chapters, or a volume-prefixed
path such as `vol4/01_boundary/01_boundary.qmd`.

Each selective build renders the generated `index.qmd` plus the selected
chapter(s). Quarto may also report processing the root `404.qmd` as book-project
housekeeping; it is not included in the PDF's chapter content. For Volume IV PDF/EPUB, the index comes from
`books/vol4/frontmatter/about.qmd`; selecting the preface itself renders it only
once. Canonical volume configs are unchanged, and previous generated entry
points are restored when the command finishes or is interrupted.

Outputs are isolated under
`books/_build/<format>-<volume>/chapters/<chapter>/`, for example
`books/_build/pdf-vol4/chapters/01_boundary/01_boundary.pdf`. A selective build
does not overwrite the full-volume PDF. Builds in one checkout must run one at
a time because Quarto uses a shared active config and index; to build several
chapters at once, add `--parallel`, which runs each build in its own git
worktree (see [Parallel builds](docs/BINDER.md#parallel-builds)).

Isolated chapters have local numbering and may have unresolved references to
omitted chapters. `--skip-validate` supports these layout iterations; finish
with `./binder/binder build pdf --vol4` to verify the complete volume with its
canonical numbering and references. For isolated proofs mapped to a trusted
full-book AUX file, use `binder layout chapter` instead.

The existing opener-fit gate supports all four volumes and both titled Purpose
sections and untitled opening hooks. It checks every prose paragraph and any
callout before the first pagebreak against the chapter's actual PDF title page.
It reports missing chapters or unmatched source/PDF text as failures. Use
`--chapter` for a selective proof; omitting it requires all canonical main
chapters to be present:

```bash
./binder/binder layout purpose books/_build/pdf-vol4/Machine-Learning-Systems-Vol4.pdf --vol4
# Equivalent check against the standard full-volume output path:
./binder/binder check pdf --vol4 --scope purpose-overflow
```

This text-fit gate complements visual inspection of the cover figure, margin
content, and learning-objectives page; it does not inspect figure geometry.

---

## Directory Structure

```text
.
├── books/                         # Textbook sources, config, rules, baselines, and contributors
│   ├── vol1/ … vol4/              # Four textbook volumes (71 numbered chapters)
│   ├── config/                    # Canonical _quarto-*.yml, .lycheeignore, and binder/
│   │   └── binder/                # binder.yaml, rules/, and baselines/
│   └── shared/                    # Shared Lua filters, TeX templates, scripts, partials
└── binder/                        # MLSysBook build, formatting, and validation compiler
    ├── binder                     # CLI entry point (./binder/binder)
    ├── postBuild                  # mybinder.org (repo2docker) TinyTorch hook
    ├── requirements.txt           # mybinder.org (repo2docker) TinyTorch dependencies
    ├── cli/                       # The command: main.py, core/, commands/, layout/, data/check_catalog.yaml
    ├── topics/                    # The checks: one folder for each topic, one file for each check
    ├── docker/                    # Linux (Ubuntu 24.04) and Windows build containers
    ├── docs/                      # Binder documentation (ARCHITECTURE, BINDER, BUILD, ...)
    ├── tests/                     # Tests, in folders that match the code
    ├── tools/                     # Dependency manifests, figure helpers, audit & release scripts
    └── vscode-ext/                # VS Code / Cursor extension
```

---

## Documentation

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="24%">Audience</th>
      <th align="left" width="76%">Resources</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Authors &amp; Contributors</b></td>
      <td><a href="docs/CONTRIBUTING.md">CONTRIBUTING.md</a> ・ <a href="docs/BUILD.md">BUILD.md</a> ・ <a href="docs/BINDER.md">BINDER.md</a> ・ <a href="docs/LEGO_CELLS.md">LEGO_CELLS.md</a> ・ <a href="docs/LAYOUT_CHAPTER_BUILDS.md">LAYOUT_CHAPTER_BUILDS.md</a></td>
    </tr>
    <tr>
      <td><b>Binder Maintainers</b></td>
      <td><a href="docs/ARCHITECTURE.md">ARCHITECTURE.md</a> ・ <a href="cli/README.md">cli/README.md</a> ・ <a href="docs/CONTAINER_BUILDS.md">CONTAINER_BUILDS.md</a> ・ <a href="docker/README.md">docker/README.md</a> ・ <a href="tests/README.md">tests/README.md</a></td>
    </tr>
    <tr>
      <td><b>Textbook &amp; Contributors</b></td>
      <td><a href="../books/README.md">books/README.md</a> ・ <a href="../books/config/README.md">books/config/README.md</a> ・ <a href="../books/config/binder/README.md">books/config/binder/README.md</a> ・ <a href="../docs/MOBILE_QA.md">docs/MOBILE_QA.md</a> ・ <a href="../README.md">Main README</a></td>
    </tr>
  </tbody>
</table>

Binder is the public automation API for book build/validate/maintenance workflows.
Use Binder subcommands in editor integrations and CI where possible.

---

## License

Binder is licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International** (CC BY-NC-SA 4.0); see [LICENSE](LICENSE). The textbook it builds is published by MIT Press under CC BY-NC-ND 4.0; see [LICENSE.md](../LICENSE.md).
