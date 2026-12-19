# Binder Architecture

**Binder** (`./binder/binder`) is the build, formatting, and validation compiler for the four-volume Machine Learning Systems textbook (`books/vol1`–`books/vol4`, 71 numbered chapters). It provides a single CLI contract shared by local authors, `.pre-commit-config.yaml` hooks, CI workflows, and editor integrations.

For daily command usage and flag references, see [BINDER.md](BINDER.md). For local environment setup and container builds, see [BUILD.md](BUILD.md) and [CONTAINER_BUILDS.md](CONTAINER_BUILDS.md).

## Module Layout

```text
binder/
├── binder                      # Executable launcher; sets TEXINPUTS and dispatches to cli/main.py
├── postBuild                   # mybinder.org (repo2docker) hook for TinyTorch notebooks
├── requirements.txt            # mybinder.org (repo2docker) Python dependencies for TinyTorch
├── cli/
│   ├── main.py                 # Top-level CLI router, help tables (--help/-h/help), Rich UI
│   ├── core/                   # Shared primitives (config, discovery, parallel worktrees, process,
│   │                           # workspace, catalog, bib gateway/mechanical, volume_index, taxonomy)
│   ├── commands/               # Subcommand handlers (build, preview, validate, formatting,
│   │                           # maintenance, bib, layout, render, audit, info, headings, release,
│   │                           # reset, clean, debug, doctor, concepts, reference_check)
│   ├── checks/                 # Standalone check modules (38 modules; canonical home for new checks)
│   └── data/                   # Declarative rule/catalog data (check_catalog.yaml, abbreviations.yaml,
│                               # concept_terms.yaml, heading_rules.yaml, allowlists)
├── config/                     # Linting configuration (e.g., .lycheeignore)
├── docker/                     # Linux (Ubuntu 24.04) and Windows Server 2022 build containers
├── docs/                       # Maintainer and author documentation
├── tests/                      # Pytest suite covering CLI contracts, checks, and build mechanics
├── tools/                      # Production scripts, dependency manifests, figure helpers, audit tools
└── vscode-ext/                 # VS Code / Cursor extension wrapping Binder commands
```

### Layer Responsibilities

| Layer | Location | Responsibility |
|-------|----------|----------------|
| Launcher | `binder/binder` | Prepends `books/assets/tikz` to `TEXINPUTS` so TeX resolves shared figure assets, adds `binder/cli` to `sys.path`, and calls `binder/cli/main.py`. |
| Router | `binder/cli/main.py` | Parses command dispatch (`--help`, `-h`, `help`, and subcommands), delegates to command classes, and manages exit codes. |
| Core primitives | `binder/cli/core/` | Stateless and stateful build helpers: Quarto config activation (`config.py`), volume/chapter resolution (`discovery.py`), subprocess groups (`process.py`), disposable git worktrees (`workspace.py`, `parallel.py`), catalog loading (`catalog.py`), and bibliography helpers (`bib_gateway.py`, `bib_mechanical.py`). |
| Command handlers | `binder/cli/commands/` | Subcommand workflows: rendering (`build.py`, `preview.py`, `debug.py`), check routing (`validate.py` plus `_epub_checks.py`, `_index_checks.py`, `_pdf_checks.py`, `_registry_checks.py`, `_validation_targets.py`), auto-formatting (`formatting.py`), repairs (`maintenance.py`), PDF layout (`layout.py`, `layout_chapter.py`), and release/info utilities. |
| Check implementations | `binder/cli/checks/` | Pure-Python check modules returning structured violations, imported by `validate.py`. Examples: `cli_contract.py`, `binder_canonical.py`, `math_canonical.py`, `math_multiplier_style.py`, `bib_lint.py`, `figure_data_provenance.py`, `notation_strict.py`. |
| Declarative data | `binder/cli/data/` | YAML/text catalogs consumed by checks and help views, notably `check_catalog.yaml`, `abbreviations.yaml`, `heading_rules.yaml`, and `concept_terms.yaml`. |
| Supporting tools | `binder/tools/` | Production dependency manifests (`binder/tools/dependencies/`), figure style re-export (`binder/tools/figures/style.py`), audit ledgers/scripts (`binder/tools/audit/`), and generation/release helpers (`binder/tools/scripts/`). |

### Command Dispatch Surface

`binder/cli/main.py` dispatches top-level verbs (plus `--help`, `-h`, and `help`) to dedicated command handlers:

| Verb(s) | Implementation Home | Role |
|---------|---------------------|------|
| `build`, `preview`, `debug` | `binder/cli/commands/build.py`, `preview.py`, `debug.py` | Render HTML/PDF/EPUB across `vol1`–`vol4`, live-reload chapters, and bisect build failures. |
| `check` *(alias: `validate`)* | `binder/cli/commands/validate.py` + `binder/cli/checks/` | Read-only validation across 28 groups and 194 scopes; pre-commit and CI gate surface. |
| `format` | `binder/cli/commands/formatting.py` | Deterministic source formatters (`blanks`, `python`, `lists`, `divs`, `tables`, `prettify`, `percent-tables`, `mitpress-terms`, `all`) with `--check` dry-run mode. |
| `fix` *(alias: `maintain`)* | `binder/cli/commands/maintenance.py` | Targeted maintenance and repairs (`glossary`, `images`, `repo-health`, `headers`, `footnotes`, `bib`). |
| `bib` | `binder/cli/commands/bib.py`, `binder/cli/core/bib_gateway.py`, `binder/cli/core/bib_mechanical.py` | Bibliography mechanical fixes, normalization, sync, cleanup, and metadata updates. |
| `concepts` | `binder/cli/commands/concepts.py` + `binder/cli/core/taxonomy/` | Taxonomy validation, coverage, agreement, and concept graph builds across volumes. |
| `notation`, `headings` | `binder/cli/checks/notation_strict.py`, `binder/cli/commands/headings.py` | Symbol/notation registry queries and headline-case audits/repairs. |
| `layout`, `render`, `audit` | `binder/cli/commands/layout.py`, `layout_chapter.py`, `render.py`, `audit.py` | PDF layout diagnostics, mapped chapter proofs, derived plot galleries, and ledgered verification audits. |
| `info`, `release` | `binder/cli/commands/info.py`, `binder/cli/commands/release.py` | Read-only book inventories and release readiness verification. |
| `clean`, `reset`, `switch`, `setup`, `doctor`, `list`, `status` | `binder/cli/commands/clean.py`, `reset.py`, `doctor.py`, `maintenance.py`, `binder/cli/main.py` | Workspace hygiene, generated YAML recovery, environment setup, and chapter discovery. |

## Check Architecture: 28 Groups and 194 Scopes

All read-only validation runs through `./binder/binder check <group>` (`binder/cli/commands/validate.py`). Checks are organized as a two-level registry in `ValidateCommand.GROUPS`:

- **28 groups** (`cli`, `refs`, `labels`, `headers`, `bib`, `footnotes`, `figures`, `markup`, `prose`, `punctuation`, `numbers`, `math`, `structure`, `code`, `tables`, `listings`, `index`, `images`, `json`, `units`, `notation`, `spelling`, `epub`, `pdf`, `registry`, `sources`, `references`, `content`).
- **194 scopes** total: **150 `default=True`** curated gates (run by `./binder/binder check <group>` and pre-commit hooks) and **44 `default=False`** opt-in or heavy scopes (run via `--scope <name>` or `--all-scopes`).

Run `./binder/binder check` with no arguments for the live group/scope inventory, or `./binder/binder check <group> help` for one group's scopes and documented error codes.

### Diagnostic Contract

Every check emits `ValidationIssue` records containing:

- `file` and `line` — exact source coordinate to edit;
- `code` — stable machine-readable error code;
- `message` — one-sentence diagnosis;
- `context` — offending source snippet (`source:` in human output);
- `suggestion` — rewrite guidance (`fix:` in human output), enriched from `binder/cli/data/check_catalog.yaml` via `binder/cli/core/catalog.py` when a matching code entry exists.

Pass `--json` for structured machine-readable output (suitable for CI and automated repair loops).

## Adding a New Check Scope

Follow this workflow so implementation, catalog metadata, CLI help, and tests stay synchronized:

1. **Create a focused check module** under `binder/cli/checks/<name>.py`. Document every emitted error code with bad and good source examples in the module docstring. Keep pure parsing/validation logic decoupled from console printing so unit tests can import it directly.
2. **Wire a runner and scope** in `binder/cli/commands/validate.py`:
   - Add a `_run_<scope>(self, ...)` method returning `ValidationRunResult` with `ValidationIssue` items.
   - Register `Scope("<scope-name>", "_run_<scope>", default=...)` in the matching group of `ValidateCommand.GROUPS`. Use `default=False` if the check is expensive, requires optional external tools, or has existing corpus debt; flip to `default=True` once clean.
3. **Register catalog metadata** in `binder/cli/data/check_catalog.yaml`:
   - Add the scope summary under its group and register each emitted error `code` with a concise fix hint so `./binder/binder check <group> help` and suggestion enrichment stay aligned with live emitted codes.
4. **Add unit tests** in `binder/tests/` (using shared fixtures from `binder/tests/conftest.py`):
   - Include at least one failing fixture (asserting the exact error `code` and line) and one passing control fixture.
   - Run `pytest binder/tests/` on your new test module to confirm both assertions pass.
5. **Verify end-to-end through Binder**:
   ```bash
   ./binder/binder check <group> --scope <scope-name> --timing
   ./binder/binder check cli
   ```
   Because `.pre-commit-config.yaml` already maps `book-check-<group>` to `./binder/binder check <group>`, any new `default=True` scope enters pre-commit automatically without adding a new hook entry.

## Performance Profiling (`--timing`) and Content-Addressed Caching

### Profiling Check Latency (`--timing`)

Every `ValidationRunResult` records per-scope wall-clock runtime (`elapsed_ms`). Passing `--timing` to `./binder/binder check` displays per-scope timings (sorted slowest-first) even when every scope passes, and includes timing breakdowns in `--json` output:

```bash
./binder/binder check all --vol1 --timing
./binder/binder check prose --path books/vol1/08_training/08_training.qmd --timing
```

Use `--timing` to locate slow scopes before optimizing regex walks, YAML loads, or pre-commit hooks.

### Content-Addressed Check Caching (`BINDER_NO_CACHE=1`)

Binder supports content-addressed caching for deterministic check runs: cache keys hash the target file contents together with the relevant check/configuration inputs so repeated runs over unchanged chapters return cached pass/fail results without re-executing expensive parsers or Python cells.

Set `BINDER_NO_CACHE=1` to bypass the check cache and force a fresh execution (useful when profiling cold runtime with `--timing`, debugging nondeterministic checks, or verifying CI parity):

```bash
BINDER_NO_CACHE=1 ./binder/binder check code --vol1 --timing
```

## Binder-as-Front-Door Pre-Commit Rule

`binder/cli/checks/binder_canonical.py` powers `./binder/binder check cli --scope binder-canonical` (invoked by pre-commit hook `book-check-cli-contract`).

The invariant: **every local pre-commit hook in `.pre-commit-config.yaml` whose `files:` pattern targets `books/` must dispatch through `./binder/binder`, not invoke a raw script directly.**

- Local hooks outside book content (such as repo-wide link checkers or non-book subprojects) and third-party hooks (such as `codespell` or `ruff`) are exempt.
- Standalone scripts under `binder/tools/` are allowed only for Quarto pre/post-render hooks, cross-repo shared utilities, explicitly documented one-off audits, or temporary migration shims.
- If a book-content hook cannot route through Binder, its hook ID must be explicitly added to `ALLOWLIST` in `binder/cli/checks/binder_canonical.py` with a justification.

## Build Config Lifecycle and Parallel Worktrees

Quarto expects `books/_quarto.yml` and `books/index.qmd` at the project root. Binder generates both from canonical configs under `books/config/` (such as `books/config/_quarto-html-vol1.yml` through `books/config/_quarto-pdf-vol4.yml`) and volume index sources (`books/index-vol1.qmd`, `books/index-vol2.qmd`, `books/index-vol3.qmd`, `books/vol4/index.qmd`, and `books/vol4/frontmatter/about.qmd`) before rendering, and restores previous generated files on exit or interruption. Canonical files under `books/config/` are never mutated.

Because Quarto writes shared root state, concurrent builds in a single checkout conflict. Adding `--parallel [N]` (handled by `binder/cli/core/workspace.py` and `binder/cli/core/parallel.py`) snapshots the working tree (staged, unstaged, and untracked edits), creates isolated disposable git worktrees with private `XDG_CACHE_HOME` directories, collects logs and outputs under `books/_build/parallel/`, and cleans up worktrees on completion or signal.

## Testing and Contract Verification

Binder's test suite lives in `binder/tests/` and runs via `pytest`:

```bash
pytest binder/tests/test_binder_cli_contract.py
./binder/binder check cli --timing
```

- `binder/cli/checks/cli_contract.py` guards top-level help (`--help`, `-h`, `help`), removed command regressions, and exit codes.
- `binder/cli/checks/volume_entrypoints.py` guards volume config and index generation across all four volumes.
- `binder/cli/checks/binder_canonical.py` guards the Binder-as-front-door rule in `.pre-commit-config.yaml`.

## Critical Constraint: `mybinder.org` / `repo2docker` Coexistence

[repo2docker](https://repo2docker.readthedocs.io/) (the build engine behind `mybinder.org` for TinyTorch "Launch Binder" buttons) reads cloud-image configuration from a repository's top-level `binder/` directory. Two files in `binder/` belong to that cloud contract:

- `binder/postBuild` — installs `tinytorch` and generates stubbed student notebooks.
- `binder/requirements.txt` — Python dependencies for the TinyTorch cloud environment (kept synchronized with `tinytorch/binder/requirements.txt`).

**Never violate these two rules:**

1. **Do not create a `.binder/` directory at the repository root.** `repo2docker` refuses to build a repository when both `binder/` and `.binder/` exist.
2. **Do not add competing `repo2docker` configuration files at `binder/` root** (`environment.yml`, `Dockerfile`, `apt.txt`, `runtime.txt`, `start`, `Pipfile`, or `install.R`, or toolchain entries inside `binder/requirements.txt`). Book toolchain dependencies live in `binder/tools/dependencies/` and container definitions live in `binder/docker/`.

## External Coupling Boundaries

Several paths inside `binder/` are directly referenced outside the CLI (by GitHub Actions workflows, pre-commit hooks, chapter `.qmd` files, root docs, or TinyTorch). Do not move or rename these without updating all callers across the repository:

| Path | External Callers |
|------|------------------|
| `binder/binder` | CI build/validate workflows, 43 `.pre-commit-config.yaml` hooks, `binder/vscode-ext/`, local authors |
| `binder/postBuild`, `binder/requirements.txt` | `mybinder.org` (`repo2docker`) for TinyTorch notebooks |
| `binder/tools/figures/style.py` | Imported directly by chapter `.qmd` cells (`from binder.tools.figures import style`) and container preflight |
| `binder/tools/dependencies/requirements.txt`, `binder/tools/dependencies/requirements.lock.txt` | Root `requirements.txt`, CI dependency lock/validate workflows, Dockerfiles |
| `binder/docker/linux/Dockerfile`, `binder/docker/windows/Dockerfile` | Container build and weekly rebuild workflows |
| `binder/config/linting/.lycheeignore` | Book and repo-wide link-check workflows |
| `binder/tools/audit/epubcheck-baseline.json` | CI EPUB regression ratchet in `.github/workflows/book-validate-dev.yml` |
| `binder/docs/CONTRIBUTING.md` | Linked from root `README.md`, `CONTRIBUTING.md`, and translated READMEs |
| `binder/README.md` (`ALL-CONTRIBUTORS-LIST` block) | Contributor sync automation (`update-contributors.yml` via `projects.json`) |

## Related Documentation

- [BINDER.md](BINDER.md) — Daily command reference, check groups, and pre-commit mapping
- [`binder/cli/README.md`](../cli/README.md) — Check implementation conventions, script ownership, and three-layer EPUB defense
- [BUILD.md](BUILD.md) — Local environment setup across Linux, macOS, and Windows
- [CONTAINER_BUILDS.md](CONTAINER_BUILDS.md) — Pre-built Linux and Windows Docker build containers
- [LAYOUT_CHAPTER_BUILDS.md](LAYOUT_CHAPTER_BUILDS.md) — Mapped single-chapter PDF proofs using full-volume `.aux` files
- [LEGO_CELLS.md](LEGO_CELLS.md) — Authoring and auditing contract for inline `{python}` calculation cells
