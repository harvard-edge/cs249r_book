# Binder Architecture

**Binder** (`./binder/binder`) is MLSysBook's book compiler — the build, formatting, and validation toolchain for the four-volume *Machine Learning Systems* textbook (`books/vol1`–`books/vol4`, 71 numbered chapters) and its shared bibliography (`bibs/`). It provides a single CLI contract shared by local authors, `.pre-commit-config.yaml` hooks, CI workflows, and editor integrations.

**Scope boundary (Books + Bibliography only):** Binder is purpose-built for compiling and validating MLSysBook (`books/` + `bibs/`), not a generic multi-project runner. It consumes `mlsysim` (analytical simulator and constants registry) and `mlsys_taxonomy` (`taxonomy/`) strictly as read-only external inputs. Standalone taxonomy operations (`check`, `build`, `coverage`, `agreement`, `refresh`, `audit`) belong to `taxonomy/` (`./taxonomy/taxonomy` and `taxonomy/scripts/`); Binder only validates chapter-level `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`.

For daily command usage and flag references, see [BINDER.md](BINDER.md). For local environment setup and container builds, see [BUILD.md](BUILD.md) and [CONTAINER_BUILDS.md](CONTAINER_BUILDS.md).

## Module Layout

```text
binder/
├── binder                      # Executable launcher; places repo root on sys.path and invokes binder.cli.main:main
├── postBuild                   # mybinder.org (repo2docker) hook for TinyTorch notebooks
├── requirements.txt            # mybinder.org (repo2docker) Python dependencies for TinyTorch
├── cli/
│   ├── main.py                 # Top-level CLI router, help tables (--help/-h/help), Rich UI
│   ├── core/                   # Shared primitives (config, project_config, discovery, errors,
│   │                           # parallel worktrees, process, workspace, catalog,
│   │                           # bib gateway/mechanical/parser/sync_preserve, cli_args,
│   │                           # pdf, qmd, volume_index, validation_types, heading_case)
│   ├── commands/               # Subcommand handlers (build, preview, validate, _precommit_runner,
│   │                           # _validation_targets, formatting, maintenance, bib, layout,
│   │                           # layout_chapter, render, audit, info, headings, release, reset,
│   │                           # clean, debug, doctor)
│   ├── layout/                 # Modular PDF layout helpers (source_map.py, table_audit.py)
│   ├── checks/                 # All native check modules (canonical home for checks, including
│   │                           # cli_contract.py, binder_canonical.py, binder_boundary.py,
│   │                           # _epub_checks.py, _index_checks.py, _pdf_checks.py,
│   │                           # _registry_checks.py, reference_check.py, and domain *_checks.py)
│   └── data/                   # Compiler check catalog (check_catalog.yaml — all 28 groups)
├── docker/                     # Linux (Ubuntu 24.04) and Windows Server 2022 build containers
├── docs/                       # Maintainer and author documentation
├── tests/                      # Pytest suite covering CLI contracts, checks, and build mechanics
├── tools/                      # Production scripts, dependency manifests, figure helpers, audit tools
└── vscode-ext/                 # VS Code / Cursor extension wrapping Binder commands
```

### Layer Responsibilities

| Layer | Location | Responsibility |
|-------|----------|----------------|
| Launcher | `binder/binder` | Strips `binder/` from `sys.path`, places the repository root on `sys.path`, and invokes `binder.cli.main:main`. |
| Router | `binder/cli/main.py` | Configures `TEXINPUTS` (`books/assets/tikz//`) so TeX resolves shared figure assets, parses command dispatch (`--help`, `-h`, `help`, and subcommands) via canonical `binder.cli.*` imports, delegates to command classes, and manages exit codes. |
| Core primitives | `binder/cli/core/` | Stateless and stateful build helpers: Quarto config activation (`config.py`), book config/baseline path resolution (`project_config.py`), volume/chapter resolution (`discovery.py`), shared CLI exceptions (`errors.py`), subprocess groups (`process.py`), disposable git worktrees (`workspace.py`, `parallel.py`), catalog loading (`catalog.py`), bibliography helpers (`bib_gateway.py`, `bib_mechanical.py`, `bib_parser.py`, `bib_sync_preserve.py`), QMD/PDF/CLI-arg helpers (`qmd.py`, `pdf.py`, `cli_args.py`), shared validation types (`validation_types.py`), and heading-case rules (`heading_case.py`). |
| Command handlers | `binder/cli/commands/` | Subcommand workflows: rendering (`build.py`, `preview.py`, `debug.py`), check routing (`validate.py` plus `_precommit_runner.py` and `_validation_targets.py`), auto-formatting (`formatting.py`), repairs (`maintenance.py`), PDF layout (`layout.py`, `layout_chapter.py`), and release/info utilities. |
| PDF layout helpers | `binder/cli/layout/` | Extracted PDF layout modules used by `layout.py`: PDF-to-QMD source mapping (`source_map.py`) and table-only PDF audit/contact-sheet rendering (`table_audit.py`). |
| Check implementations | `binder/cli/checks/` | Pure-Python check modules returning structured violations, imported by `validate.py`. Includes focused standalone checks (`cli_contract.py`, `binder_canonical.py`, `binder_boundary.py`, `concept_maps.py`, `math_canonical.py`, `math_multiplier_style.py`, `bib_lint.py`, `figure_data_provenance.py`, `notation_strict.py`, `_epub_checks.py`, `_index_checks.py`, `_pdf_checks.py`, `_registry_checks.py`, `reference_check.py`, etc.) and the six extracted domain check suites (`bib_checks.py`, `figures_checks.py`, `footnotes_checks.py`, `markup_checks.py`, `refs_checks.py`, `structure_checks.py`), which currently still receive `vc` (`ValidateCommand`) as their host handle (see [Next Architectural Milestone](#next-architectural-milestone)). |
| Compiler check catalog | `binder/cli/data/` | Binder's own check and error-code catalog (`check_catalog.yaml`), covering all 28 check groups. Book-owned editorial rules (`abbreviations.yaml`, `heading_rules.yaml`, `concept_terms.yaml`, allowlists) and ratchet baselines live under [`books/config/binder/`](../../books/config/binder/README.md). |
| Supporting tools | `binder/tools/` | Production dependency manifests (`binder/tools/dependencies/`), figure style re-export (`binder/tools/figures/style.py`), audit ledgers/scripts (`binder/tools/audit/`), and generation/release helpers (`binder/tools/scripts/`). |

### Command Dispatch Surface

`binder/cli/main.py` dispatches top-level verbs (plus `--help`, `-h`, and `help`) to dedicated command handlers:

| Verb(s) | Implementation Home | Role |
|---------|---------------------|------|
| `build`, `preview`, `debug` | `binder/cli/commands/build.py`, `preview.py`, `debug.py` | Render HTML/PDF/EPUB across `vol1`–`vol4`, live-reload chapters, and bisect build failures. |
| `check` *(alias: `validate`)* | `binder/cli/commands/validate.py` + `_precommit_runner.py` + `binder/cli/checks/` | Read-only validation across check groups and scopes (run `./binder/binder check` for the live catalog); pre-commit and CI gate surface. |
| `format` | `binder/cli/commands/formatting.py` | Deterministic source formatters (`blanks`, `python`, `lists`, `divs`, `tables`, `prettify`, `percent-tables`, `mitpress-terms`, `all`) with `--check` dry-run mode. |
| `fix` *(alias: `maintain`)* | `binder/cli/commands/maintenance.py` | Targeted maintenance and repairs (`glossary`, `images`, `repo-health`, `headers`, `footnotes`, `bib`). |
| `bib` | `binder/cli/commands/bib.py`, `binder/cli/core/bib_gateway.py`, `binder/cli/core/bib_mechanical.py` | Bibliography mechanical fixes, normalization, sync, cleanup, and metadata updates. |
| `notation`, `headings` | `binder/cli/checks/notation_strict.py`, `binder/cli/commands/headings.py` | Symbol/notation registry queries and headline-case audits/repairs. |
| `layout`, `render`, `audit` | `binder/cli/commands/layout.py`, `layout_chapter.py`, `binder/cli/layout/`, `render.py`, `audit.py` | PDF layout diagnostics, mapped chapter proofs, derived plot galleries, and ledgered verification audits. |
| `info`, `release` | `binder/cli/commands/info.py`, `binder/cli/commands/release.py` | Read-only book inventories and release readiness verification. |
| `clean`, `reset`, `switch`, `setup`, `doctor`, `list`, `status` | `binder/cli/commands/clean.py`, `reset.py`, `doctor.py`, `maintenance.py`, `binder/cli/main.py` | Workspace hygiene, generated YAML recovery, environment setup, and chapter discovery. |

> [!NOTE]
> Taxonomy commands (`check`, `build`, `coverage`, `agreement`, `refresh`, `audit`) are no longer routed through Binder. Run the standalone `./taxonomy/taxonomy` CLI (backed by `taxonomy/scripts/` and `taxonomy/src/`) for taxonomy operations; Binder validates only chapter `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`.

### Next Architectural Milestone

Two known structural debts remain inside Binder and are tracked explicitly rather than papered over:

1. **Narrow `CheckContext` for extracted domain suites:** The six extracted domain modules in `binder/cli/checks/` (`bib_checks.py`, `figures_checks.py`, `footnotes_checks.py`, `markup_checks.py`, `refs_checks.py`, `structure_checks.py`) still receive `vc` (`ValidateCommand`) as their host parameter rather than a narrow read-only `CheckContext` protocol (exposing only target resolution, `CorpusCache`, and config accessors). Migrating these six modules to `CheckContext` will fully decouple check execution from `ValidateCommand`.
2. **Dissolving remaining `binder/tools/` coupling:** A shrinking set of checks and subcommands still reach into `binder/tools/` helpers. The remaining coupling is ratcheted down by `binder/tests/test_monorepo_boundaries.py` so no new cross-layer imports can sneak back in while legacy adapters are retired.

## Check Architecture and Batched Pre-Commit Runner

All read-only validation runs through `./binder/binder check <group>` (`binder/cli/commands/validate.py`). Checks are organized as a two-level registry in `ValidateCommand.GROUPS`:

- **Groups** (`cli`, `refs`, `labels`, `headers`, `bib`, `footnotes`, `figures`, `markup`, `prose`, `punctuation`, `numbers`, `math`, `structure`, `code`, `tables`, `listings`, `index`, `images`, `json`, `units`, `notation`, `spelling`, `epub`, `pdf`, `registry`, `sources`, `references`, `content`).
- **Default vs. opt-in scopes:** `default=True` scopes are curated gates run by `./binder/binder check <group>` and pre-commit; `default=False` scopes are heavy or opt-in checks invoked via `--scope <name>` or `--all-scopes`.

Run `./binder/binder check` with no arguments for the live group/scope inventory, or `./binder/binder check <group> help` for one group's scopes and documented error codes.

### Single-Process Pre-Commit Runner (`_precommit_runner.py`)

`binder/cli/commands/_precommit_runner.py` powers `./binder/binder check pre-commit` (invoked by the consolidated `book-check-all` pre-commit hook). Rather than spawning one Python process per check group, it loads each file once into a shared `CorpusCache` and routes every scope declaratively through `SCOPE_SPECS`:

- **`Locality` tiers:**
  - `FILE_LOCAL` — scans only the staged files matching the scope's target class.
  - `VOLUME_LOCAL` — expands to every chapter in the touched volume(s) (e.g., `refs:margin-pointers`, `structure:concept-maps`, `index` cross-checks).
  - `CORPUS_GLOBAL` — scans all volumes because cross-volume collisions or references can break (e.g., `labels:duplicates`, `labels:orphans`, `headers:unnumbered-target`).
  - `SPECIALIZED_HOOK` — intentionally owned by a dedicated hook in `.pre-commit-config.yaml` (e.g., `book-check-cli-contract`, `book-check-bib`, `book-check-images`, `book-check-epub`) or post-build gates.
- **`StagedPartition` escalation:** partitions staged paths into typed buckets (chapter QMDs, concept maps, quizzes, datasets, rules, baselines) and escalates affected `FILE_LOCAL` scopes to volume or corpus scope whenever a shared rule, baseline, manifest, or checker implementation changes (for example `books/config/binder/binder.yaml` escalates to full corpus; `rules/heading_rules.yaml` escalates `headers:case`; `baselines/captions_baseline.json` escalates caption gates).

`validate_scope_specs()` fails tests if any `default=True` scope in `ValidateCommand.GROUPS` is missing from `SCOPE_SPECS`.

### Diagnostic Contract

Every check emits `ValidationIssue` records containing:

- `file` and `line` — exact source coordinate to edit;
- `code` — stable machine-readable error code;
- `message` — one-sentence diagnosis;
- `context` — offending source snippet (`source:` in human output);
- `suggestion` — rewrite guidance (`fix:` in human output), enriched from `binder/cli/data/check_catalog.yaml` via `binder/cli/core/catalog.py` when a matching code entry exists.

Pass `--json` for structured machine-readable output (suitable for CI and automated repair loops).

## Adding a New Check Scope

Checks are moving into [`binder/topics/`](../topics/README.md), one folder per subject. If the subject already has a folder there, follow that README; it needs no edit to `validate.py` or `_precommit_runner.py`. Otherwise use the steps below.

Follow this workflow so implementation, catalog metadata, CLI help, and tests stay synchronized:

1. **Create a focused check module** under `binder/cli/checks/<name>.py`. Document every emitted error code with bad and good source examples in the module docstring. Keep pure parsing/validation logic decoupled from console printing so unit tests can import it directly.
2. **Wire a runner and scope** in `binder/cli/commands/validate.py`:
   - Add a `_run_<scope>(self, ...)` method returning `ValidationRunResult` with `ValidationIssue` items.
   - Register `Scope("<scope-name>", "_run_<scope>", default=...)` in the matching group of `ValidateCommand.GROUPS`. Use `default=False` if the check is expensive, requires optional external tools, or has existing corpus debt; flip to `default=True` once clean.
3. **Register pre-commit locality** in `SCOPE_SPECS` inside `binder/cli/commands/_precommit_runner.py` (required for every `default=True` scope):
   - Assign its `Locality` (`FILE_LOCAL`, `VOLUME_LOCAL`, `CORPUS_GLOBAL`, or `SPECIALIZED_HOOK`), target file class, and any `StagedPartition` escalation trigger (`escalate_on=...`) if a rule/baseline/checker file change should widen its scan.
4. **Register catalog metadata** in `binder/cli/data/check_catalog.yaml`:
   - Add the scope summary under its group and register each emitted error `code` with a concise fix hint so `./binder/binder check <group> help` and suggestion enrichment stay aligned with live emitted codes.
5. **Add unit tests** in `binder/tests/` (using shared fixtures from `binder/tests/conftest.py`):
   - Include at least one failing fixture (asserting the exact error `code` and line) and one passing control fixture.
   - Run `pytest binder/tests/test_precommit_runner.py` alongside your new test module to verify `SCOPE_SPECS` coverage and assertions pass.
6. **Verify end-to-end through Binder**:
   ```bash
   ./binder/binder check <group> --scope <scope-name> --timing
   ./binder/binder check cli
   ```
   Because `book-check-all` in `.pre-commit-config.yaml` dispatches through `./binder/binder check pre-commit` using `SCOPE_SPECS`, any new `default=True` scope enters pre-commit automatically without adding a new hook entry (add a separate hook only for specialized non-QMD triggers).

## Performance Profiling (`--timing`) and Content-Addressed Caching

### Profiling Check Latency (`--timing`)

Every `ValidationRunResult` records per-scope wall-clock runtime (`elapsed_ms`). Passing `--timing` to `./binder/binder check` displays per-scope timings (sorted slowest-first) even when every scope passes, and includes timing breakdowns in `--json` output:

```bash
./binder/binder check all --vol1 --timing
./binder/binder check prose --path books/vol1/08_training/08_training.qmd --timing
```

Use `--timing` to locate slow scopes before optimizing regex walks, YAML loads, or pre-commit hooks.

### Content-Addressed Check Caching (`BINDER_NO_CACHE=1`)

Binder uses per-file content-addressed caching in the two heaviest execution checks — `code:exec` (`binder/cli/checks/code_exec.py`) and `figures:print-scale` (`binder/cli/checks/figure_print_scale.py`) — hashing target file contents together with relevant inputs so repeated runs over unchanged chapters return cached pass/fail results without re-executing Python cells or re-rendering figures.

Set `BINDER_NO_CACHE=1` to bypass that per-file cache and force a fresh run (useful when profiling cold runtime with `--timing`, debugging nondeterministic behavior, or verifying CI parity):

```bash
BINDER_NO_CACHE=1 ./binder/binder check code --vol1 --timing
BINDER_NO_CACHE=1 ./binder/binder check figures --scope print-scale --vol1 --timing
```

## Binder-as-Front-Door Pre-Commit Rule

`binder/cli/checks/binder_canonical.py` powers `./binder/binder check cli --scope binder-canonical` (invoked by pre-commit hook `book-check-cli-contract`).

The invariant: **every local pre-commit hook in `.pre-commit-config.yaml` whose `files:` pattern targets `books/` must dispatch through `./binder/binder`, not invoke a raw script directly.**

- Local hooks outside book content (such as repo-wide link checkers or non-book subprojects) and third-party hooks (such as `codespell` or `ruff`) are exempt.
- Standalone files under `binder/tools/` are allowed only for dependency manifests, figure/notation runtime helpers, explicitly documented audit/generation/release scripts, or ratcheted migration shims (Quarto hooks live in `books/shared/` and cross-site utilities live in `shared/scripts/` or `scripts/`).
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
- `binder/cli/checks/binder_boundary.py` (`./binder/binder check cli --scope boundary`) guards the compiler/book boundary and hygiene invariants:
  - `BINDER-BOUND-001` — only allowlisted compiler metadata files may live under `binder/`; book-owned rules, baselines, and datasets belong under `books/config/binder/` or `books/`.
  - `BINDER-BOUND-002` — no pre-migration legacy rule, baseline, or manifest paths remain on disk.
  - `BINDER-BOUND-003` — `repo2docker` coexistence rules (no root `.binder/` and no competing configuration files directly under `binder/`).
  - `BINDER-BOUND-004` — no git-tracked scratch or audit artifacts under `binder/.layout/`, `binder/tools/audit/artifacts/`, or `binder/tools/audit/out/`.
  - `BINDER-BOUND-005` — validates `books/config/binder/binder.yaml` structure, supported `schema_version`, repo-root path containment (blocking absolute or escaping paths), and verifies every declared path exists on disk.
  - `BINDER-BOUND-006` — public privacy guard scanning tracked files under `binder/` to block private AI assistant configuration references from leaking into public compiler files.
- `binder/tests/test_monorepo_boundaries.py` ratchets cross-subsystem boundaries so Binder stays scoped to `books/` + `bibs/` (consuming `mlsysim` and `taxonomy/` read-only) and remaining `binder/tools/` dependencies only shrink over time.

## Critical Constraint: `mybinder.org` / `repo2docker` Coexistence

[repo2docker](https://repo2docker.readthedocs.io/) (the build engine behind `mybinder.org` for TinyTorch "Launch Binder" buttons) reads cloud-image configuration from a repository's top-level `binder/` directory. Two files in `binder/` belong to that cloud contract:

- `binder/postBuild` — installs `tinytorch` and generates stubbed student notebooks.
- `binder/requirements.txt` — Python dependencies for the TinyTorch cloud environment (kept synchronized with `tinytorch/pyproject.toml`).

**Never violate these two rules:**

1. **Do not create a `.binder/` directory at the repository root.** `repo2docker` refuses to build a repository when both `binder/` and `.binder/` exist.
2. **Do not add competing `repo2docker` configuration files at `binder/` root** (`environment.yml`, `Dockerfile`, `apt.txt`, `runtime.txt`, `start`, `Pipfile`, or `install.R`, or toolchain entries inside `binder/requirements.txt`). Book toolchain dependencies live in `binder/tools/dependencies/` and container definitions live in `binder/docker/`.

## External Coupling Boundaries

Several paths inside `binder/` are directly referenced outside the CLI (by GitHub Actions workflows, pre-commit hooks, chapter `.qmd` files, root docs, or TinyTorch). Do not move or rename these without updating all callers across the repository:

| Path | External Callers |
|------|------------------|
| `binder/binder` | CI build/validate workflows, `.pre-commit-config.yaml` hooks, `binder/vscode-ext/`, local authors |
| `binder/postBuild`, `binder/requirements.txt` | `mybinder.org` (`repo2docker`) for TinyTorch notebooks |
| `binder/tools/figures/style.py` | Imported directly by chapter `.qmd` cells (`from binder.tools.figures import style`) and container preflight |
| `binder/tools/dependencies/requirements.txt`, `binder/tools/dependencies/requirements.lock.txt` | Root `requirements.txt`, CI dependency lock/validate workflows, Dockerfiles |
| `binder/docker/linux/Dockerfile`, `binder/docker/windows/Dockerfile` | Container build and weekly rebuild workflows |
| `binder/docs/CONTRIBUTING.md` | Linked from root `README.md`, `CONTRIBUTING.md`, and translated READMEs |

## Related Documentation

- [`books/config/binder/README.md`](../../books/config/binder/README.md) — Book-owned `binder.yaml`, editorial rules, and ratchet baselines
- [BINDER.md](BINDER.md) — Daily command reference, check groups, and pre-commit mapping
- [`binder/cli/README.md`](../cli/README.md) — Check implementation conventions, script ownership, and three-layer EPUB defense
- [BUILD.md](BUILD.md) — Local environment setup across Linux, macOS, and Windows
- [CONTAINER_BUILDS.md](CONTAINER_BUILDS.md) — Pre-built Linux and Windows Docker build containers
- [LAYOUT_CHAPTER_BUILDS.md](LAYOUT_CHAPTER_BUILDS.md) — Mapped single-chapter PDF proofs using full-volume `.aux` files
- [LEGO_CELLS.md](LEGO_CELLS.md) — Authoring and auditing contract for inline `{python}` calculation cells
