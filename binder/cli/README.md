# MLSysBook CLI (`binder/cli`) — Implementation & Check Conventions

The `./binder/binder` CLI is the **single source of truth** for building, checking, fixing, and formatting MLSysBook across all four volumes (`books/vol1`–`books/vol4`). Every `book-check-*` pre-commit hook dispatches through `./binder/binder check <group>` (enforced by `binder/cli/checks/binder_canonical.py`); CI invokes the same commands.

- **Architecture & module layout:** [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — directory tree, check architecture & batched pre-commit runner, `--timing` profiling, content-addressed check caching (`BINDER_NO_CACHE=1`), and `repo2docker` constraints.
- **User-facing command reference:** [`binder/docs/BINDER.md`](../docs/BINDER.md) — command taxonomy, check/fix tables, pre-commit mapping, and examples.
- **Book-owned config, rules, and baselines:** [`books/config/binder/README.md`](../../books/config/binder/README.md) — mapping of `binder.yaml`, `rules/`, and `baselines/`.

This file covers check implementation conventions, script ownership rules, pre-commit integration, and the three-layer EPUB defense.

## Check Implementation Layout

**Goal:** every `./binder/binder check …` scope is backed by code under `binder/cli/`, not by loading arbitrary scripts from `binder/tools/` at runtime. See [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md#module-layout) for the full module tree (`main.py`, `core/`, `commands/`, `layout/`, `checks/`, `data/`).

| Layer | Location | Status |
|-------|----------|--------|
| **Router + inline checks** | `binder/cli/commands/validate.py` | Registers all check groups and scopes (`default=True` curated gates + `default=False` opt-in scopes; run `./binder/binder check` for the live inventory) |
| **Batched pre-commit runner** | `binder/cli/commands/_precommit_runner.py` | `SCOPE_SPECS`, `Locality` tiers, `CorpusCache`, and `StagedPartition` escalation powering `book-check-all` |
| **Extracted check modules** | `binder/cli/checks/*.py` | Standalone modules; preferred home for new checks and migrations (note: the six extracted `*_checks.py` domain suites currently still take `vc` (`ValidateCommand`), with migration to a narrow `CheckContext` tracked in [`ARCHITECTURE.md`](../docs/ARCHITECTURE.md#next-architectural-milestone)) |
| **PDF layout helpers** | `binder/cli/layout/*.py` | Extracted PDF source mapping (`source_map.py`) and table-audit/contact-sheet helpers (`table_audit.py`) |
| **Compiler check catalog** | `binder/cli/data/` | `check_catalog.yaml` (Binder check/error-code catalog; book-owned editorial rules and baselines live in [`books/config/binder/`](../../books/config/binder/README.md)) |
| **Shared primitives** | `binder/cli/commands/_epub_checks.py`, `_index_checks.py`, `_pdf_checks.py`, `_registry_checks.py`, `reference_check.py`, `binder/cli/core/*.py` | Native CLI modules |
| **Fix / maintenance** | `binder/cli/commands/maintenance.py` | Self-contained (`glossary`, `images`, `repo-health`, `headers`, `footnotes`, `bib`) |

**Anti-pattern (being phased out):** `importlib` or `subprocess` calls from Binder into `binder/tools/scripts/*.py`. Older files may remain temporarily as standalone CLIs, but Binder-owned behavior belongs in `binder/cli/checks/` or `binder/cli/core/` and should be imported directly.

**Representative native check modules:**

- `cli --scope contract` → `binder/cli/checks/cli_contract.py`
- `cli --scope binder-canonical` → `binder/cli/checks/binder_canonical.py`
- `cli --scope boundary` → `binder/cli/checks/binder_boundary.py`
- `math --scope canonical` → `binder/cli/checks/math_canonical.py`
- `math --scope multiplier-style` → `binder/cli/checks/math_multiplier_style.py`
- `code --scope lego-dead-code` → `binder/cli/checks/lego_dead_code.py`
- `bib --scope hygiene|style` → `binder/cli/checks/bib_lint.py`
- `bib mechanical` → `binder/cli/core/bib_mechanical.py`
- `clean artifacts` → `binder/cli/core/artifacts.py`

**Still transitional:** `bib update` (betterbib helper), several table/image scopes, spelling scopes, and `binder/tools/audit/checks/` adapters. Bib publication scopes (`hygiene`, `style`, `integrity`, `orphans`, `key-content`) run through Binder and emit `ValidationIssue` records directly.

## Script Ownership Rules

1. User-facing book automation belongs in Binder (`build`, `preview`, `check`, `format`, `fix`, `bib`, `notation`, `headings`, `layout`, `render`, `audit`, `info`, `release`, `clean`, `reset`, `doctor`, `debug`). See the full command taxonomy in [`binder/docs/BINDER.md`](../docs/BINDER.md#public-api-policy). Standalone taxonomy commands (`check`, `build`, `coverage`, `agreement`) belong to `./taxonomy/taxonomy` and `taxonomy/scripts/`; Binder validates only chapter `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`.
2. Pre-commit and CI integrations must call `./binder/binder ...` for book workflows. Do not add new hooks that invoke `python3 binder/tools/...` directly (`./binder/binder check cli --scope binder-canonical` blocks this).
3. Standalone scripts under `binder/tools/` are allowed only when they are:
   - Quarto pre/post-render hooks invoked by Quarto itself;
   - cross-repository or shared-site tools outside the book CLI's ownership;
   - explicitly documented one-off research or release audit tools;
   - temporary migration shims with a documented removal path.
4. New checks start in `binder/cli/checks/` unless they are tiny enough to keep as an inline `_run_*` method in `binder/cli/commands/validate.py`.

## Layout Implementation Contract

`binder/cli/commands/layout.py`, `binder/cli/commands/layout_chapter.py`, and `binder/cli/layout/` (`source_map.py`, `table_audit.py`) own both the high-level auto-layout planner and the low-level PDF scanners (`check`, `margins`, `overlaps`, `collisions`, `release`, `tables`, `purpose`, `chapter`). Avoid one-off scripts for layout repair logic.

- The planner emits rows with `phase`, `channel`, `strategy`, `confidence`, `automatable`, `deferred`, `ready`, source coordinates, and `suggested_fix`.
- `1-main-flow` is always repaired before `2-margin-calibration`; margin rows are deferred while main prose flow is still moving.
- Source-writing should be explicit and iterative: plan, apply only ready high-confidence rows in the active phase, rebuild, and re-plan.

## Validation Registry & Scope Rules

All validation dispatches through `ValidateCommand.GROUPS` in `binder/cli/commands/validate.py` (run `./binder/binder check` for the live group and scope catalog).

```bash
./binder/binder check <group>                  # default=True scopes only
./binder/binder check <group> --scope <name>   # one specific scope
./binder/binder check <group> --all-scopes     # every scope, including default=False
./binder/binder check all --vol1 --timing      # curated scopes with per-scope timings
./binder/binder check <group> help             # per-group scope listing + catalog codes
BINDER_NO_CACHE=1 ./binder/binder check code   # bypass content-addressed check cache
```

`./binder/binder check` (no args) prints the live group catalog; scopes marked with `*` are `default=False` (opt-in only).

### Bibliography Checks

Bibliography publication gates live under `./binder/binder check bib`:

- `hygiene`: §5 BibTeX schema and MIT Press field hygiene.
- `style`: baseline-ratcheted metadata warnings/info (title case, initials-only authors, missing journal volumes, acronym-only venues, non-canonical publishers).
- `integrity`: every book citation resolves in the bibliography used for that volume; cross-volume leaks fail even if the key exists elsewhere.
- Opt-in cleanup scopes: `orphans` (unused entries), `key-content` (citekey author/year drift), `links`, and `verify`.

`hygiene` and `style` use reviewed baselines (`books/config/binder/baselines/bib_lint_baseline.json` and `books/config/binder/baselines/bib_lint_style_baseline.json`) so documented legacy debt does not block commits while new regressions fail.

### Default vs. Opt-In Scopes

A scope is `default=True` when it should run on every commit. Mark a scope `default=False` when:

1. It currently has unresolved corpus debt on `dev` (use `--scope` to clean up, then flip to `default=True`).
2. It is intentionally heavy or depends on external tools or network calls (`math/render-audit`, `references/hallucinator`, `spelling/*` requiring `aspell`, `epub/smoke`, `epub/epubcheck` requiring Java).
3. It is wired as a manual-stage pre-commit hook (for example `book-check-math-render-audit`).

Flipping `default=False` → `default=True` in `binder/cli/commands/validate.py` (and registering the scope in `SCOPE_SPECS` inside `binder/cli/commands/_precommit_runner.py`) ships the scope to pre-commit and CI without editing `.pre-commit-config.yaml`.

## Pre-Commit Integration

All book hooks in `.pre-commit-config.yaml` route through `./binder/binder`. Chapter formatters and validators run batched inside one Python process each so commits stay fast, while individual groups remain callable via `./binder/binder check <group>` or `./binder/binder check pre-commit --group <group> <files...>`:

```yaml
- id: book-format-all
  entry: ./binder/binder format pre-commit
  language: system
  pass_filenames: true
  files: ^books/.*\.qmd$

- id: book-check-all
  entry: ./binder/binder check pre-commit
  language: system
  pass_filenames: true
  require_serial: true
```

Notable hooks documented inline in `.pre-commit-config.yaml`:

- **Consolidated QMD formatter (`book-format-all`)** — runs `./binder/binder format pre-commit` on staged `.qmd` files in deterministic order (`python`, `blanks`, `lists`, `percent-tables`, `mitpress-terms`, `prettify`).
- **Consolidated chapter validator (`book-check-all`)** — runs `./binder/binder check pre-commit` with a shared `CorpusCache` and per-scope locality tiers (`FILE_LOCAL`, `VOLUME_LOCAL`, `CORPUS_GLOBAL`), covering all default QMD, concept-map, figure-explore, and data-provenance checks in one process.
- **CLI contract hook (`book-check-cli-contract`)** — runs `./binder/binder check cli` (`contract`, `volume-entrypoints`, `binder-canonical`, `boundary`) to guard help text, removed aliases, the front-door rule, and the `binder/` vs. `books/` boundary.
- **Specialized non-QMD and cross-package hooks** — `book-check-images` (raster/SVG asset checks), `book-check-figure-print-scale-all` (matplotlib style/plotter changes), `book-check-bib` and `book-check-bib-verify` (`.bib` semantics and SHA-256 ledger), `book-check-case-studies` (`.bib` edits), `book-check-units-physics` (`mlsysim` physics tests), `book-check-epub` (SVG/BibTeX EPUB hygiene), and `mlsysim-check-registry-gates` (`check registry --scope tests`). Outside Binder, `taxonomy-check` runs the standalone `./taxonomy/taxonomy check --files` CLI.

See the complete pre-commit mapping in [`binder/docs/BINDER.md`](../docs/BINDER.md#pre-commit--binder-mapping).

## Adding a New Check

See the step-by-step checklist in [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md#adding-a-new-check-scope). In short:

1. Implement the check in `binder/cli/checks/<name>.py` with bad/good source examples for every error code in the module docstring.
2. Add a `_run_<scope>` runner and `Scope(...)` registration in `ValidateCommand.GROUPS` inside `binder/cli/commands/validate.py`.
3. Register its `Locality` (`FILE_LOCAL`, `VOLUME_LOCAL`, `CORPUS_GLOBAL`, or `SPECIALIZED_HOOK`) and any `StagedPartition` escalation triggers in `SCOPE_SPECS` inside `binder/cli/commands/_precommit_runner.py` (required for every `default=True` scope).
4. Add the scope description and emitted error codes to `binder/cli/data/check_catalog.yaml` so `./binder/binder check <group> help` and suggestion enrichment match live output.
5. Add passing and failing unit tests in `binder/tests/`, and document user-facing examples in [`binder/docs/BINDER.md`](../docs/BINDER.md#example-rich-check-docs).
6. Verify with `./binder/binder check <group> --scope <name> --timing`, `./binder/binder check cli`, and `pytest binder/tests/test_precommit_runner.py`.

## EPUB Checks — Three Layers, One CLI Surface

EPUB validation runs in three layers inside Binder so developers and CI exercise identical code paths:

```bash
./binder/binder check epub                       # default scope only (hygiene)
./binder/binder check epub --all-scopes          # all three layers (hygiene + smoke + epubcheck)
./binder/binder check epub --scope hygiene       # layer 1 — source-level, pre-commit grade
./binder/binder check epub --scope smoke         # layer 2 — built-EPUB reader compat (no Java)
./binder/binder check epub --scope epubcheck     # layer 3 — post-build W3C validator
./binder/binder check epub --scope epubcheck \
    --max-fatal 0 --max-errors 0                 # tighten thresholds (CI-style)
./binder/binder check epub --json                # machine-readable output (tools, CI)
```

Implementation: `binder/cli/commands/validate.py` (`_run_epub_hygiene`, `_run_epub_smoke`, `_run_epubcheck`) and shared primitives in `binder/cli/commands/_epub_checks.py`.

### Layer 1 — `hygiene` (default; source-level, fast)

Runs in <1s across SVG and BibTeX files under `books/`. No EPUB build required. Wired into the pre-commit hook `book-check-epub` (`./binder/binder check epub`).

| Code | What it catches | Symptom at epubcheck time |
|---|---|---|
| `svg-c0` | C0 control characters (U+00–U+1F except TAB/LF/CR) inside SVG `aria-label="..."` values. | `FATAL(RSC-016)` — EPUB fails to load in Kindle and ClearView. |
| `svg-dupe-marker` | Duplicate `<marker id="X"/>` inside a single SVG's `<defs>`. | `ERROR(RSC-005)` — figure may not render. |
| `bib-url-escape-underscore` | `\_` inside a `url=` or `http`-bearing `doi=` BibTeX field. | `ERROR(RSC-020)` — reader URL validator rejects the href. |
| `bib-url-escape-percent` | `\%` inside the same URL fields. | `ERROR(RSC-020)`. |
| `bib-url-raw-angle` | Raw `<` or `>` inside URL fields. | `ERROR(RSC-020)`. |

Auto-repair mechanical source issues with `./binder/binder check epub --scope hygiene --fix`, or fix them at source (remove C0 bytes from matplotlib titles, deduplicate SVG `<marker>` definitions, or unescape BibTeX `url` fields).

### Layer 2 — `smoke` (opt-in; built-EPUB, no Java)

Runs in <1s against built EPUBs under `books/_build/epub-vol*/`. Catches reader-compatibility defects that W3C `epubcheck` permits under EPUB 3 but older hardware readers reject:

| Code | What it catches | Symptom |
|---|---|---|
| `smoke-css-custom-property-decl` | `--var-name: value;` declarations in packaged CSS. | Pre-2023 ClearView/Tolino firmware silently fails to load the EPUB. |
| `smoke-css-custom-property-use` | `var(--x)` references. | Affected readers fall back to default styling. |
| `smoke-external-resource` | `src="https://..."` / `<link href="https://...">` in XHTML. | Offline e-readers show broken-image icons. |

Useful locally when Java is unavailable; Layers 1 and 2 together provide substantial offline coverage.

### Layer 3 — `epubcheck` (opt-in; built-EPUB, full W3C spec)

Runs W3C `epubcheck` against built EPUBs under `books/_build/epub-vol*/`. Emits `ValidationIssue` records (plus GitHub Actions `::error` annotations in CI). Requires the `epubcheck` Python package (in `binder/tools/dependencies/requirements.txt`) and a Java runtime (JRE 8+). If unavailable, Binder emits `epubcheck-missing` with install instructions rather than silently passing.

Two threshold modes:

- **Flat thresholds:** `--max-fatal N` (default `0`) and `--max-errors N` (default unlimited).
- **Baseline ratchet (CI default):** `--baseline books/config/binder/baselines/epubcheck-baseline.json` fails only when per-volume counts increase past the baseline. Update after intentional cleanup with `--update-baseline` and commit the updated JSON in the same PR.

### Defense in Depth & Workflow Integration

Rendered EPUBs also run through Quarto's post-render sanitizer (`books/shared/scripts/epub_postprocess.py`), which cleans bare `<br>` tags, HTML comment `--` sequences, SVG C0 characters, and nav `mathml` properties.

1. **Commit:** `book-check-epub` runs `./binder/binder check epub` (`hygiene` only) on SVG/BibTeX changes.
2. **Local build:** `./binder/binder build epub --vol1` (through `--vol4`) runs hygiene preflight, Quarto render, `books/shared/scripts/epub_postprocess.py`, and smoke + epubcheck post-flight.
3. **CI:** `.github/workflows/book-validate-dev.yml` runs `./binder/binder check epub --scope epubcheck --baseline books/config/binder/baselines/epubcheck-baseline.json`.
4. **Escape hatches (loud warnings printed):** `--skip-hygiene` bypasses pre-render hygiene; `--skip-validate` bypasses post-render smoke/epubcheck.
5. **Onboarding:** `./binder/binder doctor` reports Java, `epubcheck`, built EPUBs, and source hygiene in one diagnostic view.
