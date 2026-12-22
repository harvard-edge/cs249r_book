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
| **Extracted check modules** | `binder/cli/checks/*.py` | Standalone native modules, including `_epub_checks.py` and `reference_check.py`, plus two `*_checks.py` files whose checks are moving to `binder/topics/` (which currently still take `vc` (`ValidateCommand`), with migration to a narrow `CheckContext` tracked in [`ARCHITECTURE.md`](../docs/ARCHITECTURE.md#next-architectural-milestone)) |
| **PDF layout helpers** | `binder/cli/layout/*.py` | Extracted PDF source mapping (`source_map.py`) and table-audit/contact-sheet helpers (`table_audit.py`) |
| **Compiler check catalog** | `binder/cli/data/` | `check_catalog.yaml` (covers all 28 Binder check groups and error codes; book-owned editorial rules and baselines live in [`books/config/binder/`](../../books/config/binder/README.md)) |
| **Core primitives** | `binder/cli/core/*.py` | Native CLI primitives (`config.py`, `project_config.py`, `discovery.py`, `errors.py`, `bib_gateway.py`, `bib_mechanical.py`, `bib_parser.py`, `bib_sync_preserve.py`, `artifacts.py`, `parallel.py`, `workspace.py`, etc.) |
| **Fix / maintenance** | `binder/cli/commands/maintenance.py` | Self-contained (`glossary`, `images`, `repo-health`, `headers`, `footnotes`, `bib`) |

**Anti-pattern (being phased out):** `importlib` or `subprocess` calls from Binder into `binder/tools/scripts/*.py`. Older files may remain temporarily as standalone CLIs, but Binder-owned behavior belongs in `binder/cli/checks/` or `binder/cli/core/` and should be imported directly.

**Representative native check modules:**

- `cli --scope contract` → `binder/cli/checks/cli_contract.py`
- `cli --scope binder-canonical` → `binder/cli/checks/binder_canonical.py`
- `cli --scope boundary` → `binder/cli/checks/binder_boundary.py`
- `code` (all scopes), and `refs --scope python-syntax|inline-python|inline` → `binder/topics/code/`, one file per check
- `bib` and `sources` (all scopes) → `binder/topics/bib/`, one file per check
- `prose`, `punctuation`, and `spelling` (all scopes) → `binder/topics/prose/`, one file per check
- `tables` and `listings` (all scopes) → `binder/topics/tables/`, one file per check
- `numbers`, `math`, and `units` (except `physics`) → `binder/topics/math/`, one file per check
- `markup` and `json` (all scopes) → `binder/topics/markup/`, one file per check
- `index` (all scopes) → `binder/topics/index/`, one file per check
- `refs` (except `python-syntax`, `inline-python`, and `inline`) and `labels` → `binder/topics/refs/`, one file per check
- `structure`, `headers`, and `content` → `binder/topics/structure/`, one file per check (`concept-maps` and `concept-order` → `binder/topics/concepts/`)
- `images` (all scopes) and `figures` (except the four that run code or audit datasets) → `binder/topics/figures/`, one file per check
- `registry` (all scopes) and `units --scope physics` → `binder/topics/mlsysim/`, one file per check
- `pdf` (all scopes) → `binder/topics/pdf/`, one file per check
- `epub|references` → `binder/cli/checks/{_epub_checks,reference_check}.py`
- `bib mechanical|sync` → `binder/cli/core/bib_mechanical.py`, `binder/cli/core/bib_sync_preserve.py`
- `clean artifacts` → `binder/cli/core/artifacts.py`

**Remaining `binder/tools/` boundary:** Spelling, table, image, bibliography, EPUB, index, PDF, registry, and reference checks are native under `binder/cli/checks/` and `binder/cli/core/`. A small, strictly ratcheted set of CLI modules still call into `binder/tools/` — specifically `binder/tools/audit/` adapters and verification ledgers, the `binder/tools/notation/` KaTeX helper, the `binder/tools/figures/style.py` re-export, and legacy formatter/script helpers under `binder/tools/scripts/` — enforced by `GRANDFATHERED_CLI_TO_TOOLS` in `binder/tests/test_monorepo_boundaries.py`.

## Script Ownership Rules

1. User-facing book automation belongs in Binder (`build`, `preview`, `check`, `format`, `fix`, `bib`, `notation`, `headings`, `layout`, `render`, `audit`, `info`, `release`, `clean`, `reset`, `doctor`, `debug`). See the full command taxonomy in [`binder/docs/BINDER.md`](../docs/BINDER.md#public-api-policy). Standalone taxonomy commands (`check`, `build`, `coverage`, `agreement`) belong to `./taxonomy/taxonomy` and `taxonomy/scripts/`; Binder validates only chapter `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`.
2. Pre-commit and CI integrations must call `./binder/binder ...` for book workflows. Do not add new hooks that invoke `python3 binder/tools/...` directly (`./binder/binder check cli --scope binder-canonical` blocks this).
3. Standalone files under `binder/tools/` are allowed only when they are:
   - dependency manifests (`binder/tools/dependencies/`), figure style re-exports (`binder/tools/figures/`), or external-runtime helpers (`binder/tools/notation/`);
   - explicitly documented audit, generation, or release scripts (`binder/tools/audit/`, `binder/tools/scripts/`);
   - temporary migration shims with a documented removal path (ratcheted by `binder/tests/test_monorepo_boundaries.py`).
   Quarto pre/post-render hooks live under `books/shared/`, and cross-repository or shared-site tools live under `shared/scripts/` or `scripts/`.
4. New checks go in their subject's folder under [`binder/topics/`](../topics/README.md) if it exists. Otherwise they start in `binder/cli/checks/` unless they are tiny enough to keep as an inline `_run_*` method in `binder/cli/commands/validate.py`.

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
BINDER_NO_CACHE=1 ./binder/binder check code   # bypass per-file cache in code:exec and figures:print-scale
```

`./binder/binder check` (no args) prints the live group catalog; scopes marked with `*` are `default=False` (opt-in only).

### Bibliography Checks

`./binder/binder check bib` checks the bibliography (`binder/topics/bib/README.md` lists every rule):

- `hygiene`: required fields and full author lists.
- `style`: titles, author names, venues, and publishers.
- `integrity`: every citation has an entry in `books/references.bib`, which all four volumes share.
- `key-year` and `duplicate-keys`: the year in a key is right, and no key is used twice.
- Opt-in: `orphans` (uncited entries), `key-content` (the name in a key), `links`, and `verify`.

`hygiene` and `style` use reviewed baselines (`books/config/binder/baselines/bib_lint_baseline.json` and `books/config/binder/baselines/bib_lint_style_baseline.json`) so documented legacy debt does not block commits while new regressions fail.

### Default vs. Opt-In Scopes

A scope is `default=True` when it should run on every commit. Mark a scope `default=False` when:

1. It currently has unresolved corpus debt on `dev` (use `--scope` to clean up, then flip to `default=True`).
2. It is intentionally heavy or depends on external tools or network calls (`math/render-audit`, `references/hallucinator`, `spelling/*` requiring `aspell`, `epub/smoke`, `epub/epubcheck` requiring Java).
3. It is wired as a manual-stage pre-commit hook (for example `book-check-math-render-audit`).

Flipping `default=False` → `default=True` in `binder/cli/commands/validate.py` (and registering the scope in `SCOPE_SPECS` inside `binder/cli/commands/_precommit_runner.py`) ships the scope to pre-commit and CI without editing `.pre-commit-config.yaml`.

## Pre-Commit Integration & Adding a New Check

All book hooks in `.pre-commit-config.yaml` route through `./binder/binder`, batching chapter formatting (`book-format-all` → `format pre-commit`) and validation (`book-check-all` → `check pre-commit` with `CorpusCache` and `SCOPE_SPECS`) into one Python process each, paired with specialized non-QMD hooks.

- Complete hook-to-command table and reproduction commands: [`binder/docs/BINDER.md`](../docs/BINDER.md#pre-commit--binder-mapping)
- Single-process runner internals (`Locality`, `StagedPartition`) and the 6-step checklist for adding a new check scope, catalog entry, and test: [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md#adding-a-new-check-scope)
- Test suite conventions and contract verification: [`binder/tests/README.md`](../tests/README.md)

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

Implementation: `binder/cli/commands/validate.py` (`_run_epub_hygiene`, `_run_epub_smoke`, `_run_epubcheck`) and shared primitives in `binder/cli/checks/_epub_checks.py`.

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
