# MLSysBook CLI (`binder/cli`) — Implementation & Check Conventions

The `./binder/binder` CLI is the **single source of truth** for building, checking, fixing, and formatting MLSysBook across all four volumes (`books/vol1`–`books/vol4`). Every `book-check-*` pre-commit hook dispatches through `./binder/binder check <group>` (enforced by `binder/topics/selfcheck/hooks.py`); CI invokes the same commands.

- **Architecture & module layout:** [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — directory tree, check architecture & batched pre-commit runner, `--timing` profiling, content-addressed check caching (`BINDER_NO_CACHE=1`), and `repo2docker` constraints.
- **User-facing command reference:** [`binder/docs/BINDER.md`](../docs/BINDER.md) — command taxonomy, check/fix tables, pre-commit mapping, and examples.
- **Book-owned config, rules, and baselines:** [`books/config/binder/README.md`](../../books/config/binder/README.md) — mapping of `binder.yaml`, `rules/`, and `baselines/`.

This file covers check implementation conventions, script ownership rules, and pre-commit integration.

## Check Implementation Layout

**Goal:** every `./binder/binder check …` scope is backed by code under `binder/topics/` or `binder/cli/`, not by loading arbitrary scripts from `binder/tools/` at runtime. See [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md#module-layout) for the full module tree (`main.py`, `core/`, `commands/`, `layout/`, `checks/`, `data/`).

| Layer | Location | Status |
|-------|----------|--------|
| **Router** | `binder/cli/commands/validate.py` | Registers all check groups and scopes (`default=True` curated gates + `default=False` opt-in scopes; run `./binder/binder check` for the live inventory) |
| **Batched pre-commit runner** | `binder/cli/commands/_precommit_runner.py` | `SCOPE_SPECS`, `Locality` tiers, `CorpusCache`, and `StagedPartition` escalation powering `book-check-all` |
| **Checks** | `binder/topics/<subject>/` | One file per check, grouped by subject ([how to add one](../topics/README.md)). Only the lookup of references in online databases (`reference_check.py`) is in `binder/cli/checks/` |
| **PDF layout helpers** | `binder/cli/layout/*.py` | Extracted PDF source mapping (`source_map.py`) and table-audit/contact-sheet helpers (`table_audit.py`) |
| **Compiler check catalog** | `binder/cli/data/` | `check_catalog.yaml` (covers all 28 Binder check groups and error codes; book-owned editorial rules and baselines live in [`books/config/binder/`](../../books/config/binder/README.md)) |
| **Core primitives** | `binder/cli/core/*.py` | Native CLI primitives (`config.py`, `project_config.py`, `discovery.py`, `errors.py`, `bib_gateway.py`, `bib_mechanical.py`, `bib_parser.py`, `bib_sync_preserve.py`, `artifacts.py`, `parallel.py`, `workspace.py`, etc.) |
| **Fix / maintenance** | `binder/cli/commands/maintenance.py` | Self-contained (`glossary`, `images`, `repo-health`, `headers`, `footnotes`, `bib`) |

**Anti-pattern (being phased out):** `importlib` or `subprocess` calls from Binder into `binder/tools/scripts/*.py`. Older files may remain temporarily as standalone CLIs, but Binder-owned behavior belongs in `binder/topics/` or `binder/cli/core/` and should be imported directly.

**Representative native check modules:**

- `cli` (all scopes) → `binder/topics/selfcheck/`, one file per check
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
- `epub` (all scopes) → `binder/topics/epub/`, one file per check ([what each one finds](../topics/epub/README.md))
- `references` → `binder/cli/checks/reference_check.py`
- `bib mechanical|sync` → `binder/cli/core/bib_mechanical.py`, `binder/cli/core/bib_sync_preserve.py`
- `clean artifacts` → `binder/cli/core/artifacts.py`

**Remaining `binder/tools/` boundary:** Spelling, table, image, bibliography, EPUB, index, PDF, registry, and reference checks are native under `binder/topics/`, `binder/cli/checks/`, and `binder/cli/core/`. A small, strictly ratcheted set of CLI modules still call into `binder/tools/` — specifically `binder/tools/audit/` adapters and verification ledgers, the `binder/tools/notation/` KaTeX helper, the `binder/tools/figures/style.py` re-export, and legacy formatter/script helpers under `binder/tools/scripts/` — enforced by `GRANDFATHERED_CLI_TO_TOOLS` in `binder/tests/test_monorepo_boundaries.py`.

## Script Ownership Rules

1. User-facing book automation belongs in Binder (`build`, `preview`, `check`, `format`, `fix`, `bib`, `notation`, `headings`, `layout`, `render`, `audit`, `info`, `release`, `clean`, `reset`, `doctor`, `debug`). See the full command taxonomy in [`binder/docs/BINDER.md`](../docs/BINDER.md#public-api-policy). Standalone taxonomy commands (`check`, `build`, `coverage`, `agreement`) belong to `./taxonomy/taxonomy` and `taxonomy/scripts/`; Binder validates only chapter `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`.
2. Pre-commit and CI integrations must call `./binder/binder ...` for book workflows. Do not add new hooks that invoke `python3 binder/tools/...` directly (`./binder/binder check cli --scope binder-canonical` blocks this).
3. Standalone files under `binder/tools/` are allowed only when they are:
   - dependency manifests (`binder/tools/dependencies/`), figure style re-exports (`binder/tools/figures/`), or external-runtime helpers (`binder/tools/notation/`);
   - explicitly documented audit, generation, or release scripts (`binder/tools/audit/`, `binder/tools/scripts/`);
   - temporary migration shims with a documented removal path (ratcheted by `binder/tests/test_monorepo_boundaries.py`).
   Quarto pre/post-render hooks live under `books/shared/`, and cross-repository or shared-site tools live under `shared/scripts/` or `scripts/`.
4. A new check goes in the folder of its subject under [`binder/topics/`](../topics/README.md).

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
