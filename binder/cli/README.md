# MLSysBook CLI (`binder/cli`) — Implementation & Check Conventions

The `./binder/binder` CLI is the **single source of truth** for building, checking, fixing, and formatting MLSysBook across all four volumes (`books/vol1`–`books/vol4`). Every `book-check-*` pre-commit hook dispatches through `./binder/binder check <group>` (enforced by `binder/topics/selfcheck/hooks.py`); CI invokes the same commands.

- **Architecture & module layout:** [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — directory tree, check architecture & batched pre-commit runner, `--timing` profiling, content-addressed check caching (`BINDER_NO_CACHE=1`), and `repo2docker` constraints.
- **User-facing command reference:** [`binder/docs/BINDER.md`](../docs/BINDER.md) — command taxonomy, check/fix tables, pre-commit mapping, and examples.
- **Book-owned config, rules, and baselines:** [`books/config/binder/README.md`](../../books/config/binder/README.md) — mapping of `binder.yaml`, `rules/`, and `baselines/`.

This file covers who owns which script, layout repair, and default and opt-in checks. To add a check, see [`binder/topics/README.md`](../topics/README.md#add-a-check).

## Script Ownership Rules

1. User-facing book automation belongs in Binder (`build`, `preview`, `check`, `format`, `fix`, `bib`, `notation`, `headings`, `layout`, `render`, `audit`, `info`, `release`, `clean`, `reset`, `doctor`, `debug`). See the full command taxonomy in [`binder/docs/BINDER.md`](../docs/BINDER.md#public-api-policy). Standalone taxonomy commands (`check`, `build`, `coverage`, `agreement`) belong to `./taxonomy/taxonomy` and `taxonomy/scripts/`; Binder validates only chapter `*_concepts.yml` files via `./binder/binder check structure --scope concept-maps`.
2. Pre-commit and CI integrations must call `./binder/binder ...` for book workflows. Do not add new hooks that invoke `python3 binder/tools/...` directly (`./binder/binder check cli --scope binder-canonical` blocks this).
3. Standalone files under `binder/tools/` are allowed only when they are:
   - dependency manifests (`binder/tools/dependencies/`), figure style re-exports (`binder/tools/figures/`), or external-runtime helpers (`binder/tools/notation/`);
   - explicitly documented audit, generation, or release scripts (`binder/tools/audit/`, `binder/tools/scripts/`);
   - temporary migration shims with a documented removal path (ratcheted by `binder/tests/repo/test_monorepo_boundaries.py`).
   Quarto pre/post-render hooks live under `books/shared/`, and cross-repository or shared-site tools live under `shared/scripts/` or `scripts/`.

## Layout Implementation Contract

`binder/cli/commands/layout.py`, `binder/cli/commands/layout_chapter.py`, and `binder/cli/layout/` (`source_map.py`, `table_audit.py`) own both the high-level auto-layout planner and the low-level PDF scanners (`check`, `margins`, `overlaps`, `collisions`, `release`, `tables`, `purpose`, `chapter`). Avoid one-off scripts for layout repair logic.

- The planner emits rows with `phase`, `channel`, `strategy`, `confidence`, `automatable`, `deferred`, `ready`, source coordinates, and `suggested_fix`.
- `1-main-flow` is always repaired before `2-margin-calibration`; margin rows are deferred while main prose flow is still moving.
- Source-writing should be explicit and iterative: plan, apply only ready high-confidence rows in the active phase, rebuild, and re-plan.

## Default and Opt-In Checks

```bash
./binder/binder check <group>                  # the group's default checks
./binder/binder check <group> --scope <name>   # one check
./binder/binder check <group> --all-scopes     # also the opt-in checks
./binder/binder check all --vol1 --timing      # every group, with the time of each check
./binder/binder check <group> help             # what each check and error code means
BINDER_NO_CACHE=1 ./binder/binder check code   # ignore the saved results of code:exec and figures:print-scale
```

`./binder/binder check` lists every group and marks opt-in checks with `*`. A check has `default=False` in its topic file when:

1. The book does not pass it yet. Clean up with `--scope`, then remove the line.
2. It is slow, or needs another program or the network (`references --scope hallucinator`, `epub --scope epubcheck`).
3. It has a hook of its own that runs only on request, such as `book-check-math-render-audit`.

A default check runs in the commit hook with no edit to `.pre-commit-config.yaml`.

## Commit Hooks

Every book hook runs `./binder/binder`. `book-format-all` and `book-check-all` handle chapters, each in one Python process; other hooks handle other files.

- Which hook runs which command: [`binder/docs/BINDER.md`](../docs/BINDER.md#pre-commit--binder-mapping)
- How the runner chooses pages: [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md#check-architecture-and-batched-pre-commit-runner)
- Tests: [`binder/tests/README.md`](../tests/README.md)
