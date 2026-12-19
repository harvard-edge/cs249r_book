# Scripts Directory

Python and shell automation used by the **Machine Learning Systems** textbook
tooling. This directory includes production entry points for generated assets,
maintenance, release work, Quarto-adjacent helpers, and tooling that has not
been migrated into a stable module or Binder command yet.

See [`binder/tools/README.md`](../README.md) for the production-tool policy. Do
not delete, rename, or move scripts here without auditing actual QMD, Binder,
CI, release, and generation call sites.

## Use Binder First

Always run Binder from the **repository root**:

```bash
./binder/binder check all --vol1
./binder/binder fix repo-health
./binder/binder --help
```

- Command reference and pre-commit mapping: [`binder/docs/BINDER.md`](../../docs/BINDER.md)
- Architecture and module layout: [`binder/docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md)
- Check conventions and EPUB layers: [`binder/cli/README.md`](../../cli/README.md)

Direct `python3 binder/tools/scripts/...` use is for maintenance, generation, or
cases not wired into Binder yet. Prefer `./binder/binder` when a subcommand
exists. When a script becomes a core book dependency, move stable logic into an
importable module under `binder/cli/` and keep any script only as a thin entry
point.

## Subfolders

| Area | Contents / Documentation |
|------|--------------------------|
| `images/` | [`images/README.md`](images/README.md) — `compress_images.py`, `remove_bg.py`, `build_locator_stack.py`, `analyze_image_sizes.py` |
| `infrastructure/` | [`infrastructure/README.md`](infrastructure/README.md) — GitHub workflow cleanup and CI helpers |
| `socratiQ/` | [`socratiQ/README.md`](socratiQ/README.md) — Compatibility mirror synced from `socratiq/` |
| `content/` | Manuscript formatting and editing helpers (`format_div_spacing.py`, `format_python_in_qmd.py`, `format_tables.py`, `section_splitter.py`) |
| `utilities/` | Pipe-table alignment utility (`prettify_pipe_tables.py`) |
| `audit/` | [`audit/citation_reference_workflow.md`](audit/citation_reference_workflow.md) — citation-claim audit packet workflow |
| `publish/`, `maintenance/`, `margin_figures/`, `structure/` | Release, caption-baseline maintenance, margin-figure generation, and structure helpers (inspect `--help` on individual scripts) |

## Shell Entry Points (Outside Binder)

```bash
./binder/tools/scripts/publish/mit-press-release.sh --vol1
```

## Python Scripts

Use Python 3 from the repository root. Most scripts support `--help`:

```bash
python3 binder/tools/scripts/publish/extract_figures.py --help
```
