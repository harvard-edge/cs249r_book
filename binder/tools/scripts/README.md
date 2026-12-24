# Scripts Directory (`binder/tools/scripts/`)

Python, Node, and shell automation used by the **Machine Learning Systems**
textbook tooling. This directory includes production entry points for generated
assets, maintenance, release work, interactive figure compilation/QA, and
Quarto-adjacent helpers that have not been migrated into a Binder subcommand yet.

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
- Book-owned rules and ratchet baselines: [`books/config/binder/README.md`](../../../books/config/binder/README.md)

Direct `python3 binder/tools/scripts/...` use is for maintenance, generation, or
cases not wired into Binder yet. Prefer `./binder/binder` when a subcommand
exists. When a script becomes a core book dependency, move stable logic into an
importable module under `binder/cli/` and keep any script only as a thin entry
point.

Run a script with `--help` first. Several write files unless they are given `--check` or
`--dry-run`.

## Interactive figures

These are not in a subfolder because the review records in
`books/_animations/figure-lessons/` name their paths. Records written before
December 2026 call that folder `books/_prototypes/vol1-web-animations/`; they are
hash-bound, so leave them as written. The tools map the earlier path on read.

| Script | Purpose |
| --- | --- |
| `compile_figure_explore.py` | Validate reviewed figure lessons and compile deterministic web registries for `figure-explore`. |
| `validate_mechanism_lessons.py` | Dependency-free structural and numerical validation of authored mechanism snapshots. |
| `check_figure_explore_browser.cjs` | Node/Playwright browser QA for rendered Quarto figure enhancements. |
| `build_figure_art_index.py` | Index canonical rendered figure assets for local visual authoring and QA. |
| `build_original_figure_fixture.py` | Build an isolated QA-only chapter fixture for original-art figure checks. |
| `check_original_figures.py` | Verify original-art endpoints, local SVG references, keys, and print fidelity in chapter builds. |
| `check_original_player.py` | Synthetic Playwright playback-contract checks for the shared figure player. |
| `check_original_player_speed.py` | Deterministic browser checks for per-figure playback speed. |
| `review_original_figure.py` | Record hash-bound original-figure review sign-offs or collect readiness. |
| `generate_stack_margin_figures.py` | Draw each chapter's HTML margin stack from the weights in its PDF macro call. |
| `export_figure_animation.py` | Export finite, captioned GIF previews of a shared-player figure's committed states. |
| `check_static_figure_calcs.py` | Recompute declared toy quantities and provenance checks in static figure additions. |

## Datasets

| Script | Purpose |
| --- | --- |
| `seal_datasets.py` | Record checked datasets in `books/datapackage.json`; [`books/DATA_PROVENANCE.md`](../../../books/DATA_PROVENANCE.md) says when. |

## Folders

| Folder | Contents |
| --- | --- |
| `content/` | Manuscript formatting and editing: `format_div_spacing.py`, `format_python_in_qmd.py`, `section_splitter.py`. Run through `./binder/binder format` and `./binder/binder debug`. |
| `maintenance/` | Baselines of older violations: `bib_lint.py` rebuilds the two for `check bib` and can tidy a `.bib` file; `regen_captions_baseline.py` rebuilds `captions_baseline.json`. |
| `structure/` | `gen_structure.py` writes `books/shared/STRUCTURE.md`. |
| `publish/` | `fetch_audio_overviews.py`. For the figure list of a volume, use `./binder/binder info figures`. |

## Relocated Scripts

Cross-site CI helpers, chapter/volume-specific book generators, and GitHub/GHCR operations helpers live outside `binder/tools/scripts/`:

| Former Path | Current Home |
| --- | --- |
| `publish/modify_dev_announcement.py` | [`shared/scripts/modify_dev_announcement.py`](../../../shared/scripts/modify_dev_announcement.py) |
| `publish/mit-press-release.sh` | [`books/shared/scripts/mit_press/mit-press-release.sh`](../../../books/shared/scripts/mit_press/mit-press-release.sh) |
| `extract_epoch_sustainability_data.py` | [`books/shared/scripts/extract_epoch_sustainability_data.py`](../../../books/shared/scripts/extract_epoch_sustainability_data.py) |
| `check_original_convolution.py` | [`books/shared/scripts/check_original_convolution.py`](../../../books/shared/scripts/check_original_convolution.py) |
| `margin_figures/generate_margin_figures.py` | [`books/shared/scripts/margin_figures/generate_margin_figures.py`](../../../books/shared/scripts/margin_figures/generate_margin_figures.py) (with `devices.py` and `reviewed_art.json`) |
| `images/build_locator_stack.py` | [`books/shared/scripts/images/build_locator_stack.py`](../../../books/shared/scripts/images/build_locator_stack.py) |
| `infrastructure/` | [`scripts/infra/`](../../../scripts/infra/README.md) |

## Safe Usage Examples

Run from the repository root and check `--help` / `--dry-run` first:

```bash
python3 binder/tools/scripts/maintenance/regen_captions_baseline.py --help
python3 binder/tools/scripts/maintenance/regen_captions_baseline.py --dry-run
bash books/shared/scripts/mit_press/mit-press-release.sh --help
```
