# Quarto Render Hook Scripts (`books/shared/scripts/`)

Pre-render and post-render scripts invoked by Quarto across Volumes I–IV (`books/config/_quarto-{html,pdf,epub}-vol{1..4}.yml`), plus publisher-facing helper scripts under `mit_press/`.

All paths in Quarto configs are relative to `books/` (for example `shared/scripts/clean_svgs.py`).

## Quarto Render Hooks

| Script | Stage / Format | Purpose |
| --- | --- | --- |
| `build_concept_maps.py` | `pre-render` (HTML) | Builds per-chapter concept-map viewer data for `--vol1`–`--vol4` with no model calls at render time. |
| `clean_svgs.py` | `post-render` (HTML, PDF, EPUB) | Cleans generated SVG artifacts after Quarto renders. |
| `resolve_cross_references.py` | `post-render` (HTML) | Dynamically scans QMD sources to build a section/figure/table/equation/listing/principle label map and resolves cross-chapter `?@xxx-yyy` references across rendered HTML and `search.json`. |
| `fix_lightbox_paths.py` | `post-render` (HTML) | Repairs Quarto lightbox `href` paths for mediabag SVGs. |
| `frontmatter_float_labels.py` | `post-render` (HTML) | Numbers front-matter figures and tables (`P.1`, `P.2`, …). |
| `fix_figure_alts.py` | `post-render` (HTML) | Repairs rendered image alt descriptions, lightbox titles, and home-logo link accessibility. |
| `compare_explore_plots.py` | `post-render` (HTML) | Names the interactive plots that changed since their review. Warns, and does not stop the build. |
| `verify_rendered_xrefs.py` | `post-render` (HTML) | Fails the build if any unresolved cross-reference literal (`?@xxx-yyy`) remains in rendered HTML. |
| `epub_postprocess.py` | `post-render` (EPUB) | Extracts the built EPUB, fixes cross-references and W3C `epubcheck` XHTML/SVG issues, and repackages it. |
| `save_latex_log.py` | `post-render` (PDF) | Preserves authoritative LuaLaTeX `.log` / `.aux` intermediates needed by `binder check pdf` and `binder layout chapter`. |
| [`mit_press/`](mit_press/README.md) | `pre-render` / `post-render` (PDF) | Production figure-list generation (`generate_figure_list.py`), permissions logs (`check_permissions_log.py`), MIT Press release PDF builder (`mit-press-release.sh`), and submission templates. |

## Book Generators and Standalone Helpers

| Script / Folder | Purpose |
| --- | --- |
| `extract_epoch_sustainability_data.py` | Extracts reproducible Epoch AI compute/energy series and `epoch_sustainability_manifest.json` for Volume II Chapters 1 and 15. |
| `check_original_convolution.py` | Exercises the Volume I convolution figure checkpoint and scan walkthrough through shared player controls. |
| `margin_figures/` | Volume IV margin-figure generator (`generate_margin_figures.py`), device renderers (`devices.py`), and reviewed-art digest ledger (`reviewed_art.json`). |
| `images/build_locator_stack.py` | Generates Volume IV chapter locator stack SVGs (`fig_locator.svg`). |
| `fix_times_math.py` | One-off helper for dimension-like `N×M` inline math normalization. |
| `revert_times_multipliers.py` | Companion helper reverting multiplier/range `×` to `N$\times$` form. |

## How `resolve_cross_references.py` Works

Because the HTML volumes build as `project.type: website` (each chapter is its own Pandoc invocation), Quarto cannot natively resolve cross-chapter `@sec-`, `@fig-`, `@tbl-`, `@eq-`, `@lst-`, `@pri-`, or `@nb-` links—especially during selective single-chapter builds.

`resolve_cross_references.py` scans the QMD sources dynamically at post-render time (so you do not need to maintain manual chapter dictionaries when adding or renaming chapters) and rewrites unresolved references in rendered HTML and `search.json` to working links.

Manual testing from `books/`:

```bash
python3 shared/scripts/resolve_cross_references.py
python3 shared/scripts/resolve_cross_references.py _build/html-vol1/vol1/01_introduction/01_introduction.html
```
